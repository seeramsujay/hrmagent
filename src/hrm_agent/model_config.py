"""Device-aware model topology resolution for HRM Agent.

``configs/models.yaml`` defines one topology per device class:

- ``option_a`` (main devices): three resident 1.5B-class models.
- ``edge`` (edge devices): a single shared 0.5B model serving all three nodes, so a 4 GB board
  keeps one set of weights and one KV cache resident instead of three.

``resolve_node_configs`` picks the right topology from the detected hardware tier (or an explicit
override) and ``build_node_engines`` instantiates one engine per *distinct* GGUF file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import yaml

from hrm_agent.system_opt import SystemProfile, detect_system_profile, recommend_runtime_config

NODE_KEYS = ("node1_planner", "node2_coder", "node3_critic")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "models.yaml"


def load_models_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load models.yaml independent of the current working directory."""
    cfg_path = Path(path) if path else (Path("configs/models.yaml") if Path("configs/models.yaml").exists() else DEFAULT_CONFIG)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_dir"] = str(REPO_ROOT)
    return cfg


def _abs_model_path(cfg: dict[str, Any], rel: str) -> str:
    p = Path(rel)
    if p.is_absolute() or p.exists():
        return str(p)
    cand = Path(cfg.get("_config_dir", REPO_ROOT)) / p
    return str(cand) if cand.exists() else str(p)


def select_topology(device_profile: str, rec: dict[str, Any]) -> str:
    """Map a device profile name (auto|edge|main) to a topology key in models.yaml."""
    if device_profile not in ("auto", "edge", "main"):
        raise ValueError("device_profile must be one of: auto, edge, main")
    chosen = rec["model_profile"] if device_profile == "auto" else device_profile
    return "edge" if chosen == "edge" else "option_a"


def resolve_node_configs(
    cfg: dict[str, Any],
    device_profile: str = "auto",
    profile: SystemProfile | None = None,
) -> tuple[str, dict[str, dict[str, Any]], dict[str, Any]]:
    """Return ``(topology, {node_key: node_cfg}, runtime_recommendation)`` for this device.

    Node configs get absolute ``model_path`` values and have missing ``context_length`` /
    KV types / n_gpu_layers filled from the hardware recommendation, so the YAML only needs to
    state what differs from the detected defaults.
    """
    prof = profile or detect_system_profile()
    tier = None if device_profile == "auto" else ("edge" if device_profile == "edge" else None)
    rec = recommend_runtime_config(prof, tier=tier)
    topology = select_topology(device_profile, rec)
    section = cfg.get(topology)
    if not section:
        raise KeyError(f"topology {topology!r} missing from models config")

    nodes: dict[str, dict[str, Any]] = {}
    for key in NODE_KEYS:
        if key not in section:
            raise KeyError(f"{topology}.{key} missing from models config")
        node = dict(section[key])
        node["model_path"] = _abs_model_path(cfg, node["model_path"])
        node["context_length"] = min(int(node.get("context_length", rec["n_ctx"])), int(rec["n_ctx"]))
        node.setdefault("type_k", rec["type_k"])
        node.setdefault("type_v", rec["type_v"])
        node.setdefault("n_gpu_layers", rec["n_gpu_layers"])
        nodes[key] = node
    return topology, nodes, rec


def build_node_engines(
    nodes: dict[str, dict[str, Any]],
    engine_factory: Callable[..., Any],
) -> dict[str, Any]:
    """Create one engine per distinct (model, ctx, KV) tuple and share it across nodes using it."""
    cache: dict[tuple[Any, ...], Any] = {}
    engines: dict[str, Any] = {}
    for key, node in nodes.items():
        sig = (node["model_path"], node["context_length"], node["type_k"], node["type_v"], node["n_gpu_layers"])
        if sig not in cache:
            cache[sig] = engine_factory(
                model_path=node["model_path"],
                n_ctx=node["context_length"],
                type_k=node["type_k"],
                type_v=node["type_v"],
                n_gpu_layers=node["n_gpu_layers"],
            )
        engines[key] = cache[sig]
    return engines
