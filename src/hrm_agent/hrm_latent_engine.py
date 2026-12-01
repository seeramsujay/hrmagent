"""Sapient-Inspired Latent-Space Recurrent Hierarchical Reasoning Model (HRM).

Implements:
1. Dual-Timescale Recurrent Architecture:
   - Module H (High-level / Slow timescale): Macro-planning, invariant tracking.
   - Module L (Low-level / Fast timescale): State transition search and verification.
2. Additive State Injection: z_L + z_H + input_embeddings across H_cycles * L_cycles.
3. Adaptive Computation Time (ACT) Halting Head: Learns dynamic convergence in latent space.
4. Zero-Token Latent Reasoning: Solves algorithmic invariants internally before emitting text.
"""

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from hrm_agent.hrm_latent_config import PARADIGM_INVARIANTS, PARADIGM_LABELS, HRMLatentConfig
from hrm_agent.latent_onnx import OnnxLatentRuntime, onnx_available
from hrm_agent.system_opt import detect_system_profile, recommend_runtime_config

__all__ = [
    "PARADIGM_INVARIANTS",
    "PARADIGM_LABELS",
    "HRMLatentConfig",
    "HRMLatentSolver",
    "HRMLatentReasoner",
    "HRMLatentCarry",
]

_TORCH_MODEL_NAMES = {"HRMLatentReasoner", "HRMLatentCarry", "HRMLatentModule", "HRMAttentionBlock", "RMSNorm", "SwiGLUMlp"}


def __getattr__(name: str) -> Any:
    """Lazily expose the torch model classes so importing this module never requires torch."""
    if name in _TORCH_MODEL_NAMES:
        from hrm_agent import hrm_latent_model

        return getattr(hrm_latent_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


class HRMLatentSolver:
    """High-level abstraction exposing pure latent invariant discovery for coding & CP tasks.

    Backends (``backend="auto"`` picks the lightest one that has weights available):

    - ``onnx``      ONNX Runtime, no torch needed. Preferred whenever an exported model exists.
    - ``torch``     Eager PyTorch (training / reference; required to load ``.pt`` checkpoints).
    - ``heuristic`` Keyword routing only (no latent compute) when neither runtime is installed.
    """

    DEFAULT_CHECKPOINT = "outputs/checkpoints_hrm_latent/hrm_latent_reasoner.pt"
    DEFAULT_ONNX = "outputs/checkpoints_hrm_latent/hrm_latent_reasoner.onnx"

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        use_bf16_cpu: bool | None = None,
        backend: str = "auto",
    ):
        if backend not in ("auto", "onnx", "torch", "heuristic"):
            raise ValueError("backend must be one of: auto, onnx, torch, heuristic")
        profile = detect_system_profile()
        rec = recommend_runtime_config(profile)
        self.backend = self._select_backend(backend, model_path)
        self.checkpoint_loaded = False
        self.has_learned_paradigm_head = False
        self.model: Any = None
        self._onnx: OnnxLatentRuntime | None = None
        self.use_bf16_cpu = False if use_bf16_cpu is None else use_bf16_cpu

        if self.backend == "onnx":
            onnx_path = model_path if model_path and model_path.endswith(".onnx") else self._sibling_onnx(model_path)
            # Tiny [1, seq, 256/512] latent steps run fastest at <= 4 threads
            self._onnx = OnnxLatentRuntime(onnx_path, num_threads=min(4, int(rec["torch_num_threads"])))
            self.config = self._onnx.config
            self.device = "onnx:" + self._onnx.providers[0].replace("ExecutionProvider", "").lower()
            self.checkpoint_loaded = True
            self.has_learned_paradigm_head = self._onnx.has_learned_paradigm_head
        elif self.backend == "torch":
            self._init_torch(model_path, device, rec)
        else:
            self.config = HRMLatentConfig()
            self.device = "none"

    # -- backend selection / construction -------------------------------------------------------

    def _sibling_onnx(self, model_path: str | None) -> str:
        if model_path:
            return str(Path(model_path).with_suffix(".onnx"))
        return self.DEFAULT_ONNX

    def _select_backend(self, backend: str, model_path: str | None) -> str:
        onnx_ok, torch_ok = onnx_available(), torch_available()
        if backend == "onnx" and not onnx_ok:
            raise RuntimeError("backend='onnx' needs onnxruntime: `uv pip install onnxruntime`")
        if backend == "torch" and not torch_ok:
            raise RuntimeError("backend='torch' needs torch: `uv pip install torch`")
        if backend != "auto":
            return backend
        if model_path:
            if model_path.endswith(".onnx"):
                return "onnx" if onnx_ok else "heuristic"
            sibling = Path(self._sibling_onnx(model_path))
            if torch_ok:
                return "torch"
            return "onnx" if onnx_ok and sibling.exists() else "heuristic"
        if onnx_ok and Path(self.DEFAULT_ONNX).exists():
            return "onnx"
        return "torch" if torch_ok else "heuristic"

    def _init_torch(self, model_path: str | None, device: str, rec: dict[str, Any]) -> None:
        import torch

        from hrm_agent.hrm_latent_model import HRMLatentReasoner

        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        if self.device == "cpu":
            try:
                # Tiny [1, seq, 256/512] latent steps run fastest at <= 4 threads in FP32
                torch.set_num_threads(min(4, int(rec["torch_num_threads"])))
            except Exception:
                pass
        ckpt_path = model_path or (self.DEFAULT_CHECKPOINT if Path(self.DEFAULT_CHECKPOINT).exists() else None)
        if ckpt_path and Path(ckpt_path).exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.config = HRMLatentConfig.model_validate(ckpt.get("config", {}))
            self.model = HRMLatentReasoner(self.config).to(self.device)
            state_dict = ckpt.get("state_dict", {})
            self.model.load_state_dict(state_dict, strict=False)
            self.checkpoint_loaded = True
            self.has_learned_paradigm_head = "paradigm_head.weight" in state_dict
        else:
            self.config = HRMLatentConfig()
            self.model = HRMLatentReasoner(self.config).to(self.device)
        self.model.eval()

    # -- inference ------------------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[int]:
        ids = [min(ord(c), 31999) for c in text[:256]]
        return ids or [1, 2, 3]

    def _latent_reason(self, combined: str) -> tuple[np.ndarray, int, float, float]:
        """Return (paradigm_probs, steps, halting_prob, concept_norm) for the active backend."""
        ids = self._tokenize(combined)
        if self.backend == "onnx":
            assert self._onnx is not None
            out = self._onnx.reason(ids)
            return out["paradigm_probs"], out["steps"], out["halt_prob"], out["concept_norm"]
        if self.backend == "torch":
            import torch
            import torch.nn.functional as F

            tokens = torch.tensor([ids], device=self.device)
            with torch.inference_mode():
                if self.device == "cpu" and self.use_bf16_cpu:
                    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                        concept_repr, steps, halt_prob = self.model.reason_to_convergence(tokens)
                        paradigm_logits = self.model.paradigm_head(concept_repr.mean(dim=1))
                else:
                    concept_repr, steps, halt_prob = self.model.reason_to_convergence(tokens)
                    paradigm_logits = self.model.paradigm_head(concept_repr.mean(dim=1))
                probs = F.softmax(paradigm_logits.float(), dim=-1).squeeze(0).cpu().numpy()
                return probs, steps, halt_prob, float(concept_repr.float().norm().item())
        return np.zeros(len(PARADIGM_LABELS), dtype=np.float32), 0, 0.0, 0.0

    def discover_invariant(self, problem_description: str, constraints: str = "") -> Dict[str, Any]:
        """Extract mathematical invariant and algorithmic paradigm in latent space."""
        combined = f"{problem_description}\n{constraints}".strip()
        probs, steps, halt_prob, concept_norm = self._latent_reason(combined)
        pred_idx = int(probs.argmax()) if probs.any() else PARADIGM_LABELS.index("greedy")
        learned_paradigm = PARADIGM_LABELS[pred_idx]
        learned_conf = float(probs[pred_idx])

        # Deterministic keyword priors preserve CP compatibility while learned head handles SWE/TB domains
        desc_lower = problem_description.lower()
        if any(w in desc_lower for w in ["stone", "pile", "nim", "turn", "win", "lose", "game"]):
            paradigm = "game_theory"
        elif any(w in desc_lower for w in ["maximum points", "dp", "subsequence", "ways"]):
            paradigm = "dynamic_programming"
        elif any(w in desc_lower for w in ["shortest path", "dijkstra", "graph", "weight"]):
            paradigm = "shortest_path"
        elif any(w in desc_lower for w in ["prime", "divisor", "gcd", "modulo"]):
            paradigm = "math_number_theory"
        elif self.has_learned_paradigm_head and learned_conf >= 0.45:
            paradigm = learned_paradigm
        elif any(w in desc_lower for w in ["log", "csv", "json", "parse", "aggregate", "summary", "metrics"]):
            paradigm = "terminal_diagnostics"
        elif any(w in desc_lower for w in ["compile", "overflow", "int64", "yaml", "refactor", "rename", "sed"]):
            paradigm = "build_refactor"
        elif any(w in desc_lower for w in ["bug", "traceback", "error", "exception", "patch", "fix", "issue", "fail"]):
            paradigm = "code_repair"
        else:
            paradigm = "greedy"

        invariant_text = PARADIGM_INVARIANTS.get(paradigm, PARADIGM_INVARIANTS["greedy"])

        return {
            "paradigm": paradigm,
            "learned_paradigm": learned_paradigm,
            "paradigm_confidence": round(learned_conf, 3),
            "checkpoint_loaded": self.checkpoint_loaded,
            "invariant": invariant_text,
            "latent_steps": steps,
            "halting_probability": round(halt_prob, 3),
            "latent_vector_norm": round(concept_norm, 2),
            "backend": self.backend,
        }
