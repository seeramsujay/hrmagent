"""ONNX Runtime backend for the HRM latent reasoner (no torch required).

The exported graph is ONE dual-timescale recurrence step (``H_cycles x L_cycles``); the adaptive-halting
loop runs here in numpy, so the model keeps its dynamic compute depth. Artifacts:

- ``<name>.onnx``  graph: (input_ids, z_H, z_L) -> (z_H, z_L, concept_repr, halt_logits, paradigm_logits)
- ``<name>.json``  sidecar: config, learned H_init / L_init, paradigm-head flag, quantization flag
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from hrm_agent.hrm_latent_config import HRMLatentConfig

_GPU_PROVIDERS = ("CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider")


def sidecar_path(onnx_path: str | Path) -> Path:
    return Path(onnx_path).with_suffix(".json")


def onnx_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def pick_providers(prefer_gpu: bool = True) -> list[str]:
    """Best available execution providers, CPU always last as the fallback."""
    import onnxruntime as ort

    avail = ort.get_available_providers()
    chosen = [p for p in _GPU_PROVIDERS if prefer_gpu and p in avail]
    return chosen + ["CPUExecutionProvider"]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class OnnxLatentRuntime:
    """Runs adaptive-halting latent reasoning through ONNX Runtime."""

    def __init__(
        self,
        onnx_path: str | Path,
        num_threads: int | None = None,
        providers: list[str] | None = None,
    ):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        meta_file = sidecar_path(self.onnx_path)
        if not self.onnx_path.exists() or not meta_file.exists():
            raise FileNotFoundError(f"ONNX model or sidecar missing: {self.onnx_path} / {meta_file}")
        meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))

        self.config = HRMLatentConfig.model_validate(meta["config"])
        dim = self.config.hidden_size
        self.h_init = np.asarray(meta["H_init"], dtype=np.float32).reshape(1, 1, dim)
        self.l_init = np.asarray(meta["L_init"], dtype=np.float32).reshape(1, 1, dim)
        self.has_learned_paradigm_head: bool = bool(meta.get("has_paradigm_head", False))
        self.quantized: bool = bool(meta.get("quantized", False))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads:
            opts.intra_op_num_threads = int(num_threads)
            opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=providers or pick_providers()
        )
        self.providers = self.session.get_providers()

    def reason(self, token_ids: list[int]) -> dict[str, Any]:
        """Iterate the latent recurrence to adaptive-halting convergence."""
        ids = np.asarray([token_ids], dtype=np.int64)
        seq = ids.shape[1]
        z_h = np.broadcast_to(self.h_init, (1, seq, self.config.hidden_size)).copy()
        z_l = np.broadcast_to(self.l_init, (1, seq, self.config.hidden_size)).copy()

        step, halt_prob = 0, 0.0
        concept = paradigm_logits = None
        while True:
            z_h, z_l, concept, halt_logits, paradigm_logits = self.session.run(
                None, {"input_ids": ids, "z_H": z_h, "z_L": z_l}
            )
            halt_prob = float(_softmax(halt_logits)[:, 1].mean())
            step += 1
            if halt_prob >= self.config.halt_threshold or step >= self.config.max_steps:
                break
        probs = _softmax(paradigm_logits.astype(np.float32))[0]
        return {
            "steps": step,
            "halt_prob": halt_prob,
            "paradigm_probs": probs,
            "concept_norm": float(np.linalg.norm(concept.astype(np.float32))),
        }
