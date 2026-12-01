"""Export the HRM latent reasoner to ONNX (optionally int8-quantized) for torch-free edge inference."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from hrm_agent.hrm_latent_config import HRMLatentConfig
from hrm_agent.hrm_latent_model import HRMLatentReasoner


class _StepGraph(torch.nn.Module):
    """One recurrence step as a pure tensor graph (halting loop stays outside, in numpy)."""

    def __init__(self, model: HRMLatentReasoner):
        super().__init__()
        self.m = model

    def forward(self, input_ids: torch.Tensor, z_H: torch.Tensor, z_L: torch.Tensor):
        embeds = self.m.embed_tokens(input_ids)
        z_H, z_L = self.m.latent_cycles(embeds, z_H, z_L)
        halt_logits = self.m.halt_head(z_H.mean(dim=1))
        concept = self.m.concept_head(z_H)
        paradigm_logits = self.m.paradigm_head(concept.mean(dim=1))
        return z_H, z_L, concept, halt_logits, paradigm_logits


def load_reasoner(checkpoint: str | None) -> tuple[HRMLatentReasoner, bool]:
    """Load a .pt checkpoint (or a fresh random-init model when None). Returns (model, has_paradigm_head)."""
    if checkpoint and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = HRMLatentConfig.model_validate(ckpt.get("config", {}))
        state = ckpt.get("state_dict", {})
        model = HRMLatentReasoner(config)
        model.load_state_dict(state, strict=False)
        has_head = "paradigm_head.weight" in state
    else:
        model, has_head = HRMLatentReasoner(HRMLatentConfig()), False
    return model.eval(), has_head


def export_latent_onnx(
    checkpoint: str | None,
    out_path: str,
    quantize: bool = False,
    model: HRMLatentReasoner | None = None,
    has_paradigm_head: bool | None = None,
) -> Path:
    """Write ``out_path`` (.onnx) and its ``.json`` sidecar; returns the final model path."""
    if model is None:
        model, has_head = load_reasoner(checkpoint)
    else:
        has_head = bool(has_paradigm_head)
    model.eval()
    cfg = model.config
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    seq, dim = 8, cfg.hidden_size
    args = (torch.randint(0, cfg.vocab_size, (1, seq)), torch.zeros(1, seq, dim), torch.zeros(1, seq, dim))
    fp32_path = out.with_name(out.stem + ".fp32.onnx") if quantize else out
    with torch.inference_mode():
        torch.onnx.export(
            _StepGraph(model),
            args,
            str(fp32_path),
            input_names=["input_ids", "z_H", "z_L"],
            output_names=["z_H_out", "z_L_out", "concept_repr", "halt_logits", "paradigm_logits"],
            dynamic_axes={
                "input_ids": {1: "seq"},
                "z_H": {1: "seq"},
                "z_L": {1: "seq"},
                "z_H_out": {1: "seq"},
                "z_L_out": {1: "seq"},
                "concept_repr": {1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(out), weight_type=QuantType.QInt8)
        fp32_path.unlink(missing_ok=True)

    meta = {
        "config": cfg.model_dump(),
        "H_init": model.H_init.detach().reshape(-1).tolist(),
        "L_init": model.L_init.detach().reshape(-1).tolist(),
        "has_paradigm_head": has_head,
        "quantized": quantize,
    }
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return out
