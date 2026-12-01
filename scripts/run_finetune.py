#!/usr/bin/env python3
"""Run domain-aligned fine-tuning for HRMLatentReasoner + Qwen2.5-Coder 0.5B & 1.5B LoRAs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hrm_agent.llm_engine import ManagedLlamaServer
from training.export_gguf import convert_lora_to_gguf
from training.train_hrm_latent import train_hrm_latent
from training.train_sft_lora import train_sft


def smoke_test_gguf_lora(model_path: str, lora_path: str) -> dict[str, Any]:
    """Verify GGUF LoRA loads cleanly in ManagedLlamaServer and measure tok/s."""
    with ManagedLlamaServer(model_path=model_path, lora_path=lora_path, n_ctx=2048) as srv:
        txt, telem = srv.chat_generate(
            messages=[
                {
                    "role": "system",
                    "content": "You are a precision software engineering patcher. Emit minimal SEARCH/REPLACE blocks.",
                },
                {
                    "role": "user",
                    "content": "Issue: empty list causes ZeroDivisionError.\nFile: m.py\ndef avg(xs): return sum(xs)/len(xs)",
                },
            ],
            max_tokens=96,
            temperature=0.1,
        )
    return {
        "lora_path": lora_path,
        "lora_size_mb": round(Path(lora_path).stat().st_size / (1024 * 1024), 2),
        "tokens_per_second": telem.tokens_per_second,
        "sample_output_preview": txt.strip()[:200],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "latent", "0.5b", "1.5b", "summarize"], default="all")
    args = parser.parse_args()

    sft_data = "data/curated/swebench_terminalbench_sft.jsonl"
    summary_path = Path("outputs/finetune_summary.json")
    summary: dict[str, Any] = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if args.stage in ("all", "latent"):
        ckpt = train_hrm_latent(
            output_dir="outputs/checkpoints_hrm_latent",
            epochs=15,
            learning_rate=3e-4,
            device="auto",
            metrics_output_path="outputs/finetune_hrm_latent_metrics.json",
        )
        summary["hrm_latent"] = json.loads(
            Path("outputs/finetune_hrm_latent_metrics.json").read_text(encoding="utf-8")
        )
        summary["hrm_latent"]["checkpoint_path"] = ckpt

    if args.stage in ("all", "0.5b"):
        out_dir = "outputs/checkpoints_swebench_tb_0.5b"
        adapter = train_sft(
            base_model_name_or_path="Qwen/Qwen2.5-Coder-0.5B-Instruct",
            train_data_path=sft_data,
            output_dir=out_dir,
            epochs=3,
            learning_rate=3e-4,
            batch_size=1,
            grad_accum=4,
            lora_r=16,
            lora_alpha=32,
            max_seq_length=512,
        )
        lora_gguf = convert_lora_to_gguf(
            adapter_path=adapter,
            base_model_id="Qwen/Qwen2.5-Coder-0.5B-Instruct",
            output_gguf_path="models/loras/qwen2.5-coder-0.5b-swebench-tb.gguf",
            outtype="f16",
        )
        smoke = smoke_test_gguf_lora(
            model_path="models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
            lora_path=lora_gguf,
        )
        m = json.loads(Path(out_dir, "training_metrics.json").read_text(encoding="utf-8"))
        m["gguf_smoke_test"] = smoke
        summary["qwen_0.5b_lora"] = m

    if args.stage in ("all", "1.5b"):
        out_dir = "outputs/checkpoints_swebench_tb_1.5b"
        adapter = train_sft(
            base_model_name_or_path="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            train_data_path=sft_data,
            output_dir=out_dir,
            epochs=2,
            learning_rate=2e-4,
            batch_size=1,
            grad_accum=4,
            lora_r=16,
            lora_alpha=32,
            max_seq_length=512,
        )
        lora_gguf = convert_lora_to_gguf(
            adapter_path=adapter,
            base_model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            output_gguf_path="models/loras/qwen2.5-coder-1.5b-swebench-tb.gguf",
            outtype="f16",
        )
        smoke = smoke_test_gguf_lora(
            model_path="models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            lora_path=lora_gguf,
        )
        m = json.loads(Path(out_dir, "training_metrics.json").read_text(encoding="utf-8"))
        m["gguf_smoke_test"] = smoke
        summary["qwen_1.5b_lora"] = m

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved fine-tuning summary to {summary_path}")


if __name__ == "__main__":
    main()
