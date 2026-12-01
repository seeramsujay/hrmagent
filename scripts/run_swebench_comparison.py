#!/usr/bin/env python3
"""Run 4-way evaluation on locally verified princeton-nlp/SWE-bench_Lite instances."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from hrm_agent.llm_engine import ManagedLlamaServer
from judge.swebench_eval import (
    HRMSWEBenchAgent,
    evaluate_swebench_run,
    verify_and_cache_local_subset,
)


def main() -> None:
    console = Console()
    instances = verify_and_cache_local_subset(target_count=8)
    repos_dir = Path("/tmp/hrm_swebench_repos")

    configs = [
        {
            "key": "baseline_0.5b",
            "label": "Baseline 0.5B (Zero-Shot)",
            "coder_model": "models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
            "lora_path": None,
            "supervisor_model": None,
            "use_latent_hrm": False,
            "max_iters": 1,
            "pred_path": "outputs/swebench_predictions_baseline_0.5b.jsonl",
            "n_threads": 8,
            "n_threads_batch": 8,
            "flash_attn": False,
            "type_k": "f16",
            "type_v": "f16",
        },
        {
            "key": "finetuned_0.5b",
            "label": "Fine-Tuned 0.5B (LoRA)",
            "coder_model": "models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
            "lora_path": "models/loras/qwen2.5-coder-0.5b-swebench-tb.gguf",
            "supervisor_model": None,
            "use_latent_hrm": True,
            "max_iters": 2,
            "pred_path": "outputs/swebench_predictions_finetuned_0.5b.jsonl",
        },
        {
            "key": "hrm_base_1.5b",
            "label": "HRM-4M Base 1.5B (DeepSeek-R1 + Qwen-1.5B)",
            "coder_model": "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            "lora_path": None,
            "supervisor_model": "models/gguf/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            "use_latent_hrm": True,
            "max_iters": 2,
            "pred_path": "outputs/swebench_predictions_hrm_base_1.5b.jsonl",
        },
        {
            "key": "hrm_finetuned_1.5b",
            "label": "HRM-4M Fine-Tuned 1.5B (LoRA + Trained Latent)",
            "coder_model": "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            "lora_path": "models/loras/qwen2.5-coder-1.5b-swebench-tb.gguf",
            "supervisor_model": "models/gguf/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            "use_latent_hrm": True,
            "max_iters": 2,
            "pred_path": "outputs/swebench_predictions.jsonl",
        },
    ]

    runs: dict[str, Any] = {}
    table = Table(title=f"SWE-bench Lite ({len(instances)} Locally Verified Instances) — 4-Way Evaluation")
    table.add_column("Configuration", style="cyan")
    table.add_column("Applied", justify="center")
    table.add_column("Syntax OK", justify="center")
    table.add_column("Resolved", style="bold green", justify="center")
    table.add_column("Wall (s)", justify="right")
    table.add_column("Avg tok/s", justify="right")

    for cfg in configs:
        lora = cfg["lora_path"]
        if lora and not Path(lora).exists():
            console.print(f"[yellow]Skipping {cfg['label']} (missing LoRA {lora})[/yellow]")
            continue

        srv_kwargs: dict[str, Any] = {
            "model_path": cfg["coder_model"],
            "lora_path": lora,
            "n_ctx": 4096,
        }
        for opt_k in ("n_threads", "n_threads_batch", "flash_attn", "type_k", "type_v"):
            if opt_k in cfg:
                srv_kwargs[opt_k] = cfg[opt_k]

        console.print(f"\n[bold magenta]Running SWE-bench: {cfg['label']}[/bold magenta]")
        sup_model = cfg["supervisor_model"]
        with ManagedLlamaServer(**srv_kwargs) as coder_srv:
            if sup_model and Path(sup_model).exists():
                with ManagedLlamaServer(model_path=sup_model, n_ctx=4096) as sup_srv:
                    agent = HRMSWEBenchAgent(
                        coder_engine=coder_srv,
                        supervisor_engine=sup_srv,
                        use_latent_hrm=cfg["use_latent_hrm"],
                        max_repair_iters=cfg["max_iters"],
                    )
                    res = evaluate_swebench_run(
                        instances,
                        agent,
                        model_name=cfg["label"],
                        repos_dir=repos_dir,
                        predictions_jsonl_path=cfg["pred_path"],
                    )
            else:
                agent = HRMSWEBenchAgent(
                    coder_engine=coder_srv,
                    supervisor_engine=None,
                    use_latent_hrm=cfg["use_latent_hrm"],
                    max_repair_iters=cfg["max_iters"],
                )
                res = evaluate_swebench_run(
                    instances,
                    agent,
                    model_name=cfg["label"],
                    repos_dir=repos_dir,
                    predictions_jsonl_path=cfg["pred_path"],
                )

        runs[cfg["key"]] = res
        table.add_row(
            cfg["label"],
            f"{res['patch_applied_count']}/{res['total_instances']}",
            f"{res['syntax_valid_count']}/{res['total_instances']}",
            f"{res['resolved_count']}/{res['total_instances']} ({res['resolved_pct']}%)",
            f"{res['total_wall_clock_ms'] / 1000.0:.2f}",
            f"{res['avg_tokens_per_sec']:.2f}",
        )

    console.print(table)
    out = Path("outputs/swebench_eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "dataset": "princeton-nlp/SWE-bench_Lite",
                "split": "test",
                "verified_instance_ids": [i["instance_id"] for i in instances],
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"[bold green]Saved SWE-bench Lite report -> {out}[/bold green]")


if __name__ == "__main__":
    main()
