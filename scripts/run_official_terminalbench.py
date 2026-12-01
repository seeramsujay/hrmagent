#!/usr/bin/env python3
"""Run 4-way evaluation on locally verified official Terminal-Bench 2.0 tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from hrm_agent.llm_engine import ManagedLlamaServer
from judge.official_terminal_bench import (
    OfficialTerminalBenchEvaluator,
    verify_official_tb2_subset,
)


def main() -> None:
    console = Console()
    tasks = verify_official_tb2_subset(target_count=8)

    configs = [
        {
            "key": "baseline_0.5b",
            "label": "Baseline 0.5B (Zero-Shot)",
            "model_path": "models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
            "lora_path": None,
            "max_iters": 1,
            "use_latent_hrm": False,
            "n_threads": 8,
            "n_threads_batch": 8,
            "flash_attn": False,
            "type_k": "f16",
            "type_v": "f16",
        },
        {
            "key": "finetuned_0.5b",
            "label": "Fine-Tuned 0.5B (LoRA)",
            "model_path": "models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
            "lora_path": "models/loras/qwen2.5-coder-0.5b-swebench-tb.gguf",
            "max_iters": 2,
            "use_latent_hrm": False,
        },
        {
            "key": "hrm_base_1.5b",
            "label": "HRM-4M Base 1.5B",
            "model_path": "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            "lora_path": None,
            "max_iters": 3,
            "use_latent_hrm": True,
        },
        {
            "key": "hrm_finetuned_1.5b",
            "label": "HRM-4M Fine-Tuned 1.5B (LoRA + Trained Latent)",
            "model_path": "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            "lora_path": "models/loras/qwen2.5-coder-1.5b-swebench-tb.gguf",
            "max_iters": 3,
            "use_latent_hrm": True,
        },
    ]

    runs: dict[str, Any] = {}
    table = Table(title=f"Official Terminal-Bench 2.0 ({len(tasks)} Verified Tasks) — 4-Way Progression")
    table.add_column("Configuration", style="cyan")
    table.add_column("Passed", justify="center")
    table.add_column("Pass Rate", style="bold green", justify="right")
    table.add_column("Wall Time (s)", justify="right")
    table.add_column("Avg tok/s", justify="right")

    for cfg in configs:
        lora = cfg["lora_path"]
        if lora and not Path(lora).exists():
            console.print(f"[yellow]Skipping {cfg['label']} (missing LoRA {lora})[/yellow]")
            continue

        srv_kwargs: dict[str, Any] = {
            "model_path": cfg["model_path"],
            "lora_path": lora,
            "n_ctx": 4096,
        }
        for opt_k in ("n_threads", "n_threads_batch", "flash_attn", "type_k", "type_v"):
            if opt_k in cfg:
                srv_kwargs[opt_k] = cfg[opt_k]

        console.print(f"\n[bold magenta]Running Official TB 2.0: {cfg['label']}[/bold magenta]")
        with ManagedLlamaServer(**srv_kwargs) as srv:
            ev = OfficialTerminalBenchEvaluator(
                engine=srv,
                max_iters=cfg["max_iters"],
                use_latent_hrm=cfg["use_latent_hrm"],
            )
            res = ev.evaluate_all(tasks=tasks, label=cfg["label"])

        runs[cfg["key"]] = res
        table.add_row(
            cfg["label"],
            f"{res['passed_tasks']}/{res['total_tasks']}",
            f"{res['pass_rate_pct']}%",
            f"{res['total_wall_clock_ms'] / 1000.0:.2f}",
            f"{res['avg_tokens_per_sec']:.2f}",
        )

    console.print(table)
    out = Path("outputs/official_terminal_bench_2_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "dataset": "laude-institute/terminal-bench-2",
                "verified_task_ids": [t["task_id"] for t in tasks],
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"[bold green]Saved Official Terminal-Bench 2.0 report -> {out}[/bold green]")


if __name__ == "__main__":
    main()
