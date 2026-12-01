#!/usr/bin/env python3
"""Empirical system optimization sweep for AMD Ryzen 9 7900X (Zen 4 / AVX-512).

Sweeps llama-bench across thread counts, batch sizes, flash attention, KV cache types,
and taskset physical-core pinning for all local GGUFs, and benchmarks HRMLatentSolver
FP32 vs AVX-512 BF16 inference speed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from hrm_agent.hrm_latent_engine import HRMLatentSolver
from hrm_agent.system_opt import detect_system_profile, parse_cpu_mask, recommend_runtime_config


def run_llama_bench(
    bench_bin: str,
    model_path: str,
    threads: int,
    n_batch: int = 1024,
    flash_attn: int = 1,
    cache_type: str = "q8_0",
    taskset_cores: str | None = None,
    n_prompt: int = 256,
    n_gen: int = 64,
    reps: int = 2,
) -> dict[str, Any]:
    """Run llama-bench and parse JSON output for prompt (pp) and decode (tg) tok/s."""
    cmd = [
        bench_bin,
        "-m",
        model_path,
        "-t",
        str(threads),
        "-b",
        str(n_batch),
        "-fa",
        str(flash_attn),
        "-ctk",
        cache_type,
        "-ctv",
        cache_type,
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    preexec = None
    if taskset_cores and hasattr(os, "sched_setaffinity"):
        cores = parse_cpu_mask(taskset_cores)
        if cores:
            def _pin(cset: set[int] = cores) -> None:
                try:
                    os.sched_setaffinity(0, cset)
                except Exception:
                    pass

            preexec = _pin

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, preexec_fn=preexec)
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed: {res.stderr}")

    rows = json.loads(res.stdout)
    pp_ts = 0.0
    tg_ts = 0.0
    for row in rows:
        if row.get("n_prompt", 0) > 0:
            pp_ts = float(row.get("avg_ts", 0.0))
        elif row.get("n_gen", 0) > 0:
            tg_ts = float(row.get("avg_ts", 0.0))

    return {
        "model": Path(model_path).name,
        "threads": threads,
        "n_batch": n_batch,
        "flash_attn": flash_attn,
        "cache_type": cache_type,
        "taskset": taskset_cores or "none",
        "pp_tok_s": round(pp_ts, 2),
        "tg_tok_s": round(tg_ts, 2),
    }


def benchmark_latent_solver(iters: int = 30) -> dict[str, Any]:
    """Compare HRMLatentSolver latency across default threads/FP32 vs tuned AVX-512 BF16."""
    prompt = "Nim stone game with multiple quarries and alternating turns to win or lose."
    constraints = "1 <= N <= 10^5"

    # 1. Unoptimized baseline (4 threads, FP32)
    torch.set_num_threads(4)
    solver_fp32 = HRMLatentSolver(device="cpu", use_bf16_cpu=False)
    # Warmup
    solver_fp32.discover_invariant(prompt, constraints)
    t0 = time.perf_counter()
    for _ in range(iters):
        solver_fp32.discover_invariant(prompt, constraints)
    fp32_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    # 2. Optimized Zen 4 (physical cores, AVX-512 BF16)
    prof = detect_system_profile()
    torch.set_num_threads(prof.physical_cores)
    solver_bf16 = HRMLatentSolver(device="cpu", use_bf16_cpu=prof.has_avx512_bf16)
    solver_bf16.discover_invariant(prompt, constraints)
    t1 = time.perf_counter()
    for _ in range(iters):
        solver_bf16.discover_invariant(prompt, constraints)
    bf16_ms = ((time.perf_counter() - t1) * 1000.0) / iters

    speedup = round(fp32_ms / bf16_ms, 2) if bf16_ms > 0 else 1.0
    return {
        "fp32_4t_ms": round(fp32_ms, 2),
        "optimized_bf16_ms": round(bf16_ms, 2),
        "threads": prof.physical_cores,
        "bf16_enabled": prof.has_avx512_bf16,
        "speedup_x": speedup,
    }


def main() -> None:
    prof = detect_system_profile()
    rec = recommend_runtime_config(prof)
    if not prof.llama_bench_bin:
        raise RuntimeError("llama-bench binary not found.")

    models = [
        "models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
        "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
        "models/gguf/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
    ]
    primary_model = "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"

    print("=== 1. Thread Sweep on Qwen2.5-Coder-1.5B-Instruct-Q4_K_M ===")
    thread_sweep: list[dict[str, Any]] = []
    for t in [4, 6, 8, 10, 12, 16, 24]:
        row = run_llama_bench(prof.llama_bench_bin, primary_model, threads=t, n_batch=1024, flash_attn=1, cache_type="q8_0")
        print(f"  threads={t:2d} | pp={row['pp_tok_s']:7.2f} tok/s | tg={row['tg_tok_s']:6.2f} tok/s")
        thread_sweep.append(row)

    best_t_row = max(thread_sweep, key=lambda r: r["tg_tok_s"])
    best_t = int(best_t_row["threads"])

    print(f"\n=== 2. Batch, Flash-Attn, KV-Cache & Pinning Sweep (t={best_t}) ===")
    config_sweep: list[dict[str, Any]] = []
    for b in [512, 1024, 2048]:
        row = run_llama_bench(prof.llama_bench_bin, primary_model, threads=best_t, n_batch=b, flash_attn=1, cache_type="q8_0")
        print(f"  b={b:4d} fa=1 q8_0 | pp={row['pp_tok_s']:7.2f} tok/s | tg={row['tg_tok_s']:6.2f} tok/s")
        config_sweep.append(row)

    for fa, ct in [(0, "f16"), (1, "f16"), (1, "q8_0")]:
        row = run_llama_bench(prof.llama_bench_bin, primary_model, threads=best_t, n_batch=1024, flash_attn=fa, cache_type=ct)
        print(f"  b=1024 fa={fa} {ct:4s} | pp={row['pp_tok_s']:7.2f} tok/s | tg={row['tg_tok_s']:6.2f} tok/s")
        config_sweep.append(row)

    row_pin = run_llama_bench(
        prof.llama_bench_bin,
        primary_model,
        threads=best_t,
        n_batch=1024,
        flash_attn=1,
        cache_type="q8_0",
        taskset_cores=f"0-{max(0, best_t - 1)}",
    )
    print(f"  taskset=0-{max(0, best_t - 1)} | pp={row_pin['pp_tok_s']:7.2f} tok/s | tg={row_pin['tg_tok_s']:6.2f} tok/s")
    config_sweep.append(row_pin)

    print("\n=== 3. Per-Model Asymmetric Throughput (vs Legacy 8-thread b=512 fa=0 f16) ===")
    per_model: list[dict[str, Any]] = []
    for m in models:
        if not os.path.exists(m):
            continue
        legacy = run_llama_bench(prof.llama_bench_bin, m, threads=8, n_batch=512, flash_attn=0, cache_type="f16")
        opt_decode = run_llama_bench(
            prof.llama_bench_bin,
            m,
            threads=best_t,
            n_batch=1024,
            flash_attn=1,
            cache_type="f16",
            taskset_cores=f"0-{max(0, best_t - 1)}",
        )
        opt_prefill = run_llama_bench(
            prof.llama_bench_bin,
            m,
            threads=prof.physical_cores,
            n_batch=1024,
            flash_attn=1,
            cache_type="f16",
            taskset_cores=rec.get("llm_taskset"),
        )
        per_model.append(
            {
                "model": Path(m).name,
                "legacy_8t_b512_fa0": legacy,
                "optimized_decode": opt_decode,
                "optimized_prefill": opt_prefill,
            }
        )
        print(
            f"  {Path(m).name}: legacy(8t) tg={legacy['tg_tok_s']} pp={legacy['pp_tok_s']} -> "
            f"opt(decode {best_t}t / prefill {prof.physical_cores}t) "
            f"tg={opt_decode['tg_tok_s']} pp={opt_prefill['pp_tok_s']}"
        )

    print("\n=== 4. HRMLatentSolver Benchmark ===")
    latent_bench = benchmark_latent_solver()
    print(f"  {latent_bench}")

    report = {
        "system_profile": asdict(prof),
        "recommended_config": rec,
        "best_threads": best_t,
        "thread_sweep": thread_sweep,
        "config_sweep": config_sweep,
        "per_model_comparison": per_model,
        "latent_solver_benchmark": latent_bench,
    }
    out_path = Path("outputs/system_optimization_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved system optimization report to {out_path}")


if __name__ == "__main__":
    main()
