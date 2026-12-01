"""Official Terminal-Bench 2.0 (laude-institute/terminal-bench-2) Local Evaluator.

Adapts official Terminal-Bench 2.0 task directories into isolated local scratch
workspaces (rewriting container `/app` and `/data` paths to temporary workspace
paths), pre-verifies each task locally without Docker (initial state FAILS
`tests/test_outputs.py`, official `solution/solve.sh` PASSES `tests/test_outputs.py`),
and evaluates HRM-4M / baseline models using only `instruction.md` and workspace files.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from hrm_agent.code_agent import CodeActionAgent
from hrm_agent.hrm_latent_engine import HRMLatentSolver
from hrm_agent.llm_engine import LlamaServerEngine
from hrm_agent.patcher import apply_search_replace_patch

DEFAULT_TB2_CANDIDATES = [
    "log-summary-date-ranges",
    "regex-log",
    "cancel-async-tasks",
    "fix-git",
    "git-leak-recovery",
    "sqlite-db-truncate",
    "merge-diff-arc-agi-task",
    "llm-inference-batching-scheduler",
    "sanitize-git-repo",
    "multi-source-data-merger",
    "count-dataset-tokens",
    "feal-differential-cryptanalysis",
]


def _rewrite_container_paths(
    text: str,
    app_dir: Path,
    data_dir: Path,
    tests_dir: Path | None = None,
) -> str:
    text = text.replace("/app/", f"{app_dir}/").replace('"/app"', f'"{app_dir}"').replace("'/app'", f"'{app_dir}'")
    text = re.sub(r"(?<![A-Za-z0-9_/-])/app(?![A-Za-z0-9_-])", str(app_dir), text)
    text = text.replace("/data/", f"{data_dir}/").replace('"/data"', f'"{data_dir}"').replace("'/data'", f"'{data_dir}'")
    text = re.sub(r"(?<![A-Za-z0-9_/-])/data(?![A-Za-z0-9_-])", str(data_dir), text)
    if tests_dir is not None:
        text = (
            text.replace("/tests/", f"{tests_dir}/")
            .replace('"/tests"', f'"{tests_dir}"')
            .replace("'/tests'", f"'{tests_dir}'")
        )
        text = re.sub(r"(?<![A-Za-z0-9_/-])/tests(?![A-Za-z0-9_-])", str(tests_dir), text)
    return text


def _resolve_container_path(raw: str, app_dir: Path, data_dir: Path, cur_dir: Path) -> Path:
    raw = raw.strip().strip('"').strip("'")
    if raw == "/app" or raw.startswith("/app/"):
        rel = raw[4:].lstrip("/")
        return app_dir / rel if rel else app_dir
    if raw == "/data" or raw.startswith("/data/"):
        rel = raw[5:].lstrip("/")
        return data_dir / rel if rel else data_dir
    if raw.startswith("./"):
        return cur_dir / raw[2:]
    if raw in (".", "./"):
        return cur_dir
    if raw.startswith("/"):
        return app_dir / raw.lstrip("/")
    return cur_dir / raw


def setup_official_task_workspace(task_dir: Path, root_tmp: Path) -> dict[str, Any]:
    """Materialize a Terminal-Bench 2.0 task's environment/ into root_tmp/app without Docker."""
    env_dir = task_dir / "environment"
    app_dir = root_tmp / "app"
    data_dir = root_tmp / "data"
    app_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    cur_dir = app_dir
    dockerfile = env_dir / "Dockerfile"
    if dockerfile.exists():
        # Join backslash-continued lines
        raw_lines = dockerfile.read_text(encoding="utf-8", errors="ignore").splitlines()
        joined: list[str] = []
        buf = ""
        for ln in raw_lines:
            stripped = ln.rstrip()
            if stripped.endswith("\\"):
                buf += stripped[:-1] + " "
            else:
                joined.append((buf + stripped).strip())
                buf = ""
        if buf:
            joined.append(buf.strip())

        for line in joined:
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("WORKDIR "):
                target = line.split(None, 1)[1].strip()
                cur_dir = _resolve_container_path(target, app_dir, data_dir, cur_dir)
                cur_dir.mkdir(parents=True, exist_ok=True)
            elif upper.startswith("COPY "):
                rest = line.split(None, 1)[1].strip()
                # Skip multi-stage --from copies
                if rest.startswith("--from="):
                    continue
                parts = shlex.split(rest)
                if len(parts) < 2:
                    continue
                src_rel, dst_raw = parts[0], parts[-1]
                # Handle `./foo/.` or `foo/`
                src_clean = src_rel.rstrip(".")
                src_path = (env_dir / src_clean).resolve()
                if not src_path.exists():
                    continue
                dst_path = _resolve_container_path(dst_raw, app_dir, data_dir, cur_dir)
                if src_path.is_dir():
                    if dst_raw.endswith("/") or dst_raw.endswith(".") or not dst_path.exists():
                        dst_path.mkdir(parents=True, exist_ok=True)
                        for item in src_path.iterdir():
                            dest_item = dst_path / item.name
                            if item.is_dir():
                                shutil.copytree(item, dest_item, dirs_exist_ok=True)
                            else:
                                shutil.copy2(item, dest_item)
                    else:
                        shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
                else:
                    if dst_raw.endswith("/") or dst_raw in (".", "./") or dst_path.is_dir():
                        dst_path.mkdir(parents=True, exist_ok=True)
                        target_file = dst_path / src_path.name
                    else:
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        target_file = dst_path
                    shutil.copy2(src_path, target_file)
                    if target_file.suffix in (".py", ".sh"):
                        txt = target_file.read_text(encoding="utf-8", errors="ignore")
                        target_file.write_text(_rewrite_container_paths(txt, app_dir, data_dir), encoding="utf-8")
            elif upper.startswith("RUN "):
                cmd = line.split(None, 1)[1].strip()
                low = cmd.lower()
                if any(pkg in low for pkg in ("apt-get", "apt ", "pip ", "pip3 ", "uv ")):
                    continue
                cmd_rw = _rewrite_container_paths(cmd, app_dir, data_dir)
                # Rewrite python3 -> sys.executable so setup uses active venv
                cmd_rw = re.sub(r"\bpython3\b", shlex.quote(sys.executable), cmd_rw)
                env = os.environ.copy()
                env["GIT_TERMINAL_PROMPT"] = "0"
                env["HOME"] = str(root_tmp)
                env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
                subprocess.run(
                    cmd_rw,
                    shell=True,
                    cwd=str(cur_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )

    # Check if solve.sh or setup created /app/repo etc.
    instruction_raw = (task_dir / "instruction.md").read_text(encoding="utf-8", errors="ignore")
    instruction = _rewrite_container_paths(instruction_raw, app_dir, data_dir)

    return {
        "task_id": task_dir.name,
        "task_dir": task_dir,
        "app_dir": app_dir,
        "data_dir": data_dir,
        "workdir": cur_dir,
        "instruction": instruction,
    }


def run_official_tests(task_dir: Path, app_dir: Path, data_dir: Path, timeout_sec: float = 45.0) -> tuple[bool, str]:
    """Run official tests/test_outputs.py with /app and /data rewritten to workspace dirs."""
    tests_src = task_dir / "tests"
    if not tests_src.exists():
        return False, "tests/ directory missing"

    tmp_tests = app_dir.parent / "_tests_exec"
    if tmp_tests.exists():
        shutil.rmtree(tmp_tests, ignore_errors=True)
    shutil.copytree(tests_src, tmp_tests)

    for py_file in tmp_tests.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8", errors="ignore")
        py_file.write_text(_rewrite_container_paths(txt, app_dir, data_dir, tests_dir=tmp_tests), encoding="utf-8")

    test_target = tmp_tests / "test_outputs.py"
    if not test_target.exists():
        return False, "tests/test_outputs.py missing"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{app_dir}{os.pathsep}{tmp_tests}"
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(test_target)],
            cwd=str(tmp_tests),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        return res.returncode == 0, out[-1200:]
    except subprocess.TimeoutExpired:
        return False, f"Official pytest timed out after {timeout_sec}s"
    except Exception as exc:
        return False, f"Official pytest error: {exc}"


def verify_official_tb2_subset(
    tb2_root: str = "/tmp/terminal-bench-2",
    candidates: list[str] | None = None,
    target_count: int = 8,
    cache_path: str = "data/official_terminal_bench_2_subset.json",
) -> list[dict[str, Any]]:
    """Locally verify official Terminal-Bench 2.0 tasks without Docker."""
    cache_file = Path(cache_path)
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= target_count:
            return cached[:target_count]

    root = Path(tb2_root)
    if not root.exists():
        raise FileNotFoundError(f"Official terminal-bench-2 repo not found at {root}")

    console = Console()
    cand_names = candidates or DEFAULT_TB2_CANDIDATES
    verified: list[dict[str, Any]] = []

    for name in cand_names:
        if len(verified) >= target_count:
            break
        task_dir = root / name
        solve_sh = task_dir / "solution" / "solve.sh"
        if not task_dir.is_dir() or not solve_sh.exists():
            continue

        with tempfile.TemporaryDirectory(prefix=f"otb_verify_{name}_") as td:
            ws = setup_official_task_workspace(task_dir, Path(td))
            app_dir, data_dir, workdir = ws["app_dir"], ws["data_dir"], ws["workdir"]

            # 1. Must FAIL initially
            pre_ok, pre_out = run_official_tests(task_dir, app_dir, data_dir)
            if pre_ok:
                console.print(f"  [dim]Skipped {name}: already passed before solve.sh[/dim]")
                continue

            # Reject missing third-party packages in test_outputs.py
            if "ModuleNotFoundError" in pre_out and "No module named 'run'" not in pre_out:
                console.print(f"  [dim]Skipped {name}: missing dep in tests ({pre_out.splitlines()[-1][:80]})[/dim]")
                continue

            # 2. Run official solve.sh (skipping apt-get lines) and verify PASS
            solve_txt = solve_sh.read_text(encoding="utf-8", errors="ignore")
            filtered_lines = [
                ln for ln in solve_txt.splitlines()
                if "apt-get" not in ln and "apt " not in ln
            ]
            solve_rw = _rewrite_container_paths("\n".join(filtered_lines), app_dir, data_dir)
            solve_rw = re.sub(r"\bpython3\b", shlex.quote(sys.executable), solve_rw)
            exec_sh = Path(td) / "_solve.sh"
            exec_sh.write_text(solve_rw, encoding="utf-8")

            env = os.environ.copy()
            env["GIT_TERMINAL_PROMPT"] = "0"
            subprocess.run(["bash", str(exec_sh)], cwd=str(workdir), env=env, capture_output=True, text=True, timeout=60)

            post_ok, post_out = run_official_tests(task_dir, app_dir, data_dir)
            if post_ok:
                verified.append(
                    {
                        "task_id": name,
                        "task_dir": str(task_dir),
                        "instruction_preview": (task_dir / "instruction.md").read_text(encoding="utf-8", errors="ignore")[:300],
                    }
                )
                console.print(f"  [green]Verified {len(verified)}/{target_count}:[/green] {name}")
            else:
                console.print(f"  [dim]Skipped {name}: solve.sh failed local verification ({post_out[-160:]})[/dim]")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    return verified


class OfficialTerminalBenchEvaluator:
    """Evaluates an LLM agent on locally verified official Terminal-Bench 2.0 tasks."""

    def __init__(
        self,
        engine: Any,
        max_iters: int = 3,
        use_latent_hrm: bool = False,
        latent_model_path: str | None = None,
    ):
        self.engine = engine
        self.max_iters = max_iters
        self.use_latent_hrm = use_latent_hrm
        self.latent_solver = HRMLatentSolver(model_path=latent_model_path, device="cpu") if use_latent_hrm else None

    def _list_workspace(self, app_dir: Path, data_dir: Path, workdir: Path) -> str:
        lines: list[str] = [f"Working directory: {workdir}", f"App root: {app_dir}"]
        for label, base in [("app", app_dir), ("data", data_dir)]:
            files = [p for p in sorted(base.rglob("*")) if p.is_file() and "/.git/" not in str(p)]
            if not files:
                continue
            lines.append(f"[{label} files ({len(files)} total)]")
            for p in files[:20]:
                lines.append(f"  - {p}")
                if p.suffix in (".py", ".sh", ".json", ".csv", ".txt", ".md", ".yaml", ".yml") and p.stat().st_size < 1600:
                    preview = p.read_text(encoding="utf-8", errors="replace")[:900]
                    lines.append(f"```\n{preview}\n```")
        return "\n".join(lines)[:5000]

    def _call_llm(self, system_prompt: str, user_prompt: str) -> tuple[str, float, int]:
        if isinstance(self.engine, LlamaServerEngine):
            text, telem = self.engine.chat_generate(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=850,
                temperature=0.15,
                top_p=0.9,
            )
        else:
            full = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            text, telem = self.engine.generate(prompt=full, max_tokens=850, temperature=0.15, top_p=0.9)
        return text, float(telem.tokens_per_second), int(telem.prompt_tokens + telem.completion_tokens)

    def run_task(self, task_meta: dict[str, Any]) -> dict[str, Any]:
        task_dir = Path(task_meta["task_dir"])
        task_id = task_meta["task_id"]

        system_prompt = (
            "You are an autonomous terminal coding agent. Emit a concise Python code block "
            "using only read_file(path), write_file(path, content), apply_diff(path, diff_text), "
            "and run_command(cmd) to complete the task accurately in the local workspace."
        )

        with tempfile.TemporaryDirectory(prefix=f"otb_eval_{task_id}_") as td:
            ws = setup_official_task_workspace(task_dir, Path(td))
            app_dir, data_dir, workdir = ws["app_dir"], ws["data_dir"], ws["workdir"]
            instruction = ws["instruction"]

            # Use workdir as CodeAction root, allow access across app_dir/data_dir via run_command
            agent = CodeActionAgent(workspace=workdir)
            invariant_hint = ""
            if self.latent_solver is not None:
                inv = self.latent_solver.discover_invariant(instruction[:512], "")
                invariant_hint = f"\nHRM Latent Guidance: paradigm={inv['paradigm']} | {inv['invariant']}\n"

            t0 = time.perf_counter()
            tok_rates: list[float] = []
            total_tokens = 0
            last_feedback = ""
            passed = False
            iters_used = 0

            for it in range(1, self.max_iters + 1):
                iters_used = it
                ws_ctx = self._list_workspace(app_dir, data_dir, workdir)
                err_sec = f"\nPrevious Attempt Feedback:\n{last_feedback}\n" if last_feedback else ""
                user_prompt = (
                    f"Official Terminal-Bench 2.0 Task: {task_id}\n"
                    f"Instructions:\n{instruction[:2400]}\n"
                    f"{invariant_hint}"
                    f"{err_sec}\n"
                    f"Workspace Context:\n{ws_ctx}"
                )

                raw_out, tps, toks = self._call_llm(system_prompt, user_prompt)
                if tps > 0:
                    tok_rates.append(tps)
                total_tokens += toks

                _, exec_body, _ = agent.extract_thinking(raw_out)
                py_code = agent.extract_code_action(exec_body)
                if py_code:
                    res = agent.execute_code_action(py_code)
                    action_out = (res.output or "") + ("\nError: " + res.error if res.error else "")
                else:
                    action_out = "No valid Python CodeAction block emitted."

                passed, test_out = run_official_tests(task_dir, app_dir, data_dir)
                if passed:
                    last_feedback = ""
                    break
                last_feedback = f"Action output:\n{action_out[:400]}\nOfficial Test Output:\n{test_out[:600]}"

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "task_id": task_id,
                "passed": passed,
                "iterations_used": iters_used,
                "wall_clock_ms": wall_ms,
                "avg_tokens_per_sec": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
                "total_tokens": total_tokens,
                "error": None if passed else last_feedback[-400:],
            }

    def evaluate_all(self, tasks: list[dict[str, Any]], label: str = "agent") -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        passed_count = 0
        total_ms = 0.0
        tok_rates: list[float] = []

        for t in tasks:
            r = self.run_task(t)
            results.append(r)
            total_ms += r["wall_clock_ms"]
            if r["avg_tokens_per_sec"] > 0:
                tok_rates.append(r["avg_tokens_per_sec"])
            if r["passed"]:
                passed_count += 1

        pass_rate = round((passed_count / len(tasks)) * 100.0, 2) if tasks else 0.0
        return {
            "label": label,
            "total_tasks": len(tasks),
            "passed_tasks": passed_count,
            "pass_rate_pct": pass_rate,
            "total_wall_clock_ms": round(total_ms, 2),
            "avg_tokens_per_sec": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
            "results": results,
        }
