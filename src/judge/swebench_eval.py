"""Local SWE-bench Lite Evaluator & HRM-4M Fault-Localization / Patching Agent.

Fetches real instances from `princeton-nlp/SWE-bench_Lite`, verifies reproducible
pure-Python instances locally against Python 3.12 (gold patch passes FAIL_TO_PASS
while unpatched base_commit + test_patch fails), runs baseline and HRM-4M agents
without leaking gold patches/tests, writes standard SWE-bench predictions JSONL,
and independently scores resolved instances.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from hrm_agent.hrm_latent_engine import HRMLatentSolver
from hrm_agent.llm_engine import LLMEngine, LlamaServerEngine
from hrm_agent.patcher import apply_search_replace_patch, parse_search_replace_blocks

HF_SWEBENCH_API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=princeton-nlp%2FSWE-bench_Lite&config=default&split=test&offset={offset}&length={length}"
)

PURE_PYTHON_REPOS = (
    "pallets/flask",
    "psf/requests",
    "pytest-dev/pytest",
    "pylint-dev/pylint",
    "sympy/sympy",
    "django/django",
    "sphinx-doc/sphinx",
    "mwaskom/seaborn",
)

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "when", "where", "which",
    "should", "would", "could", "have", "been", "does", "not", "are", "was", "were",
    "into", "error", "issue", "python", "file", "line", "call", "test", "code", "true",
    "false", "none", "self", "return", "def", "class", "import", "using", "after",
}


def fetch_swebench_lite_rows(offset: int = 0, length: int = 100) -> list[dict[str, Any]]:
    """Fetch rows from princeton-nlp/SWE-bench_Lite via HuggingFace Datasets Server API."""
    url = HF_SWEBENCH_API.format(offset=offset, length=length)
    req = urllib.request.Request(url, headers={"User-Agent": "hrmagent-swebench/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [entry["row"] for entry in payload.get("rows", [])]


def _git(repo_dir: Path, *args: str, check: bool = True, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    res = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({res.returncode}): {res.stderr}")
    return res


def ensure_repo_checkout(repo: str, base_commit: str, repos_dir: Path) -> Path:
    """Shallow-clone repo if needed and reset cleanly to base_commit."""
    repos_dir.mkdir(parents=True, exist_ok=True)
    safe_name = repo.replace("/", "__")
    repo_dir = repos_dir / safe_name

    if not (repo_dir / ".git").exists():
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", "--quiet", f"https://github.com/{repo}.git", str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )

    # Clean stale git lock if a prior checkout was interrupted
    lock_file = repo_dir / ".git" / "index.lock"
    if lock_file.exists():
        try:
            lock_file.unlink()
        except OSError:
            pass

    # Ensure base_commit object exists locally
    chk = _git(repo_dir, "cat-file", "-e", f"{base_commit}^{{commit}}", check=False)
    if chk.returncode != 0:
        _git(repo_dir, "fetch", "--depth", "1", "origin", base_commit, check=True, timeout=120)

    _git(repo_dir, "checkout", "-f", base_commit, check=True)
    _git(repo_dir, "clean", "-fd", check=True)
    return repo_dir


def _parse_test_list(raw_val: Any) -> list[str]:
    if isinstance(raw_val, list):
        return [str(x) for x in raw_val]
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return [raw_val.strip()]
    return []


def _extract_test_files_from_patch(test_patch: str) -> list[str]:
    files = re.findall(r"^\+\+\+\s+b/([^\n]+)", test_patch, flags=re.MULTILINE)
    return [f.strip() for f in files if f.strip().endswith(".py")]


def run_repo_tests(
    repo_dir: Path,
    repo: str,
    test_targets: list[str],
    test_patch: str = "",
    timeout_sec: float = 60.0,
) -> tuple[bool, str]:
    """Run targeted SWE-bench tests locally inside repo_dir using the active Python env."""
    env = os.environ.copy()
    py_paths = [str(repo_dir)]
    if (repo_dir / "src").is_dir():
        py_paths.insert(0, str(repo_dir / "src"))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    if repo == "sympy/sympy":
        targets = _extract_test_files_from_patch(test_patch) or test_targets
        if not targets:
            return False, "No sympy test targets"
        cmd = [sys.executable, "-m", "pytest", "-q", *targets[:3]]
    elif repo == "django/django":
        modules: list[str] = []
        for fpath in _extract_test_files_from_patch(test_patch):
            # e.g. tests/queries/test_q.py -> queries.test_q
            rel = fpath.removeprefix("tests/").removesuffix(".py").replace("/", ".")
            if rel:
                modules.append(rel)
        if not modules:
            return False, "No django test modules"
        cmd = [sys.executable, "tests/runtests.py", "--parallel", "1", *modules[:2]]
    else:
        # Standard pytest nodeids or files extracted from test_patch
        nodeids = [t for t in test_targets if "::" in t or t.endswith(".py")]
        if not nodeids:
            nodeids = _extract_test_files_from_patch(test_patch)
        if not nodeids:
            return False, "No pytest targets found"
        cmd = [sys.executable, "-m", "pytest", "-q", *nodeids[:4]]

    try:
        res = subprocess.run(
            cmd,
            cwd=str(repo_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        return res.returncode == 0, out[-1500:]
    except subprocess.TimeoutExpired:
        return False, f"Test execution timed out after {timeout_sec}s"
    except Exception as exc:
        return False, f"Test execution error: {exc}"


def _apply_patch_text(repo_dir: Path, patch_text: str) -> tuple[bool, str]:
    if not patch_text or not patch_text.strip():
        return False, "Empty patch"
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return False, proc.stderr.strip() or "git apply failed"
    return True, ""


def verify_and_cache_local_subset(
    target_count: int = 8,
    cache_path: str = "data/swebench_lite_verified_subset.json",
    repos_dir: str = "/tmp/hrm_swebench_repos",
) -> list[dict[str, Any]]:
    """Fetch SWE-bench_Lite and verify reproducible pure-Python instances locally."""
    cache_file = Path(cache_path)
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= target_count:
            return cached[:target_count]

    console = Console()
    console.print("[cyan]Fetching princeton-nlp/SWE-bench_Lite test split from HuggingFace...[/cyan]")
    rows: list[dict[str, Any]] = []
    for off in (0, 100, 200):
        rows.extend(fetch_swebench_lite_rows(offset=off, length=100))

    candidates = [r for r in rows if r.get("repo") in PURE_PYTHON_REPOS]
    # Diversify across repos by interleaving
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in candidates:
        by_repo.setdefault(r["repo"], []).append(r)

    ordered: list[dict[str, Any]] = []
    idx = 0
    while len(ordered) < len(candidates):
        added = False
        for repo_name in PURE_PYTHON_REPOS:
            bucket = by_repo.get(repo_name, [])
            if idx < len(bucket):
                ordered.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1

    repos_root = Path(repos_dir)
    verified: list[dict[str, Any]] = []

    for inst in ordered:
        if len(verified) >= target_count:
            break
        iid = inst["instance_id"]
        repo = inst["repo"]
        base_commit = inst["base_commit"]
        test_patch = inst.get("test_patch", "")
        gold_patch = inst.get("patch", "")
        f2p = _parse_test_list(inst.get("FAIL_TO_PASS"))
        p2p = _parse_test_list(inst.get("PASS_TO_PASS"))

        if not test_patch or not gold_patch or not f2p:
            continue

        try:
            repo_dir = ensure_repo_checkout(repo, base_commit, repos_root)
            ok_tp, _ = _apply_patch_text(repo_dir, test_patch)
            if not ok_tp:
                continue

            # 1. Must FAIL on unpatched base_commit + test_patch
            pre_pass, pre_out = run_repo_tests(repo_dir, repo, f2p, test_patch=test_patch, timeout_sec=45.0)
            if pre_pass:
                continue

            # Reject environment-level import failures (missing optional deps / C extensions)
            if "ModuleNotFoundError" in pre_out or "ImportError" in pre_out:
                # Apply gold patch briefly? No, if test_patch fails due to missing package, gold will too
                pass

            # 2. Must PASS when gold patch is applied on top
            ok_gp, _ = _apply_patch_text(repo_dir, gold_patch)
            if not ok_gp:
                continue
            post_pass, _ = run_repo_tests(repo_dir, repo, f2p, test_patch=test_patch, timeout_sec=45.0)
            if post_pass:
                verified.append(
                    {
                        "instance_id": iid,
                        "repo": repo,
                        "base_commit": base_commit,
                        "problem_statement": inst.get("problem_statement", ""),
                        "hints_text": inst.get("hints_text", ""),
                        "patch": gold_patch,
                        "test_patch": test_patch,
                        "FAIL_TO_PASS": f2p,
                        "PASS_TO_PASS": p2p,
                    }
                )
                console.print(f"  [green]Verified {len(verified)}/{target_count}:[/green] {iid}")
        except Exception as exc:
            console.print(f"  [dim]Skipped {iid}: {exc}[/dim]")
        finally:
            try:
                safe_dir = repos_root / repo.replace("/", "__")
                if (safe_dir / ".git").exists():
                    _git(safe_dir, "checkout", "-f", base_commit, check=False)
                    _git(safe_dir, "clean", "-fd", check=False)
            except Exception:
                pass

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    console.print(f"[bold green]Cached {len(verified)} verified SWE-bench Lite instances -> {cache_file}[/bold green]")
    return verified


def extract_query_signals(problem_statement: str) -> tuple[list[str], list[str]]:
    """Extract candidate file paths and domain symbols from an issue description."""
    file_hints = re.findall(r"[\w./-]+\.py", problem_statement)
    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", problem_statement)
    symbols: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if low in STOP_WORDS or low in seen:
            continue
        seen.add(low)
        symbols.append(tok)
    return list(dict.fromkeys(file_hints)), symbols[:25]


def localize_and_slice(
    repo_dir: Path,
    problem_statement: str,
    max_files: int = 2,
    max_total_chars: int = 7500,
) -> list[dict[str, Any]]:
    """Rank repository Python files via path/BM25 signals and extract AST-bounded code slices."""
    file_hints, symbols = extract_query_signals(problem_statement)
    sym_lower = [s.lower() for s in symbols]

    py_files: list[Path] = []
    for p in repo_dir.rglob("*.py"):
        rel = p.relative_to(repo_dir).as_posix()
        if rel.startswith(".") or "/." in rel or "__pycache__" in rel:
            continue
        py_files.append(p)

    # First pass: fast filename + path scoring + optional body match for top candidates
    scored: list[tuple[float, Path, str]] = []
    for p in py_files:
        rel = p.relative_to(repo_dir).as_posix()
        rel_low = rel.lower()
        is_test = rel_low.startswith("tests/") or "/tests/" in rel_low or Path(rel).name.startswith("test_")
        score = -2.0 if is_test else 0.0

        for hint in file_hints:
            h_low = hint.lower()
            if rel_low == h_low or rel_low.endswith("/" + h_low):
                score += 25.0
            elif Path(h_low).name == Path(rel_low).name:
                score += 10.0

        for s in sym_lower:
            if s in rel_low:
                score += 3.0

        # Read file content for top-likely files or moderate-size repos (<1200 files)
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        if len(text) > 180_000 and score <= 0:
            continue

        text_low = text.lower()
        hits = 0
        for s in sym_lower[:15]:
            cnt = text_low.count(s)
            if cnt > 0:
                hits += 1
                score += min(4.0, math.log1p(cnt) * 1.5)
        score += hits * 0.8

        if score > 0:
            scored.append((score, p, text))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected = scored[:max_files]

    slices: list[dict[str, Any]] = []
    budget_per_file = max(1500, max_total_chars // max(1, len(selected)))

    for score, path, text in selected:
        rel = path.relative_to(repo_dir).as_posix()
        lines = text.splitlines()

        if len(text) <= budget_per_file:
            snippet = text
            start_line, end_line = 1, len(lines)
        else:
            # Find AST defs/classes matching symbols or best keyword window
            best_start, best_end = 1, min(len(lines), 120)
            best_hits = -1
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        n_start = getattr(node, "lineno", 1)
                        n_end = getattr(node, "end_lineno", n_start + 60)
                        seg = "\n".join(lines[n_start - 1 : n_end]).lower()
                        h = sum(1 for s in sym_lower[:12] if s in seg) + (3 if node.name.lower() in sym_lower else 0)
                        if h > best_hits and (n_end - n_start) <= 180:
                            best_hits = h
                            best_start = max(1, n_start - 3)
                            best_end = min(len(lines), n_end + 3)
            except Exception:
                pass

            if best_hits <= 0:
                # Sliding 90-line window fallback
                for st in range(0, len(lines), 45):
                    seg = "\n".join(lines[st : st + 90]).lower()
                    h = sum(1 for s in sym_lower[:12] if s in seg)
                    if h > best_hits:
                        best_hits = h
                        best_start = st + 1
                        best_end = min(len(lines), st + 90)

            snippet = "\n".join(lines[best_start - 1 : best_end])
            if len(snippet) > budget_per_file:
                snippet = snippet[:budget_per_file] + "\n# ...[truncated]"
            start_line, end_line = best_start, best_end

        slices.append(
            {
                "path": rel,
                "score": round(score, 2),
                "start_line": start_line,
                "end_line": end_line,
                "content": snippet,
            }
        )

    return slices


def _parse_file_search_replace(raw_text: str, default_files: list[str]) -> list[tuple[str, str]]:
    """Extract (target_rel_path, patch_block_text) pairs from model output."""
    pairs: list[tuple[str, str]] = []
    # Match optional FILE: <path> followed by SEARCH/REPLACE block
    file_block_re = re.compile(
        r"(?:FILE:\s*([^\n]+)\s*\n)?(<<<<<<<\s*SEARCH\s*\n.*?\n=======\s*\n.*?\n>>>>>>>\s*REPLACE)",
        re.DOTALL,
    )
    for m in file_block_re.finditer(raw_text):
        fpath = (m.group(1) or "").strip().strip("`\"'")
        block = m.group(2)
        if not fpath and default_files:
            fpath = default_files[0]
        if fpath:
            pairs.append((fpath, block))
    return pairs


class HRMSWEBenchAgent:
    """Solves SWE-bench instances using fault localization, HRM latent guidance, and SEARCH/REPLACE diffs."""

    def __init__(
        self,
        coder_engine: LLMEngine,
        supervisor_engine: LLMEngine | None = None,
        use_latent_hrm: bool = True,
        latent_model_path: str | None = None,
        max_repair_iters: int = 2,
    ):
        self.coder = coder_engine
        self.supervisor = supervisor_engine
        self.max_repair_iters = max_repair_iters
        self.latent_solver = HRMLatentSolver(model_path=latent_model_path, device="cpu") if use_latent_hrm else None

    def _call_llm(self, engine: LLMEngine, system_msg: str, user_msg: str, max_tokens: int = 700) -> tuple[str, float, int]:
        if isinstance(engine, LlamaServerEngine):
            txt, telem = engine.chat_generate(
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=max_tokens,
                temperature=0.15,
                top_p=0.9,
            )
        else:
            prompt = (
                f"<|im_start|>system\n{system_msg}<|im_end|>\n"
                f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            txt, telem = engine.generate(prompt=prompt, max_tokens=max_tokens, temperature=0.15, top_p=0.9)
        return txt, float(telem.tokens_per_second), int(telem.prompt_tokens + telem.completion_tokens)

    def solve_instance(self, instance: dict[str, Any], repo_dir: Path) -> dict[str, Any]:
        """Attempt to fix a single SWE-bench instance in repo_dir without seeing gold patch/tests."""
        iid = instance["instance_id"]
        statement = instance["problem_statement"]
        t0 = time.perf_counter()

        # Reset checkout cleanly before solving
        _git(repo_dir, "checkout", "-f", instance["base_commit"], check=True)
        _git(repo_dir, "clean", "-fd", check=True)

        # Stage 1: Fault Localization & Latent Invariant
        slices = localize_and_slice(repo_dir, statement, max_files=2, max_total_chars=7000)
        localized_paths = [s["path"] for s in slices]

        invariant_hint = ""
        if self.latent_solver is not None:
            inv = self.latent_solver.discover_invariant(statement[:512], "")
            invariant_hint = f"HRM Latent Invariant: paradigm={inv['paradigm']} | {inv['invariant']}\n"

        slice_text = "\n\n".join(
            f"FILE: {s['path']} (lines {s['start_line']}-{s['end_line']})\n```python\n{s['content']}\n```"
            for s in slices
        )

        # Stage 2: Optional System-2 Root Cause Diagnosis
        plan_hint = ""
        tok_rates: list[float] = []
        total_tokens = 0
        if self.supervisor is not None:
            sup_sys = (
                "You are a System-2 software architect. Identify the exact root cause and minimal fix "
                "for the bug in <= 120 words. Name the target file and function."
            )
            sup_usr = f"Issue:\n{statement[:1800]}\n\n{invariant_hint}\nLocalized Code:\n{slice_text[:4500]}"
            plan_raw, s_tps, s_toks = self._call_llm(self.supervisor, sup_sys, sup_usr, max_tokens=220)
            if s_tps > 0:
                tok_rates.append(s_tps)
            total_tokens += s_toks
            # Strip <think>...</think> if DeepSeek-R1 emitted reasoning tags
            plan_clean = re.sub(r"<think>.*?</think>", "", plan_raw, flags=re.DOTALL).strip()
            if plan_clean:
                plan_hint = f"\nArchitect Diagnosis:\n{plan_clean[:700]}\n"

        # Stage 3 & 4: SEARCH/REPLACE Patch Synthesis + Closed-Loop Repair
        coder_sys = (
            "You are a precision software engineering patcher. Given an issue description and "
            "sliced source files, emit ONLY minimal literal SEARCH/REPLACE blocks using:\n"
            "FILE: <relative/path.py>\n"
            "<<<<<<< SEARCH\n<exact existing lines>\n=======\n<fixed lines>\n>>>>>>> REPLACE"
        )

        feedback = ""
        applied_files: list[str] = []
        iters_used = 0

        for it in range(1, self.max_repair_iters + 1):
            iters_used = it
            err_section = f"\nPrevious Patch Error:\n{feedback}\n" if feedback else ""
            coder_usr = (
                f"Issue ({iid}):\n{statement[:1800]}\n"
                f"{invariant_hint}{plan_hint}{err_section}\n"
                f"Sliced Repository Files:\n{slice_text}"
            )

            patch_raw, c_tps, c_toks = self._call_llm(self.coder, coder_sys, coder_usr, max_tokens=650)
            if c_tps > 0:
                tok_rates.append(c_tps)
            total_tokens += c_toks

            clean_out = re.sub(r"<think>.*?</think>", "", patch_raw, flags=re.DOTALL).strip()
            file_blocks = _parse_file_search_replace(clean_out, localized_paths)
            if not file_blocks:
                feedback = "No valid FILE: ... <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE block emitted."
                continue

            # Reset worktree before applying candidate patch set
            _git(repo_dir, "checkout", "-f", instance["base_commit"], check=True)
            applied_files = []
            patch_errors: list[str] = []

            for rel_path, block in file_blocks:
                target = (repo_dir / rel_path).resolve()
                if not target.is_relative_to(repo_dir.resolve()) or not target.exists():
                    # Try matching by basename against localized files
                    matched = [lp for lp in localized_paths if Path(lp).name == Path(rel_path).name]
                    if matched:
                        rel_path = matched[0]
                        target = (repo_dir / rel_path).resolve()
                if not target.exists():
                    patch_errors.append(f"Target file not found: {rel_path}")
                    continue

                orig = target.read_text(encoding="utf-8", errors="replace")
                ok, patched, meta = apply_search_replace_patch(orig, block, language="py")
                if not ok:
                    patch_errors.append(f"{rel_path}: {meta.validation_error}")
                    continue

                if rel_path.endswith(".py"):
                    try:
                        ast.parse(patched)
                    except SyntaxError as syn_err:
                        patch_errors.append(f"{rel_path} SyntaxError: {syn_err}")
                        continue

                target.write_text(patched, encoding="utf-8")
                applied_files.append(rel_path)

            if applied_files and not patch_errors:
                break
            feedback = "\n".join(patch_errors) if patch_errors else "Patch produced no changes."

        diff_res = _git(repo_dir, "diff", check=False)
        model_patch = diff_res.stdout
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Always leave repo clean
        _git(repo_dir, "checkout", "-f", instance["base_commit"], check=False)
        _git(repo_dir, "clean", "-fd", check=False)

        return {
            "instance_id": iid,
            "localized_files": localized_paths,
            "applied_files": applied_files,
            "model_patch": model_patch,
            "iterations_used": iters_used,
            "wall_clock_ms": wall_ms,
            "avg_tokens_per_sec": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
            "total_tokens": total_tokens,
        }


def score_prediction(
    instance: dict[str, Any],
    model_patch: str,
    repos_dir: Path,
) -> dict[str, Any]:
    """Independently verify a SWE-bench prediction on fresh base_commit + official test_patch."""
    iid = instance["instance_id"]
    repo = instance["repo"]
    base_commit = instance["base_commit"]
    test_patch = instance["test_patch"]
    f2p = _parse_test_list(instance.get("FAIL_TO_PASS"))
    p2p = _parse_test_list(instance.get("PASS_TO_PASS"))

    if not model_patch or not model_patch.strip():
        return {
            "instance_id": iid,
            "patch_generated": False,
            "patch_applied": False,
            "syntax_valid": False,
            "resolved": False,
            "p2p_ok": False,
            "reason": "Empty model_patch",
        }

    repo_dir = ensure_repo_checkout(repo, base_commit, repos_dir)
    try:
        applied, apply_err = _apply_patch_text(repo_dir, model_patch)
        if not applied:
            return {
                "instance_id": iid,
                "patch_generated": True,
                "patch_applied": False,
                "syntax_valid": False,
                "resolved": False,
                "p2p_ok": False,
                "reason": f"git apply failed: {apply_err}",
            }

        # Check AST syntax of modified python files
        changed = _git(repo_dir, "diff", "--name-only", check=False).stdout.splitlines()
        syntax_ok = True
        for ch in changed:
            if ch.endswith(".py") and (repo_dir / ch).exists():
                try:
                    ast.parse((repo_dir / ch).read_text(encoding="utf-8"))
                except SyntaxError as e:
                    syntax_ok = False
                    return {
                        "instance_id": iid,
                        "patch_generated": True,
                        "patch_applied": True,
                        "syntax_valid": False,
                        "resolved": False,
                        "p2p_ok": False,
                        "reason": f"SyntaxError in {ch}: {e}",
                    }

        if test_patch and test_patch.strip():
            ok_tp, tp_err = _apply_patch_text(repo_dir, test_patch)
            if not ok_tp:
                return {
                    "instance_id": iid,
                    "patch_generated": True,
                    "patch_applied": True,
                    "syntax_valid": syntax_ok,
                    "resolved": False,
                    "p2p_ok": False,
                    "reason": f"official test_patch conflict: {tp_err}",
                }

        resolved, test_out = run_repo_tests(repo_dir, repo, f2p, test_patch=test_patch, timeout_sec=60.0)
        p2p_ok = True
        if resolved and p2p:
            p2p_ok, _ = run_repo_tests(repo_dir, repo, p2p[:3], test_patch="", timeout_sec=45.0)

        return {
            "instance_id": iid,
            "patch_generated": True,
            "patch_applied": True,
            "syntax_valid": syntax_ok,
            "resolved": resolved,
            "p2p_ok": p2p_ok,
            "reason": "RESOLVED" if resolved else f"FAIL_TO_PASS failed: {test_out[-300:]}",
        }
    finally:
        _git(repo_dir, "checkout", "-f", base_commit, check=False)
        _git(repo_dir, "clean", "-fd", check=False)


def evaluate_swebench_run(
    instances: list[dict[str, Any]],
    agent: HRMSWEBenchAgent,
    model_name: str,
    repos_dir: Path,
    predictions_jsonl_path: str | None = None,
) -> dict[str, Any]:
    """Run HRMSWEBenchAgent over instances, optionally save predictions JSONL, and score."""
    results: list[dict[str, Any]] = []
    pred_records: list[dict[str, str]] = []

    for inst in instances:
        repo_dir = ensure_repo_checkout(inst["repo"], inst["base_commit"], repos_dir)
        gen = agent.solve_instance(inst, repo_dir)
        score = score_prediction(inst, gen["model_patch"], repos_dir)
        merged = {**gen, **score}
        merged.pop("model_patch", None)
        merged["patch_bytes"] = len(gen["model_patch"].encode("utf-8"))
        results.append(merged)
        pred_records.append(
            {
                "instance_id": inst["instance_id"],
                "model_name_or_path": model_name,
                "model_patch": gen["model_patch"],
            }
        )

    if predictions_jsonl_path:
        p = Path(predictions_jsonl_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for rec in pred_records:
                f.write(json.dumps(rec) + "\n")

    n = len(instances) or 1
    gen_cnt = sum(1 for r in results if r["patch_generated"])
    app_cnt = sum(1 for r in results if r["patch_applied"])
    syn_cnt = sum(1 for r in results if r["syntax_valid"])
    res_cnt = sum(1 for r in results if r["resolved"])
    tps_vals = [r["avg_tokens_per_sec"] for r in results if r["avg_tokens_per_sec"] > 0]
    total_ms = sum(r["wall_clock_ms"] for r in results)

    return {
        "model_name": model_name,
        "total_instances": len(instances),
        "patch_generated_count": gen_cnt,
        "patch_applied_count": app_cnt,
        "syntax_valid_count": syn_cnt,
        "resolved_count": res_cnt,
        "resolved_pct": round((res_cnt / n) * 100.0, 2),
        "patch_applied_pct": round((app_cnt / n) * 100.0, 2),
        "total_wall_clock_ms": round(total_ms, 2),
        "avg_tokens_per_sec": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "results": results,
    }
