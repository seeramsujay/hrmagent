"""Tests for Agentic TerminalBench, SWE-bench evaluator, and trained HRMLatentSolver."""

import json
import subprocess
from pathlib import Path

from hrm_agent.hrm_latent_engine import HRMLatentSolver
from hrm_agent.llm_engine import MockLLMEngine
from judge.swebench_eval import (
    HRMSWEBenchAgent,
    _parse_file_search_replace,
    localize_and_slice,
    score_prediction,
)
from judge.terminal_bench import (
    AgenticTerminalBenchEvaluator,
    get_agentic_terminal_bench_tasks,
)


def test_agentic_terminal_bench_tasks_fail_initially(tmp_path):
    """Verify every ATB task genuinely fails before any agent intervention."""
    tasks = get_agentic_terminal_bench_tasks()
    assert len(tasks) == 10

    for t in tasks:
        ws = tmp_path / t.id
        ws.mkdir(parents=True, exist_ok=True)
        for rel, content in t.setup_files.items():
            dest = ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        proc = subprocess.run(t.test_command, shell=True, cwd=str(ws), capture_output=True, text=True)
        if t.verification_fn:
            passed, _ = t.verification_fn(ws, proc)
        else:
            passed = proc.returncode == 0
        assert passed is False, f"{t.id} unexpectedly passed without agent action!"


def test_agentic_terminal_bench_evaluator_with_mock():
    """Verify AgenticTerminalBenchEvaluator executes CodeAction and verifies workspace."""
    tasks = get_agentic_terminal_bench_tasks()[:1]  # ATB-01-LOG-METRICS
    mock_resp = (
        "```python\n"
        "write_file('solution.py', '''import json\n"
        "from collections import Counter\n"
        "c, e = Counter(), Counter()\n"
        "for ln in open('access.log'):\n"
        "    p = ln.split()\n"
        "    if len(p) >= 5:\n"
        "        c[p[3]] += 1\n"
        "        if p[3] == '500': e[p[2]] += 1\n"
        "json.dump({'200': c['200'], '404': c['404'], '500': c['500'], "
        "'top_error_endpoint': e.most_common(1)[0][0]}, open('summary.json', 'w'))\n"
        "''')\n"
        "```"
    )
    ev = AgenticTerminalBenchEvaluator(MockLLMEngine([mock_resp]), max_iters=1, use_latent_hrm=False)
    report = ev.evaluate_all(tasks=tasks, label="mock-test")
    assert report["passed_tasks"] == 1
    assert report["pass_rate_pct"] == 100.0


def test_swebench_localization_and_patch_flow(tmp_path):
    """Verify fault localization, SEARCH/REPLACE -> git diff, and independent scoring."""
    repo = tmp_path / "mini__repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

    pkg = repo / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "math_ops.py").write_text(
        "def safe_div(a: float, b: float) -> float:\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    (repo / "test_math_ops.py").write_text(
        "from pkg.math_ops import safe_div\n"
        "def test_zero():\n"
        "    assert safe_div(10, 0) == 0.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    base_commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    slices = localize_and_slice(repo, "Calling safe_div(10, 0) in pkg/math_ops.py raises ZeroDivisionError")
    assert len(slices) >= 1
    assert slices[0]["path"] == "pkg/math_ops.py"

    patch_reply = (
        "FILE: pkg/math_ops.py\n"
        "<<<<<<< SEARCH\n"
        "def safe_div(a: float, b: float) -> float:\n"
        "    return a / b\n"
        "=======\n"
        "def safe_div(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n"
        ">>>>>>> REPLACE"
    )
    parsed = _parse_file_search_replace(patch_reply, ["pkg/math_ops.py"])
    assert len(parsed) == 1 and parsed[0][0] == "pkg/math_ops.py"

    instance = {
        "instance_id": "mini__math-1",
        "repo": "mini/repo",
        "base_commit": base_commit,
        "problem_statement": "Calling safe_div(10, 0) in pkg/math_ops.py raises ZeroDivisionError.",
        "test_patch": "",
        "FAIL_TO_PASS": ["test_math_ops.py"],
        "PASS_TO_PASS": [],
    }
    agent = HRMSWEBenchAgent(coder_engine=MockLLMEngine([patch_reply]), use_latent_hrm=False, max_repair_iters=1)
    gen = agent.solve_instance(instance, repo)
    assert "if b == 0:" in gen["model_patch"]

    score = score_prediction(instance, gen["model_patch"], tmp_path)
    assert score["patch_generated"] is True
    assert score["patch_applied"] is True
    assert score["syntax_valid"] is True
    assert score["resolved"] is True


def test_trained_hrm_latent_checkpoint_reload(tmp_path):
    """Verify HRMLatentSolver loads checkpoint when present and preserves invariants."""
    ckpt = Path("outputs/checkpoints_hrm_latent/hrm_latent_reasoner.pt")
    if ckpt.exists():
        solver = HRMLatentSolver(model_path=str(ckpt), device="cpu")
        assert solver.checkpoint_loaded is True
        res = solver.discover_invariant("Parse access.log and output summary.json metrics", "")
        assert res["paradigm"] in (
            "terminal_diagnostics",
            "code_repair",
            "build_refactor",
            "greedy",
            "game_theory",
            "dynamic_programming",
            "shortest_path",
            "math_number_theory",
        )
        assert 0.0 <= res["paradigm_confidence"] <= 1.0


def test_official_tb2_path_rewriter_and_adapter(tmp_path):
    """Verify Official Terminal-Bench 2.0 container path rewriter and workspace setup."""
    from judge.official_terminal_bench import _rewrite_container_paths, setup_official_task_workspace

    app_dir = tmp_path / "app"
    data_dir = tmp_path / "data"
    tests_dir = tmp_path / "tests"
    rewritten = _rewrite_container_paths(
        "Read /app/logs and /data/src.csv, compare against /tests/test.json",
        app_dir,
        data_dir,
        tests_dir=tests_dir,
    )
    assert str(app_dir) in rewritten
    assert str(data_dir) in rewritten
    assert str(tests_dir) in rewritten
    assert "/app/" not in rewritten

    fake_task = tmp_path / "sample-task"
    (fake_task / "environment").mkdir(parents=True)
    (fake_task / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\nWORKDIR /app\n", encoding="utf-8")
    (fake_task / "instruction.md").write_text("Write /app/out.txt", encoding="utf-8")
    ws = setup_official_task_workspace(fake_task, tmp_path / "ws")
    assert ws["app_dir"].exists()
    assert str(ws["app_dir"]) in ws["instruction"]
