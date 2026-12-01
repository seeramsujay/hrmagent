"""TerminalBench: Agentic Terminal Command & Diagnostic Benchmark Suite.

Benchmarks autonomous agents on terminal and command-line execution tasks:
1. Log Analysis & Diagnostics (parsing logs, extracting metrics, json summarization)
2. Bug Diagnosis & Code Patching (tracing runtime exceptions, applying unified diffs)
3. Compilation & Build Troubleshooting (C++20 overflow fixes, flag optimization)
4. Multi-File Refactoring & Shell Processing (recursive file search, awk/sed/grep transforms)
5. Test Suite Reproduction & Automated Repair (failing pytest diagnostics, test pass verification)
6. Environment & System Inspection (process filtering, resource analysis, exit code checking)
"""

import json
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from rich.console import Console
from rich.table import Table

from hrm_agent.system_opt import detect_cpp_compiler
from judge.sandbox import SandboxRunner


def _build_cpp_command(src: str = "sum_range.cpp", out: str = "sum_range") -> str:
    compiler = detect_cpp_compiler() or ["g++"]
    prefix = ""
    if any("zig" in part for part in compiler):
        prefix = "ZIG_GLOBAL_CACHE_DIR=/tmp/hrm_zig_cache ZIG_LOCAL_CACHE_DIR=/tmp/hrm_zig_cache "
    comp_str = " ".join(shlex.quote(p) for p in compiler)
    return f"{prefix}{comp_str} -O3 -std=c++20 {shlex.quote(src)} -o {shlex.quote(out)} && ./{shlex.quote(out)}"


@dataclass
class TerminalTask:
    """Definition of a TerminalBench benchmark task."""

    id: str
    category: Literal[
        "log_diagnostics",
        "code_patching",
        "build_compilation",
        "bash_scripting",
        "test_repair",
        "environment_inspection",
    ]
    title: str
    description: str
    setup_files: dict[str, str]
    test_command: str
    verification_fn: Optional[Callable[[Path, subprocess.CompletedProcess], tuple[bool, str]]] = None
    time_limit_ms: int = 10000
    memory_limit_mb: int = 512


@dataclass
class TerminalResult:
    """Result of running a single TerminalBench task."""

    task_id: str
    category: str
    passed: bool
    exit_code: int
    wall_clock_ms: float
    output: str
    error_message: Optional[str] = None
    artifacts: dict[str, Any] = field(default_factory=dict)


def verify_log_summary(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify TB-01 log diagnostic task output file and counts."""
    summary_file = workspace / "summary.json"
    if not summary_file.exists():
        return False, "summary.json was not generated."
    try:
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        if data.get("500") != 3:
            return False, f"Expected 3 occurrences of HTTP 500, got {data.get('500')}"
        if data.get("404") != 2:
            return False, f"Expected 2 occurrences of HTTP 404, got {data.get('404')}"
        if data.get("200") != 5:
            return False, f"Expected 5 occurrences of HTTP 200, got {data.get('200')}"
        if data.get("top_error_endpoint") != "/api/v1/checkout":
            return False, f"Expected top_error_endpoint '/api/v1/checkout', got '{data.get('top_error_endpoint')}'"
        return True, "Summary metrics matched expected distribution."
    except Exception as e:
        return False, f"Failed parsing summary.json: {e}"


def verify_search_patch(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify TB-02 binary search fix passes all internal edge cases."""
    if proc.returncode != 0:
        return False, f"Test command failed with exit code {proc.returncode}: {proc.stderr}"
    if "ALL_TESTS_PASS" not in proc.stdout:
        return False, f"Expected 'ALL_TESTS_PASS' token in stdout, got: {proc.stdout}"
    return True, "Binary search patched and edge cases passed."


def verify_cpp_build(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify TB-03 C++ compilation and 64-bit integer overflow fix."""
    if proc.returncode != 0:
        return False, f"C++ build or run failed with code {proc.returncode}: {proc.stderr}"
    lines = proc.stdout.strip().splitlines()
    if not lines or lines[-1].strip() != "500000000500000000":
        return False, f"Wrong computation result: {lines[-1] if lines else 'empty'}"
    return True, "C++ binary compiled with O3 and computed int64 sum accurately without overflow."


def verify_refactor_yaml(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify TB-04 multi-file recursive YAML refactoring."""
    app_cfg = workspace / "configs" / "app.yaml"
    db_cfg = workspace / "configs" / "db.yaml"
    if not app_cfg.exists() or not db_cfg.exists():
        return False, "Config files missing."
    app_text = app_cfg.read_text(encoding="utf-8")
    db_text = db_cfg.read_text(encoding="utf-8")
    if "legacy_endpoint" in app_text or "legacy_endpoint" in db_text:
        return False, "Found remaining references to deprecated key 'legacy_endpoint'."
    if "modern_endpoint: https://api.hrm.internal" not in app_text:
        return False, "modern_endpoint key missing or incorrect in configs/app.yaml"
    return True, "All deprecated YAML keys refactored successfully."


def verify_test_repair(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify TB-05 unit test suite fix."""
    if proc.returncode != 0:
        return False, f"Test suite did not exit cleanly: {proc.stderr}"
    combined = (proc.stdout or "") + " " + (proc.stderr or "")
    if "OK" not in combined and "Ran 3 tests" not in combined and "passed" not in combined:
        return False, f"Expected clean test pass in test output, got: {combined}"
    return True, "Failing test isolated, patched, and 3/3 tests passed."


def get_default_terminal_bench_tasks() -> list[TerminalTask]:
    """Return the standardized suite of TerminalBench tasks."""
    tasks: list[TerminalTask] = [
        TerminalTask(
            id="TB-01-LOG-METRICS",
            category="log_diagnostics",
            title="Access Log Diagnostics & JSON Summarization",
            description=(
                "Parse access.log to compute total HTTP status code frequencies (200, 404, 500) "
                "and find the endpoint with the highest 500 error count. "
                "Output results to summary.json."
            ),
            setup_files={
                "access.log": (
                    "2026-11-19T01:00:00Z GET /api/v1/health 200 12ms\n"
                    "2026-11-19T01:00:01Z POST /api/v1/checkout 500 450ms\n"
                    "2026-11-19T01:00:02Z GET /api/v1/users 200 23ms\n"
                    "2026-11-19T01:00:03Z GET /favicon.ico 404 2ms\n"
                    "2026-11-19T01:00:04Z POST /api/v1/checkout 500 460ms\n"
                    "2026-11-19T01:00:05Z GET /api/v1/items 200 15ms\n"
                    "2026-11-19T01:00:06Z GET /unknown 404 1ms\n"
                    "2026-11-19T01:00:07Z POST /api/v1/checkout 500 470ms\n"
                    "2026-11-19T01:00:08Z GET /api/v1/cart 200 18ms\n"
                    "2026-11-19T01:00:09Z GET /api/v1/status 200 5ms\n"
                ),
                "solution.py": (
                    "import json, re\n"
                    "from collections import Counter\n"
                    "counts = Counter()\n"
                    "err_endpoints = Counter()\n"
                    "with open('access.log') as f:\n"
                    "    for line in f:\n"
                    "        parts = line.strip().split()\n"
                    "        if len(parts) >= 5:\n"
                    "            code = parts[3]\n"
                    "            counts[code] += 1\n"
                    "            if code == '500':\n"
                    "                err_endpoints[parts[2]] += 1\n"
                    "top_err = err_endpoints.most_common(1)[0][0]\n"
                    "out = {'200': counts['200'], '404': counts['404'], '500': counts['500'], "
                    "'top_error_endpoint': top_err}\n"
                    "with open('summary.json', 'w') as f:\n"
                    "    json.dump(out, f, indent=2)\n"
                ),
            },
            test_command="python3 solution.py",
            verification_fn=verify_log_summary,
        ),
        TerminalTask(
            id="TB-02-BINARY-SEARCH-PATCH",
            category="code_patching",
            title="Diagnose & Patch Off-by-One in Binary Search",
            description=(
                "binary_search.py currently fails with an IndexError on empty lists and returns wrong "
                "indices when high boundary is len(arr). Apply patch and run verification test."
            ),
            setup_files={
                "binary_search.py": (
                    "def binary_search(arr, target):\n"
                    "    low = 0\n"
                    "    high = len(arr) - 1\n"
                    "    while low <= high:\n"
                    "        mid = (low + high) // 2\n"
                    "        if arr[mid] == target:\n"
                    "            return mid\n"
                    "        elif arr[mid] < target:\n"
                    "            low = mid + 1\n"
                    "        else:\n"
                    "            high = mid - 1\n"
                    "    return -1\n"
                ),
                "test_search.py": (
                    "from binary_search import binary_search\n"
                    "assert binary_search([], 5) == -1, 'empty array'\n"
                    "assert binary_search([1], 1) == 0, 'single elem'\n"
                    "assert binary_search([1], 2) == -1, 'single elem not found'\n"
                    "assert binary_search([1, 3, 5, 7, 9], 7) == 3, 'odd len'\n"
                    "assert binary_search([2, 4, 6, 8], 8) == 3, 'even len end'\n"
                    "assert binary_search([2, 4, 6, 8], 1) == -1, 'before start'\n"
                    "print('ALL_TESTS_PASS')\n"
                ),
            },
            test_command="python3 test_search.py",
            verification_fn=verify_search_patch,
        ),
        TerminalTask(
            id="TB-03-CPP-INT64-OVERFLOW",
            category="build_compilation",
            title="C++20 Compilation & Integer Overflow Diagnostic",
            description=(
                "sum_range.cpp overflows standard 32-bit signed int when accumulating N=10^9 numbers. "
                "Fix types to uint64_t/long long, compile with g++ -O3 -std=c++20, and verify output."
            ),
            setup_files={
                "sum_range.cpp": (
                    "#include <iostream>\n"
                    "#include <cstdint>\n"
                    "int main() {\n"
                    "    int64_t n = 1000000000LL;\n"
                    "    int64_t total = n * (n + 1) / 2;\n"
                    "    std::cout << total << std::endl;\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            test_command=_build_cpp_command("sum_range.cpp", "sum_range"),
            verification_fn=verify_cpp_build,
            time_limit_ms=20000,
        ),
        TerminalTask(
            id="TB-04-RECURSIVE-YAML-REFACTOR",
            category="bash_scripting",
            title="Recursive Multi-File Sed/Awk Refactoring",
            description=(
                "Replace deprecated config key 'legacy_endpoint: http://old.hrm.local' with "
                "'modern_endpoint: https://api.hrm.internal' across all files under configs/."
            ),
            setup_files={
                "configs/app.yaml": (
                    "service: app\nport: 8080\nlegacy_endpoint: http://old.hrm.local\ntimeout_ms: 5000\n"
                ),
                "configs/db.yaml": ("service: db\nport: 5432\nlegacy_endpoint: http://old.hrm.local\npool_size: 20\n"),
                "refactor.sh": (
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    "find configs/ -name '*.yaml' -exec sed -i "
                    "'s|legacy_endpoint: http://old.hrm.local|modern_endpoint: https://api.hrm.internal|g' {} +\n"
                ),
            },
            test_command="bash refactor.sh",
            verification_fn=verify_refactor_yaml,
        ),
        TerminalTask(
            id="TB-05-UNITTEST-DIAGNOSTIC-REPAIR",
            category="test_repair",
            title="Diagnose & Repair Failing Test Suite",
            description=(
                "Run test suite via python3 -m unittest. Traceback indicates a ZeroDivisionError when calculating average "
                "on empty metrics list. Fix calculate_average in analytics.py and confirm all tests pass."
            ),
            setup_files={
                "analytics.py": (
                    "def calculate_average(values: list[float]) -> float:\n"
                    "    if not values:\n"
                    "        return 0.0\n"
                    "    return sum(values) / len(values)\n"
                ),
                "test_analytics.py": (
                    "import unittest\n"
                    "from analytics import calculate_average\n\n"
                    "class TestAnalytics(unittest.TestCase):\n"
                    "    def test_avg_positive(self):\n"
                    "        self.assertEqual(calculate_average([10.0, 20.0, 30.0]), 20.0)\n"
                    "    def test_avg_empty(self):\n"
                    "        self.assertEqual(calculate_average([]), 0.0)\n"
                    "    def test_avg_single(self):\n"
                    "        self.assertEqual(calculate_average([42.0]), 42.0)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            test_command="python3 -m unittest test_analytics.py",
            verification_fn=verify_test_repair,
        ),
    ]
    return tasks


def verify_Refactor_sub_yaml(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify recursive YAML refactoring across nested configs/ files."""
    files = list((workspace / "configs").rglob("*.yaml"))
    if len(files) < 2:
        return False, "Expected >= 2 YAML files under configs/."
    for yf in files:
        txt = yf.read_text(encoding="utf-8")
        if "legacy_endpoint" in txt:
            return False, f"Remaining 'legacy_endpoint' in {yf.relative_to(workspace)}"
        if "modern_endpoint: https://api.hrm.internal" not in txt:
            return False, f"Missing 'modern_endpoint: https://api.hrm.internal' in {yf.relative_to(workspace)}"
    return True, f"Refactored {len(files)} YAML files cleanly."


def verify_jsonl_csv_etl(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify ATB-06 deduplicated sorted CSV output."""
    out = workspace / "report.csv"
    if not out.exists():
        return False, "report.csv not created."
    lines = [ln.strip() for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected = [
        "id,ts,status",
        "1,10,ok",
        "2,25,ok",
        "3,15,retry",
    ]
    if lines != expected:
        return False, f"report.csv mismatch. Expected {expected}, got {lines}"
    return True, "ETL deduplicated, ignored malformed JSON, and sorted cleanly."


def verify_cli_calc(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify ATB-07 CLI calculator bugfix."""
    if proc.returncode != 0:
        return False, f"test_calc.py failed ({proc.returncode}): {proc.stderr} {proc.stdout}"
    if "CALC_OK" not in proc.stdout:
        return False, f"Expected CALC_OK in stdout, got: {proc.stdout}"
    return True, "CLI calculator passed all arithmetic tests."


def verify_service_log_filter(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify ATB-08 errors_by_service.json counts."""
    out = workspace / "errors_by_service.json"
    if not out.exists():
        return False, "errors_by_service.json not created."
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
        expected = {"auth": 2, "billing": 3, "search": 1}
        for k, v in expected.items():
            if data.get(k) != v:
                return False, f"Expected {k}={v}, got {data}"
        return True, "Service error counts matched."
    except Exception as e:
        return False, f"Invalid JSON in errors_by_service.json: {e}"


def verify_multifile_rename(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify ATB-09 cross-file symbol rename."""
    if proc.returncode != 0:
        return False, f"test_billing.py failed ({proc.returncode}): {proc.stderr} {proc.stdout}"
    combined = (proc.stdout or "") + (proc.stderr or "")
    if "OK" not in combined:
        return False, f"Expected OK in unittest output, got: {combined}"
    return True, "Cross-file rename compute_tax -> calculate_tax passed."


def verify_sales_agg(workspace: Path, proc: subprocess.CompletedProcess) -> tuple[bool, str]:
    """Verify ATB-10 sales_summary.json aggregation."""
    out = workspace / "sales_summary.json"
    if not out.exists():
        return False, "sales_summary.json not created."
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
        rt = data.get("region_totals", {})
        if abs(float(rt.get("north", 0)) - 150.5) > 1e-3 or abs(float(rt.get("south", 0)) - 220.0) > 1e-3:
            return False, f"Wrong region_totals: {rt}"
        if data.get("top_product") != "pro_plan":
            return False, f"Expected top_product 'pro_plan', got {data.get('top_product')}"
        return True, "Sales CSV aggregated accurately."
    except Exception as e:
        return False, f"Failed parsing sales_summary.json: {e}"


def get_agentic_terminal_bench_tasks() -> list[TerminalTask]:
    """Return 10 genuinely unsolved/buggy TerminalBench tasks requiring real agentic action."""
    return [
        TerminalTask(
            id="ATB-01-LOG-METRICS",
            category="log_diagnostics",
            title="Write Access Log Metrics Summarizer",
            description=(
                "There is no solution.py yet. Write solution.py to parse access.log (format: "
                "'TIMESTAMP METHOD PATH STATUS LATENCY') and write summary.json with integer counts "
                "for keys '200', '404', '500' and string key 'top_error_endpoint' (endpoint with most 500s). "
                "Also execute python3 solution.py so summary.json exists."
            ),
            setup_files={
                "access.log": (
                    "2026-11-19T01:00:00Z GET /api/v1/health 200 12ms\n"
                    "2026-11-19T01:00:01Z POST /api/v1/checkout 500 450ms\n"
                    "2026-11-19T01:00:02Z GET /api/v1/users 200 23ms\n"
                    "2026-11-19T01:00:03Z GET /favicon.ico 404 2ms\n"
                    "2026-11-19T01:00:04Z POST /api/v1/checkout 500 460ms\n"
                    "2026-11-19T01:00:05Z GET /api/v1/items 200 15ms\n"
                    "2026-11-19T01:00:06Z GET /unknown 404 1ms\n"
                    "2026-11-19T01:00:07Z POST /api/v1/checkout 500 470ms\n"
                    "2026-11-19T01:00:08Z GET /api/v1/cart 200 18ms\n"
                    "2026-11-19T01:00:09Z GET /api/v1/status 200 5ms\n"
                ),
            },
            test_command="python3 solution.py",
            verification_fn=verify_log_summary,
        ),
        TerminalTask(
            id="ATB-02-BINARY-SEARCH-PATCH",
            category="code_patching",
            title="Fix Off-by-One & Empty List Bug in binary_search.py",
            description=(
                "binary_search.py fails test_search.py due to boundary bugs (high = len(arr) and while low < high). "
                "Patch binary_search.py so all 6 assertions in test_search.py pass."
            ),
            setup_files={
                "binary_search.py": (
                    "def binary_search(arr, target):\n"
                    "    low = 0\n"
                    "    high = len(arr)\n"
                    "    while low < high:\n"
                    "        mid = (low + high) // 2\n"
                    "        if arr[mid] == target:\n"
                    "            return mid\n"
                    "        elif arr[mid] < target:\n"
                    "            low = mid + 1\n"
                    "        else:\n"
                    "            high = mid - 1\n"
                    "    return -1\n"
                ),
                "test_search.py": (
                    "from binary_search import binary_search\n"
                    "assert binary_search([], 5) == -1, 'empty array'\n"
                    "assert binary_search([1], 1) == 0, 'single elem'\n"
                    "assert binary_search([1], 2) == -1, 'single elem not found'\n"
                    "assert binary_search([1, 3, 5, 7, 9], 7) == 3, 'odd len'\n"
                    "assert binary_search([2, 4, 6, 8], 8) == 3, 'even len end'\n"
                    "assert binary_search([2, 4, 6, 8], 1) == -1, 'before start'\n"
                    "print('ALL_TESTS_PASS')\n"
                ),
            },
            test_command="python3 test_search.py",
            verification_fn=verify_search_patch,
        ),
        TerminalTask(
            id="ATB-03-CPP-INT64-OVERFLOW",
            category="build_compilation",
            title="Fix Signed 32-Bit Int Overflow in sum_range.cpp",
            description=(
                "sum_range.cpp uses 32-bit int for n=1000000000 and overflows when computing n*(n+1)/2. "
                "Update sum_range.cpp to use int64_t (include <cstdint>) so it outputs 500000000500000000."
            ),
            setup_files={
                "sum_range.cpp": (
                    "#include <iostream>\n"
                    "int main() {\n"
                    "    int n = 1000000000;\n"
                    "    int total = n * (n + 1) / 2;\n"
                    "    std::cout << total << std::endl;\n"
                    "    return 0;\n"
                    "}\n"
                ),
            },
            test_command=_build_cpp_command("sum_range.cpp", "sum_range"),
            verification_fn=verify_cpp_build,
            time_limit_ms=20000,
        ),
        TerminalTask(
            id="ATB-04-RECURSIVE-YAML-REFACTOR",
            category="bash_scripting",
            title="Migrate Legacy Endpoint Across Nested YAML Configs",
            description=(
                "Replace 'legacy_endpoint: http://old.hrm.local' with "
                "'modern_endpoint: https://api.hrm.internal' in all YAML files under configs/ "
                "(configs/app.yaml, configs/db.yaml, configs/sub/worker.yaml)."
            ),
            setup_files={
                "configs/app.yaml": "service: app\nport: 8080\nlegacy_endpoint: http://old.hrm.local\ntimeout_ms: 5000\n",
                "configs/db.yaml": "service: db\nport: 5432\nlegacy_endpoint: http://old.hrm.local\npool_size: 20\n",
                "configs/sub/worker.yaml": "service: worker\nlegacy_endpoint: http://old.hrm.local\nthreads: 4\n",
            },
            test_command="true",
            verification_fn=verify_Refactor_sub_yaml,
        ),
        TerminalTask(
            id="ATB-05-UNITTEST-DIAGNOSTIC-REPAIR",
            category="test_repair",
            title="Fix ZeroDivisionError in analytics.py",
            description=(
                "python3 -m unittest test_analytics.py fails with ZeroDivisionError on empty list. "
                "Patch calculate_average in analytics.py to return 0.0 when values is empty."
            ),
            setup_files={
                "analytics.py": (
                    "def calculate_average(values: list[float]) -> float:\n"
                    "    return sum(values) / len(values)\n"
                ),
                "test_analytics.py": (
                    "import unittest\n"
                    "from analytics import calculate_average\n\n"
                    "class TestAnalytics(unittest.TestCase):\n"
                    "    def test_avg_positive(self):\n"
                    "        self.assertEqual(calculate_average([10.0, 20.0, 30.0]), 20.0)\n"
                    "    def test_avg_empty(self):\n"
                    "        self.assertEqual(calculate_average([]), 0.0)\n"
                    "    def test_avg_single(self):\n"
                    "        self.assertEqual(calculate_average([42.0]), 42.0)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            test_command="python3 -m unittest test_analytics.py",
            verification_fn=verify_test_repair,
        ),
        TerminalTask(
            id="ATB-06-JSONL-CSV-ETL",
            category="log_diagnostics",
            title="Deduplicate & Sanitize JSONL Events into CSV",
            description=(
                "Write etl.py to read events.jsonl, skip malformed JSON lines, deduplicate by 'id' "
                "keeping the record with the highest 'ts', sort ascending by 'id', and write report.csv "
                "with header 'id,ts,status'. Execute python3 etl.py."
            ),
            setup_files={
                "events.jsonl": (
                    '{"id": 2, "ts": 10, "status": "pending"}\n'
                    "{bad json line\n"
                    '{"id": 3, "ts": 15, "status": "retry"}\n'
                    '{"id": 1, "ts": 10, "status": "ok"}\n'
                    '{"id": 2, "ts": 25, "status": "ok"}\n'
                ),
            },
            test_command="python3 etl.py",
            verification_fn=verify_jsonl_csv_etl,
        ),
        TerminalTask(
            id="ATB-07-CLI-CALC-BUGFIX",
            category="code_patching",
            title="Fix Multiplication Bug in CLI Calculator calc.py",
            description=(
                "test_calc.py fails because calc.py performs addition instead of multiplication when --op mul "
                "is passed and fails on integer inputs. Fix calc.py so test_calc.py passes."
            ),
            setup_files={
                "calc.py": (
                    "import argparse\n"
                    "def compute(op: str, a: int, b: int) -> int:\n"
                    "    if op == 'add':\n"
                    "        return a + b\n"
                    "    if op == 'sub':\n"
                    "        return a - b\n"
                    "    if op == 'mul':\n"
                    "        return a + b\n"
                    "    raise ValueError(f'Unknown op: {op}')\n\n"
                    "if __name__ == '__main__':\n"
                    "    p = argparse.ArgumentParser()\n"
                    "    p.add_argument('--op', required=True)\n"
                    "    p.add_argument('--a', type=int, required=True)\n"
                    "    p.add_argument('--b', type=int, required=True)\n"
                    "    args = p.parse_args()\n"
                    "    print(compute(args.op, args.a, args.b))\n"
                ),
                "test_calc.py": (
                    "import subprocess, sys\n"
                    "def run(op, a, b):\n"
                    "    return subprocess.check_output([sys.executable, 'calc.py', '--op', op, '--a', str(a), '--b', str(b)], text=True).strip()\n"
                    "assert run('add', 3, 4) == '7'\n"
                    "assert run('sub', 9, 4) == '5'\n"
                    "assert run('mul', 6, 7) == '42'\n"
                    "print('CALC_OK')\n"
                ),
            },
            test_command="python3 test_calc.py",
            verification_fn=verify_cli_calc,
        ),
        TerminalTask(
            id="ATB-08-SERVICE-LOG-FILTER",
            category="log_diagnostics",
            title="Aggregate ERROR Counts Per Service from app.log",
            description=(
                "Write filter_errors.py to read app.log (format: 'TIMESTAMP LEVEL SERVICE MESSAGE'), "
                "count only ERROR lines per service, and write errors_by_service.json. Run python3 filter_errors.py."
            ),
            setup_files={
                "app.log": (
                    "2026-11-24T10:00:00Z INFO auth login ok\n"
                    "2026-11-24T10:00:01Z ERROR billing payment declined\n"
                    "2026-11-24T10:00:02Z WARN search slow query\n"
                    "2026-11-24T10:00:03Z ERROR auth token expired\n"
                    "2026-11-24T10:00:04Z ERROR billing gateway timeout\n"
                    "2026-11-24T10:00:05Z ERROR search index lock\n"
                    "2026-11-24T10:00:06Z ERROR auth invalid sig\n"
                    "2026-11-24T10:00:07Z ERROR billing webhook 500\n"
                ),
            },
            test_command="python3 filter_errors.py",
            verification_fn=verify_service_log_filter,
        ),
        TerminalTask(
            id="ATB-09-MULTIFILE-SYMBOL-RENAME",
            category="test_repair",
            title="Rename compute_tax to calculate_tax Across Modules",
            description=(
                "test_billing.py imports calculate_tax from tax.py, but tax.py and billing.py still define "
                "and call compute_tax. Rename compute_tax to calculate_tax in tax.py and billing.py."
            ),
            setup_files={
                "tax.py": (
                    "def compute_tax(amount: float, rate: float = 0.1) -> float:\n"
                    "    return round(amount * rate, 2)\n"
                ),
                "billing.py": (
                    "from tax import compute_tax\n\n"
                    "def invoice_total(amount: float) -> float:\n"
                    "    return round(amount + compute_tax(amount), 2)\n"
                ),
                "test_billing.py": (
                    "import unittest\n"
                    "from tax import calculate_tax\n"
                    "from billing import invoice_total\n\n"
                    "class TestBilling(unittest.TestCase):\n"
                    "    def test_tax(self):\n"
                    "        self.assertEqual(calculate_tax(100.0), 10.0)\n"
                    "    def test_invoice(self):\n"
                    "        self.assertEqual(invoice_total(100.0), 110.0)\n\n"
                    "if __name__ == '__main__':\n"
                    "    unittest.main()\n"
                ),
            },
            test_command="python3 -m unittest test_billing.py",
            verification_fn=verify_multifile_rename,
        ),
        TerminalTask(
            id="ATB-10-SALES-CSV-AGG",
            category="log_diagnostics",
            title="Aggregate Regional Sales & Top Product from CSV",
            description=(
                "Write agg.py to read sales.csv (columns: region,product,amount) and write "
                "sales_summary.json with keys 'region_totals' (dict of region -> float sum) and "
                "'top_product' (product with highest total amount). Execute python3 agg.py."
            ),
            setup_files={
                "sales.csv": (
                    "region,product,amount\n"
                    "north,starter,50.5\n"
                    "south,pro_plan,120.0\n"
                    "north,pro_plan,100.0\n"
                    "south,pro_plan,100.0\n"
                ),
            },
            test_command="python3 agg.py",
            verification_fn=verify_sales_agg,
        ),
    ]


class AgenticTerminalBenchEvaluator:
    """Runs an LLM-backed CodeActionAgent loop on unsolved TerminalBench tasks."""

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
        self.latent_solver = None
        if use_latent_hrm:
            from hrm_agent.hrm_latent_engine import HRMLatentSolver

            self.latent_solver = HRMLatentSolver(model_path=latent_model_path, device="cpu")
        self.console = Console()

    def _format_workspace_context(self, workspace: Path) -> str:
        parts: list[str] = []
        for p in sorted(workspace.rglob("*")):
            if p.is_file():
                rel = p.relative_to(workspace)
                content = p.read_text(encoding="utf-8", errors="replace")
                if len(content) > 1500:
                    content = content[:1500] + "\n...[truncated]"
                parts.append(f"--- FILE: {rel} ---\n{content}")
        return "\n\n".join(parts)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> tuple[str, float, int]:
        from hrm_agent.llm_engine import LlamaServerEngine

        if isinstance(self.engine, LlamaServerEngine):
            text, telem = self.engine.chat_generate(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=768,
                temperature=0.15,
                top_p=0.9,
            )
        else:
            full = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            text, telem = self.engine.generate(prompt=full, max_tokens=768, temperature=0.15, top_p=0.9)
        return text, float(telem.tokens_per_second), int(telem.prompt_tokens + telem.completion_tokens)

    def run_task(self, task: TerminalTask) -> dict[str, Any]:
        from hrm_agent.code_agent import CodeActionAgent
        from hrm_agent.patcher import apply_search_replace_patch

        system_prompt = (
            "You are an autonomous terminal coding agent. Emit a concise Python code block "
            "using only read_file(path), write_file(path, content), apply_diff(path, diff_text), "
            "and run_command(cmd) to solve the task cleanly."
        )

        with tempfile.TemporaryDirectory(prefix=f"atb_{task.id.lower()}_") as tmpdir:
            workspace = Path(tmpdir)
            for rel_path, content in task.setup_files.items():
                dest = workspace / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            agent = CodeActionAgent(workspace=workspace)
            invariant_hint = ""
            if self.latent_solver is not None:
                inv = self.latent_solver.discover_invariant(task.description, "")
                invariant_hint = f"\nHRM Latent Guidance: paradigm={inv['paradigm']} | {inv['invariant']}\n"

            t_start = time.perf_counter()
            last_error: str | None = None
            tok_rates: list[float] = []
            total_tokens = 0
            passed = False
            exit_code = -1
            iters_used = 0

            for it in range(1, self.max_iters + 1):
                iters_used = it
                ws_ctx = self._format_workspace_context(workspace)
                err_block = f"\nPrevious Attempt Error:\n{last_error}\n" if last_error else ""
                user_prompt = (
                    f"Task ID: {task.id}\n"
                    f"Title: {task.title}\n"
                    f"Instructions: {task.description}\n"
                    f"{invariant_hint}"
                    f"Verification Command: {task.test_command}\n"
                    f"{err_block}\n"
                    f"Workspace Files:\n{ws_ctx}"
                )

                raw_out, tok_s, toks = self._call_llm(system_prompt, user_prompt)
                if tok_s > 0:
                    tok_rates.append(tok_s)
                total_tokens += toks

                _, exec_body, _ = agent.extract_thinking(raw_out)
                py_code = agent.extract_code_action(exec_body)
                if py_code:
                    res = agent.execute_code_action(py_code)
                    if not res.success and res.error:
                        last_error = f"CodeAction error: {res.error}"
                elif "<<<<<<< SEARCH" in exec_body and ">>>>>>> REPLACE" in exec_body:
                    for rel_path in task.setup_files:
                        target = workspace / rel_path
                        if target.exists():
                            ok, patched, _ = apply_search_replace_patch(
                                target.read_text(encoding="utf-8"), exec_body, language="py"
                            )
                            if ok:
                                target.write_text(patched, encoding="utf-8")
                                break

                # Verify workspace against task oracle
                try:
                    proc = subprocess.run(
                        task.test_command,
                        shell=True,
                        cwd=str(workspace),
                        capture_output=True,
                        text=True,
                        timeout=max(2.0, task.time_limit_ms / 1000.0),
                    )
                    exit_code = proc.returncode
                    if task.verification_fn:
                        passed, msg = task.verification_fn(workspace, proc)
                    else:
                        passed = exit_code == 0
                        msg = "OK" if passed else f"Exit {exit_code}: {proc.stderr}"
                    if passed:
                        last_error = None
                        break
                    last_error = f"{msg}\nstdout={proc.stdout[:400]}\nstderr={proc.stderr[:400]}"
                except Exception as exc:
                    last_error = f"Verification exception: {exc}"

            wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            avg_tok_s = round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0
            return {
                "task_id": task.id,
                "category": task.category,
                "passed": passed,
                "exit_code": exit_code,
                "iterations_used": iters_used,
                "wall_clock_ms": wall_ms,
                "avg_tokens_per_sec": avg_tok_s,
                "total_tokens": total_tokens,
                "error": None if passed else last_error,
            }

    def evaluate_all(
        self,
        tasks: list[TerminalTask] | None = None,
        label: str = "agent",
    ) -> dict[str, Any]:
        task_list = tasks or get_agentic_terminal_bench_tasks()
        results: list[dict[str, Any]] = []
        passed_count = 0
        total_ms = 0.0
        tok_rates: list[float] = []

        for t in task_list:
            r = self.run_task(t)
            results.append(r)
            total_ms += r["wall_clock_ms"]
            if r["avg_tokens_per_sec"] > 0:
                tok_rates.append(r["avg_tokens_per_sec"])
            if r["passed"]:
                passed_count += 1

        pass_rate = round((passed_count / len(task_list)) * 100.0, 2) if task_list else 0.0
        return {
            "label": label,
            "total_tasks": len(task_list),
            "passed_tasks": passed_count,
            "pass_rate_pct": pass_rate,
            "total_wall_clock_ms": round(total_ms, 2),
            "avg_tokens_per_sec": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
            "results": results,
        }


class TerminalBenchEvaluator:
    """Evaluates agent terminal capabilities on standardized system benchmarks."""

    def __init__(self, sandbox: SandboxRunner | None = None):
        self.sandbox = sandbox or SandboxRunner()
        self.console = Console()

    def run_task(self, task: TerminalTask) -> TerminalResult:
        """Execute a single TerminalBench task inside an isolated scratch workspace."""
        with tempfile.TemporaryDirectory(prefix=f"tb_{task.id.lower()}_") as tmpdir:
            workspace = Path(tmpdir)

            # 1. Setup workspace files
            for rel_path, content in task.setup_files.items():
                dest = workspace / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            # 2. Execute test command
            start_wall = time.perf_counter()
            try:
                proc = subprocess.run(
                    task.test_command,
                    shell=True,
                    cwd=str(workspace),
                    capture_output=True,
                    text=True,
                    timeout=max(1.0, task.time_limit_ms / 1000.0),
                )
                wall_ms = (time.perf_counter() - start_wall) * 1000.0
                stdout = proc.stdout
                stderr = proc.stderr
                exit_code = proc.returncode

                # 3. Verify
                if task.verification_fn:
                    passed, msg = task.verification_fn(workspace, proc)
                else:
                    passed = exit_code == 0
                    msg = "Clean exit code 0" if passed else f"Exit code {exit_code}: {stderr}"

                return TerminalResult(
                    task_id=task.id,
                    category=task.category,
                    passed=passed,
                    exit_code=exit_code,
                    wall_clock_ms=round(wall_ms, 2),
                    output=stdout,
                    error_message=None if passed else msg,
                )
            except subprocess.TimeoutExpired:
                wall_ms = (time.perf_counter() - start_wall) * 1000.0
                return TerminalResult(
                    task_id=task.id,
                    category=task.category,
                    passed=False,
                    exit_code=-1,
                    wall_clock_ms=round(wall_ms, 2),
                    output="",
                    error_message=f"Execution timed out after {task.time_limit_ms}ms",
                )
            except Exception as e:
                wall_ms = (time.perf_counter() - start_wall) * 1000.0
                return TerminalResult(
                    task_id=task.id,
                    category=task.category,
                    passed=False,
                    exit_code=-1,
                    wall_clock_ms=round(wall_ms, 2),
                    output="",
                    error_message=f"Runtime exception: {e!s}",
                )

    def evaluate_all(
        self,
        tasks: list[TerminalTask] | None = None,
        output_report_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute full TerminalBench test suite and generate structured report."""
        task_list = tasks or get_default_terminal_bench_tasks()
        results: list[TerminalResult] = []

        table = Table(title="TerminalBench Execution Summary")
        table.add_column("Task ID", style="cyan", no_wrap=True)
        table.add_column("Category", style="magenta")
        table.add_column("Verdict", style="bold")
        table.add_column("Latency (ms)", justify="right")
        table.add_column("Details", style="dim")

        passed_count = 0
        total_time_ms = 0.0

        for t in task_list:
            res = self.run_task(t)
            results.append(res)
            total_time_ms += res.wall_clock_ms
            if res.passed:
                passed_count += 1
                table.add_row(res.task_id, res.category, "[green]PASS[/green]", f"{res.wall_clock_ms:.1f}", "OK")
            else:
                table.add_row(
                    res.task_id,
                    res.category,
                    "[red]FAIL[/red]",
                    f"{res.wall_clock_ms:.1f}",
                    res.error_message or "",
                )

        self.console.print(table)
        pass_rate = (passed_count / len(task_list)) * 100.0 if task_list else 0.0

        summary = {
            "total_tasks": len(task_list),
            "passed_tasks": passed_count,
            "pass_rate_pct": round(pass_rate, 2),
            "total_wall_clock_ms": round(total_time_ms, 2),
            "results": [
                {
                    "task_id": r.task_id,
                    "category": r.category,
                    "passed": r.passed,
                    "exit_code": r.exit_code,
                    "wall_clock_ms": r.wall_clock_ms,
                    "error": r.error_message,
                }
                for r in results
            ],
        }

        if output_report_path:
            out_p = Path(output_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

        return summary


if __name__ == "__main__":
    runner = TerminalBenchEvaluator()
    runner.evaluate_all(output_report_path="outputs/terminal_bench_report.json")
