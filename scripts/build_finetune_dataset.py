#!/usr/bin/env python3
"""Build leakage-free, domain-aligned fine-tuning corpora for TerminalBench & SWE-bench.

All training examples target the exact problem categories and output formats
(Python CodeAction tool invocations for TerminalBench and minimal SEARCH/REPLACE
diff blocks for SWE-bench) while remaining 100% disjoint from all held-out
ATB-* evaluation tasks and SWE-bench_Lite test instances.
"""

from __future__ import annotations

import json
from pathlib import Path


def _chatml(system_msg: str, user_msg: str, assistant_msg: str) -> dict[str, str]:
    prompt = (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    completion = f"{assistant_msg}<|im_end|>"
    return {"prompt": prompt, "completion": completion}


TB_SYSTEM = (
    "You are an autonomous terminal coding agent. Emit a concise Python code block "
    "using only read_file(path), write_file(path, content), apply_diff(path, diff_text), "
    "and run_command(cmd) to solve the task cleanly."
)

SWE_SYSTEM = (
    "You are a precision software engineering patcher. Given an issue description and "
    "sliced source files, emit ONLY minimal literal SEARCH/REPLACE blocks using:\n"
    "FILE: <relative/path.py>\n"
    "<<<<<<< SEARCH\n...\n=======\n...\n>>>>>>> REPLACE"
)


def build_sft_examples() -> list[dict[str, str]]:
    """Construct ~40 disjoint TerminalBench + SWE-bench domain SFT examples."""
    examples: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # 1. TerminalBench-domain CodeAction pairs (20 disjoint examples)
    # ------------------------------------------------------------------
    tb_cases = [
        (
            "Workspace files:\n- nginx.log\nTask: Parse nginx.log and write status_counts.json with counts of 200, 403, 502 and top_path_502.",
            "```python\n"
            "import json\n"
            "from collections import Counter\n"
            "raw = read_file('nginx.log')\n"
            "codes, bad_paths = Counter(), Counter()\n"
            "for line in raw.splitlines():\n"
            "    parts = line.split()\n"
            "    if len(parts) >= 4:\n"
            "        codes[parts[3]] += 1\n"
            "        if parts[3] == '502':\n"
            "            bad_paths[parts[2]] += 1\n"
            "out = {'200': codes['200'], '403': codes['403'], '502': codes['502'], 'top_path_502': bad_paths.most_common(1)[0][0]}\n"
            "write_file('status_counts.json', json.dumps(out, indent=2))\n"
            "```",
        ),
        (
            "Workspace files:\n- merge_sort.py\n- test_sort.py\nFailing test: IndexError when list is empty or length 1.\nSource merge_sort.py:\ndef merge_sort(nums):\n    mid = len(nums) // 2\n    left = merge_sort(nums[:mid])\n    right = merge_sort(nums[mid:])\n    return merge(left, right)",
            "```python\n"
            "apply_diff('merge_sort.py', '''<<<<<<< SEARCH\n"
            "def merge_sort(nums):\n"
            "    mid = len(nums) // 2\n"
            "=======\n"
            "def merge_sort(nums):\n"
            "    if len(nums) <= 1:\n"
            "        return list(nums)\n"
            "    mid = len(nums) // 2\n"
            ">>>>>>> REPLACE''')\n"
            "print(run_command('python3 test_sort.py'))\n"
            "```",
        ),
        (
            "Workspace files:\n- fact_sum.cpp\nTask: Fix 32-bit signed integer overflow in fact_sum.cpp for N=20 factorial and verify build.\nSource fact_sum.cpp:\n#include <iostream>\nint main() {\n    int n = 20, ans = 1;\n    for (int i = 2; i <= n; ++i) ans *= i;\n    std::cout << ans << std::endl;\n    return 0;\n}",
            "```python\n"
            "apply_diff('fact_sum.cpp', '''<<<<<<< SEARCH\n"
            "#include <iostream>\n"
            "int main() {\n"
            "    int n = 20, ans = 1;\n"
            "    for (int i = 2; i <= n; ++i) ans *= i;\n"
            "=======\n"
            "#include <cstdint>\n"
            "#include <iostream>\n"
            "int main() {\n"
            "    int64_t n = 20, ans = 1;\n"
            "    for (int64_t i = 2; i <= n; ++i) ans *= i;\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
        (
            "Workspace files:\n- settings/prod.toml\n- settings/staging.toml\nTask: Replace 'old_broker = \"amqp://legacy:5672\"' with 'broker_url = \"amqp://bus.internal:5672\"' in all TOML files under settings/.",
            "```python\n"
            "for p in ['settings/prod.toml', 'settings/staging.toml']:\n"
            "    txt = read_file(p)\n"
            "    write_file(p, txt.replace('old_broker = \"amqp://legacy:5672\"', 'broker_url = \"amqp://bus.internal:5672\"'))\n"
            "```",
        ),
        (
            "Workspace files:\n- stats.py\n- test_stats.py\nTraceback: KeyError: 'count' when computing median on empty dict.\nSource stats.py:\ndef safe_ratio(payload: dict) -> float:\n    return payload['hits'] / payload['total']",
            "```python\n"
            "apply_diff('stats.py', '''<<<<<<< SEARCH\n"
            "def safe_ratio(payload: dict) -> float:\n"
            "    return payload['hits'] / payload['total']\n"
            "=======\n"
            "def safe_ratio(payload: dict) -> float:\n"
            "    total = payload.get('total', 0)\n"
            "    if not total:\n"
            "        return 0.0\n"
            "    return payload.get('hits', 0) / total\n"
            ">>>>>>> REPLACE''')\n"
            "print(run_command('python3 -m unittest test_stats.py'))\n"
            "```",
        ),
        (
            "Workspace files:\n- records.jsonl\nTask: Deduplicate records.jsonl by 'user_id' (keep latest timestamp), ignore invalid JSON lines, and write sorted output to users.csv.",
            "```python\n"
            "import csv, json\n"
            "latest = {}\n"
            "for line in read_file('records.jsonl').splitlines():\n"
            "    try:\n"
            "        obj = json.loads(line)\n"
            "    except Exception:\n"
            "        continue\n"
            "    uid = obj.get('user_id')\n"
            "    if uid is not None and (uid not in latest or obj['ts'] > latest[uid]['ts']):\n"
            "        latest[uid] = obj\n"
            "rows = sorted(latest.values(), key=lambda x: x['user_id'])\n"
            "lines = ['user_id,ts,role'] + [f\"{r['user_id']},{r['ts']},{r['role']}\" for r in rows]\n"
            "write_file('users.csv', '\\n'.join(lines) + '\\n')\n"
            "```",
        ),
        (
            "Workspace files:\n- cli_tool.py\n- test_cli.py\nBug: cli_tool.py parses --limit as string instead of int causing TypeError.\nSource cli_tool.py:\nimport sys\nargs = sys.argv[1:]\nlimit = args[args.index('--limit') + 1] if '--limit' in args else 10\nprint(','.join(str(i) for i in range(limit)))",
            "```python\n"
            "apply_diff('cli_tool.py', '''<<<<<<< SEARCH\n"
            "limit = args[args.index('--limit') + 1] if '--limit' in args else 10\n"
            "=======\n"
            "limit = int(args[args.index('--limit') + 1]) if '--limit' in args else 10\n"
            ">>>>>>> REPLACE''')\n"
            "print(run_command('python3 test_cli.py'))\n"
            "```",
        ),
        (
            "Workspace files:\n- helper.py\n- consumer.py\n- test_consumer.py\nTask: Rename function old_hash to secure_hash across helper.py, consumer.py, and test_consumer.py.",
            "```python\n"
            "for fname in ['helper.py', 'consumer.py', 'test_consumer.py']:\n"
            "    txt = read_file(fname)\n"
            "    write_file(fname, txt.replace('old_hash', 'secure_hash'))\n"
            "print(run_command('python3 -m unittest test_consumer.py'))\n"
            "```",
        ),
        (
            "Workspace files:\n- metrics.log\nTask: Filter WARN lines in metrics.log and write per-module counts to warn_summary.json.",
            "```python\n"
            "import json\n"
            "from collections import Counter\n"
            "counts = Counter()\n"
            "for line in read_file('metrics.log').splitlines():\n"
            "    parts = line.split()\n"
            "    if len(parts) >= 3 and parts[1] == 'WARN':\n"
            "        counts[parts[2]] += 1\n"
            "write_file('warn_summary.json', json.dumps(dict(counts), indent=2))\n"
            "```",
        ),
        (
            "Workspace files:\n- orders.csv\nTask: Aggregate total revenue per category from orders.csv and write top_category and totals to revenue.json.",
            "```python\n"
            "import csv, io, json\n"
            "from collections import defaultdict\n"
            "totals = defaultdict(float)\n"
            "reader = csv.DictReader(io.StringIO(read_file('orders.csv')))\n"
            "for row in reader:\n"
            "    totals[row['category']] += float(row['amount'])\n"
            "top = max(totals, key=totals.get)\n"
            "out = {'totals': {k: round(v, 2) for k, v in totals.items()}, 'top_category': top}\n"
            "write_file('revenue.json', json.dumps(out, indent=2))\n"
            "```",
        ),
        (
            "Workspace files:\n- ring_buf.py\n- test_ring.py\nBug: pop() raises IndexError instead of returning None when buffer is empty.\nSource ring_buf.py:\nclass RingBuffer:\n    def __init__(self):\n        self.items = []\n    def pop(self):\n        return self.items.pop(0)",
            "```python\n"
            "apply_diff('ring_buf.py', '''<<<<<<< SEARCH\n"
            "    def pop(self):\n"
            "        return self.items.pop(0)\n"
            "=======\n"
            "    def pop(self):\n"
            "        if not self.items:\n"
            "            return None\n"
            "        return self.items.pop(0)\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
        (
            "Workspace files:\n- mod_pow.cpp\nTask: Fix signed 32-bit overflow in (a * b) % mod inside mod_pow.cpp.\nSource mod_pow.cpp:\n#include <iostream>\nint mul_mod(int a, int b, int m) { return (a * b) % m; }",
            "```python\n"
            "apply_diff('mod_pow.cpp', '''<<<<<<< SEARCH\n"
            "#include <iostream>\n"
            "int mul_mod(int a, int b, int m) { return (a * b) % m; }\n"
            "=======\n"
            "#include <cstdint>\n"
            "#include <iostream>\n"
            "int64_t mul_mod(int64_t a, int64_t b, int64_t m) { return (a * b) % m; }\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
        (
            "Workspace files:\n- env/dev.env\n- env/prod.env\nTask: Migrate OLD_CACHE_HOST=localhost to CACHE_HOST=redis.internal across env/*.env.",
            "```python\n"
            "for p in ['env/dev.env', 'env/prod.env']:\n"
            "    write_file(p, read_file(p).replace('OLD_CACHE_HOST=localhost', 'CACHE_HOST=redis.internal'))\n"
            "```",
        ),
        (
            "Workspace files:\n- parser.py\n- test_parser.py\nBug: parse_kv strips quotes only on the left.\nSource parser.py:\ndef parse_kv(s: str) -> tuple[str, str]:\n    k, v = s.split('=', 1)\n    return k.strip(), v.lstrip('\"')",
            "```python\n"
            "apply_diff('parser.py', '''<<<<<<< SEARCH\n"
            "    return k.strip(), v.lstrip('\"')\n"
            "=======\n"
            "    return k.strip(), v.strip().strip('\"')\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
        (
            "Workspace files:\n- workers.log\nTask: Count CRASH lines per worker ID and output crash_report.json.",
            "```python\n"
            "import json\n"
            "from collections import Counter\n"
            "c = Counter()\n"
            "for line in read_file('workers.log').splitlines():\n"
            "    if 'CRASH' in line:\n"
            "        parts = line.split()\n"
            "        c[parts[2]] += 1\n"
            "write_file('crash_report.json', json.dumps(dict(c), indent=2))\n"
            "```",
        ),
        (
            "Workspace files:\n- pagination.py\n- test_pagination.py\nBug: slice_page(items, page=1, size=10) skips first element due to 0-based page assumption.\nSource pagination.py:\ndef slice_page(items, page, size):\n    start = page * size\n    return items[start : start + size]",
            "```python\n"
            "apply_diff('pagination.py', '''<<<<<<< SEARCH\n"
            "def slice_page(items, page, size):\n"
            "    start = page * size\n"
            "=======\n"
            "def slice_page(items, page, size):\n"
            "    start = max(0, (page - 1) * size)\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
        (
            "Workspace files:\n- validator.py\n- test_validator.py\nBug: validate_port rejects port 65535 due to '<' instead of '<='.\nSource validator.py:\ndef validate_port(port: int) -> bool:\n    return 1 <= port < 65535",
            "```python\n"
            "apply_diff('validator.py', '''<<<<<<< SEARCH\n"
            "    return 1 <= port < 65535\n"
            "=======\n"
            "    return 1 <= port <= 65535\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
        (
            "Workspace files:\n- pkg/a.py\n- pkg/b.py\n- test_pkg.py\nTask: Rename class LegacyClient to ModernClient in pkg/a.py, pkg/b.py, and test_pkg.py.",
            "```python\n"
            "for p in ['pkg/a.py', 'pkg/b.py', 'test_pkg.py']:\n"
            "    write_file(p, read_file(p).replace('LegacyClient', 'ModernClient'))\n"
            "print(run_command('python3 -m unittest test_pkg.py'))\n"
            "```",
        ),
        (
            "Workspace files:\n- inventory.csv\nTask: Sum quantity per warehouse in inventory.csv and write warehouse_totals.json.",
            "```python\n"
            "import csv, io, json\n"
            "from collections import Counter\n"
            "totals = Counter()\n"
            "for row in csv.DictReader(io.StringIO(read_file('inventory.csv'))):\n"
            "    totals[row['warehouse']] += int(row['qty'])\n"
            "write_file('warehouse_totals.json', json.dumps(dict(totals), indent=2))\n"
            "```",
        ),
        (
            "Workspace files:\n- prefix_sum.cpp\nTask: Fix 32-bit int overflow in prefix_sum.cpp accumulation.\nSource prefix_sum.cpp:\n#include <iostream>\n#include <vector>\nint main() {\n    int n = 100000;\n    int sum = 0;\n    for (int i = 1; i <= n; ++i) sum += i * 1000;\n    std::cout << sum << '\\n';\n}",
            "```python\n"
            "apply_diff('prefix_sum.cpp', '''<<<<<<< SEARCH\n"
            "    int n = 100000;\n"
            "    int sum = 0;\n"
            "    for (int i = 1; i <= n; ++i) sum += i * 1000;\n"
            "=======\n"
            "    long long n = 100000;\n"
            "    long long sum = 0;\n"
            "    for (long long i = 1; i <= n; ++i) sum += i * 1000;\n"
            ">>>>>>> REPLACE''')\n"
            "```",
        ),
    ]
    for q, a in tb_cases:
        examples.append(_chatml(TB_SYSTEM, q, a))

    # ------------------------------------------------------------------
    # 2. SWE-bench-domain issue -> SEARCH/REPLACE pairs (20 disjoint examples)
    # ------------------------------------------------------------------
    swe_cases = [
        (
            "Issue: passing tags=None raises TypeError: 'NoneType' object is not iterable.\n"
            "File: lib/tagging.py\ndef normalize_tags(tags):\n    return [t.strip().lower() for t in tags if t.strip()]",
            "FILE: lib/tagging.py\n<<<<<<< SEARCH\ndef normalize_tags(tags):\n    return [t.strip().lower() for t in tags if t.strip()]\n=======\ndef normalize_tags(tags):\n    if not tags:\n        return []\n    return [t.strip().lower() for t in tags if t.strip()]\n>>>>>>> REPLACE",
        ),
        (
            "Issue: mutable default list causes state leakage across calls to Widget().\n"
            "File: ui/widget.py\nclass Widget:\n    def __init__(self, children=[]):\n        self.children = children",
            "FILE: ui/widget.py\n<<<<<<< SEARCH\n    def __init__(self, children=[]):\n        self.children = children\n=======\n    def __init__(self, children=None):\n        self.children = list(children) if children is not None else []\n>>>>>>> REPLACE",
        ),
        (
            "Issue: RuntimeError: dictionary changed size during iteration when pruning expired keys.\n"
            "File: cache/store.py\ndef prune_expired(entries, now):\n    for k, exp in entries.items():\n        if exp < now:\n            del entries[k]",
            "FILE: cache/store.py\n<<<<<<< SEARCH\ndef prune_expired(entries, now):\n    for k, exp in entries.items():\n        if exp < now:\n            del entries[k]\n=======\ndef prune_expired(entries, now):\n    expired = [k for k, exp in entries.items() if exp < now]\n    for k in expired:\n        del entries[k]\n>>>>>>> REPLACE",
        ),
        (
            "Issue: zero step raises ValueError lazily or infinite loop instead of clear ValueError upfront.\n"
            "File: mathutils/seq.py\ndef frange(start, stop, step=1.0):\n    cur = start\n    while cur < stop:\n        yield cur\n        cur += step",
            "FILE: mathutils/seq.py\n<<<<<<< SEARCH\ndef frange(start, stop, step=1.0):\n    cur = start\n=======\ndef frange(start, stop, step=1.0):\n    if step == 0:\n        raise ValueError('step must not be zero')\n    cur = start\n>>>>>>> REPLACE",
        ),
        (
            "Issue: join_url doubles slashes when base ends with '/' and path starts with '/'.\n"
            "File: net/url.py\ndef join_url(base: str, path: str) -> str:\n    return f\"{base}/{path}\"",
            "FILE: net/url.py\n<<<<<<< SEARCH\ndef join_url(base: str, path: str) -> str:\n    return f\"{base}/{path}\"\n=======\ndef join_url(base: str, path: str) -> str:\n    return f\"{base.rstrip('/')}/{path.lstrip('/')}\"\n>>>>>>> REPLACE",
        ),
        (
            "Issue: boolean value True is treated as int 1 in format_scalar.\n"
            "File: ser/fmt.py\ndef format_scalar(val):\n    if isinstance(val, int):\n        return f'int:{val}'\n    if isinstance(val, bool):\n        return f'bool:{str(val).lower()}'\n    return str(val)",
            "FILE: ser/fmt.py\n<<<<<<< SEARCH\n    if isinstance(val, int):\n        return f'int:{val}'\n    if isinstance(val, bool):\n        return f'bool:{str(val).lower()}'\n=======\n    if isinstance(val, bool):\n        return f'bool:{str(val).lower()}'\n    if isinstance(val, int):\n        return f'int:{val}'\n>>>>>>> REPLACE",
        ),
        (
            "Issue: strip_prefix removes substring anywhere instead of only at start (uses lstrip!).\n"
            "File: text/clean.py\ndef strip_prefix(text: str, prefix: str) -> str:\n    return text.lstrip(prefix)",
            "FILE: text/clean.py\n<<<<<<< SEARCH\ndef strip_prefix(text: str, prefix: str) -> str:\n    return text.lstrip(prefix)\n=======\ndef strip_prefix(text: str, prefix: str) -> str:\n    if prefix and text.startswith(prefix):\n        return text[len(prefix):]\n    return text\n>>>>>>> REPLACE",
        ),
        (
            "Issue: deep_merge mutates the caller's base dictionary in place.\n"
            "File: cfg/merge.py\ndef deep_merge(base: dict, override: dict) -> dict:\n    for k, v in override.items():\n        if isinstance(v, dict) and isinstance(base.get(k), dict):\n            base[k] = deep_merge(base[k], v)\n        else:\n            base[k] = v\n    return base",
            "FILE: cfg/merge.py\n<<<<<<< SEARCH\ndef deep_merge(base: dict, override: dict) -> dict:\n    for k, v in override.items():\n        if isinstance(v, dict) and isinstance(base.get(k), dict):\n            base[k] = deep_merge(base[k], v)\n        else:\n            base[k] = v\n    return base\n=======\ndef deep_merge(base: dict, override: dict) -> dict:\n    out = dict(base)\n    for k, v in override.items():\n        if isinstance(v, dict) and isinstance(out.get(k), dict):\n            out[k] = deep_merge(out[k], v)\n        else:\n            out[k] = v\n    return out\n>>>>>>> REPLACE",
        ),
        (
            "Issue: regex special characters in literal pattern cause re.error in highlight().\n"
            "File: search/hl.py\nimport re\ndef highlight(text: str, term: str) -> str:\n    return re.sub(term, f'[{term}]', text)",
            "FILE: search/hl.py\n<<<<<<< SEARCH\ndef highlight(text: str, term: str) -> str:\n    return re.sub(term, f'[{term}]', text)\n=======\ndef highlight(text: str, term: str) -> str:\n    return re.sub(re.escape(term), lambda m: f'[{m.group(0)}]', text)\n>>>>>>> REPLACE",
        ),
        (
            "Issue: chunked() drops trailing partial chunk when len(seq) is not divisible by size.\n"
            "File: iterutils/batch.py\ndef chunked(seq, size):\n    return [seq[i : i + size] for i in range(0, len(seq) - len(seq) % size, size)]",
            "FILE: iterutils/batch.py\n<<<<<<< SEARCH\ndef chunked(seq, size):\n    return [seq[i : i + size] for i in range(0, len(seq) - len(seq) % size, size)]\n=======\ndef chunked(seq, size):\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [seq[i : i + size] for i in range(0, len(seq), size)]\n>>>>>>> REPLACE",
        ),
        (
            "Issue: truthy check 'if timeout:' treats timeout=0 as None/default.\n"
            "File: client/http.py\ndef resolve_timeout(timeout):\n    return timeout if timeout else 30.0",
            "FILE: client/http.py\n<<<<<<< SEARCH\ndef resolve_timeout(timeout):\n    return timeout if timeout else 30.0\n=======\ndef resolve_timeout(timeout):\n    return timeout if timeout is not None else 30.0\n>>>>>>> REPLACE",
        ),
        (
            "Issue: division by zero in variance() when len(xs) < 2.\n"
            "File: stats/var.py\ndef sample_variance(xs):\n    mean = sum(xs) / len(xs)\n    return sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)",
            "FILE: stats/var.py\n<<<<<<< SEARCH\ndef sample_variance(xs):\n    mean = sum(xs) / len(xs)\n    return sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)\n=======\ndef sample_variance(xs):\n    if len(xs) < 2:\n        return 0.0\n    mean = sum(xs) / len(xs)\n    return sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)\n>>>>>>> REPLACE",
        ),
        (
            "Issue: case-insensitive header lookup fails when header keys are lowercase.\n"
            "File: http/headers.py\ndef get_header(headers: dict, name: str, default=None):\n    return headers.get(name, default)",
            "FILE: http/headers.py\n<<<<<<< SEARCH\ndef get_header(headers: dict, name: str, default=None):\n    return headers.get(name, default)\n=======\ndef get_header(headers: dict, name: str, default=None):\n    target = name.lower()\n    for k, v in headers.items():\n        if k.lower() == target:\n            return v\n    return default\n>>>>>>> REPLACE",
        ),
        (
            "Issue: flatten_list recurses into strings causing characters to split.\n"
            "File: coll/flat.py\ndef flatten(items):\n    out = []\n    for x in items:\n        if hasattr(x, '__iter__'):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out",
            "FILE: coll/flat.py\n<<<<<<< SEARCH\n        if hasattr(x, '__iter__'):\n=======\n        if hasattr(x, '__iter__') and not isinstance(x, (str, bytes)):\n>>>>>>> REPLACE",
        ),
        (
            "Issue: NaN values break max_finite() comparison.\n"
            "File: num/agg.py\nimport math\ndef max_finite(vals):\n    return max(vals)",
            "FILE: num/agg.py\n<<<<<<< SEARCH\ndef max_finite(vals):\n    return max(vals)\n=======\ndef max_finite(vals):\n    finite = [v for v in vals if math.isfinite(v)]\n    if not finite:\n        raise ValueError('no finite values')\n    return max(finite)\n>>>>>>> REPLACE",
        ),
        (
            "Issue: file handle leaked on exception when reading JSON config.\n"
            "File: io/cfg.py\nimport json\ndef load_json(path):\n    f = open(path, 'r', encoding='utf-8')\n    return json.load(f)",
            "FILE: io/cfg.py\n<<<<<<< SEARCH\ndef load_json(path):\n    f = open(path, 'r', encoding='utf-8')\n    return json.load(f)\n=======\ndef load_json(path):\n    with open(path, 'r', encoding='utf-8') as f:\n        return json.load(f)\n>>>>>>> REPLACE",
        ),
        (
            "Issue: sort_versions sorts lexicographically ('1.10' < '1.2').\n"
            "File: pkg/ver.py\ndef sort_versions(vers):\n    return sorted(vers)",
            "FILE: pkg/ver.py\n<<<<<<< SEARCH\ndef sort_versions(vers):\n    return sorted(vers)\n=======\ndef sort_versions(vers):\n    return sorted(vers, key=lambda v: tuple(int(p) for p in v.split('.'))) \n>>>>>>> REPLACE",
        ),
        (
            "Issue: negative index passed to get_item returns element from end instead of raising IndexError.\n"
            "File: ds/vec.py\ndef get_item(items, idx: int):\n    return items[idx]",
            "FILE: ds/vec.py\n<<<<<<< SEARCH\ndef get_item(items, idx: int):\n    return items[idx]\n=======\ndef get_item(items, idx: int):\n    if idx < 0:\n        raise IndexError('negative index not allowed')\n    return items[idx]\n>>>>>>> REPLACE",
        ),
        (
            "Issue: empty string returns [''] from split_csv instead of [].\n"
            "File: parse/csvline.py\ndef split_csv(line: str) -> list[str]:\n    return [p.strip() for p in line.split(',')]",
            "FILE: parse/csvline.py\n<<<<<<< SEARCH\ndef split_csv(line: str) -> list[str]:\n    return [p.strip() for p in line.split(',')]\n=======\ndef split_csv(line: str) -> list[str]:\n    if not line.strip():\n        return []\n    return [p.strip() for p in line.split(',')]\n>>>>>>> REPLACE",
        ),
        (
            "Issue: retry decorator swallows the final exception and returns None.\n"
            "File: util/retry.py\ndef call_with_retry(fn, attempts=3):\n    for _ in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            pass",
            "FILE: util/retry.py\n<<<<<<< SEARCH\ndef call_with_retry(fn, attempts=3):\n    for _ in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            pass\n=======\ndef call_with_retry(fn, attempts=3):\n    last_err = None\n    for _ in range(attempts):\n        try:\n            return fn()\n        except Exception as exc:\n            last_err = exc\n    if last_err is not None:\n        raise last_err\n>>>>>>> REPLACE",
        ),
    ]
    for q, a in swe_cases:
        examples.append(_chatml(SWE_SYSTEM, q, a))

    return examples


def build_invariant_examples() -> list[dict[str, str]]:
    """Construct labeled domain invariant samples across all 8 HRM paradigms."""
    rows = [
        # terminal_diagnostics
        ("Parse nginx access log and summarize status codes into JSON", "Parse fields and aggregate counts into schema JSON", "terminal_diagnostics"),
        ("Filter WARN lines in metrics.log and count per module", "Filter severity tokens and aggregate Counter dictionary", "terminal_diagnostics"),
        ("Deduplicate records.jsonl by user_id and export sorted CSV", "Validate JSON rows, keep latest by ID, sort and emit CSV", "terminal_diagnostics"),
        ("Aggregate sales revenue per category from orders.csv", "Parse CSV rows with DictReader and compute grouped totals", "terminal_diagnostics"),
        ("Count worker CRASH occurrences from workers.log", "Scan log lines for failure markers and output JSON report", "terminal_diagnostics"),
        ("Compute histogram of HTTP latencies from service logs", "Parse numeric latency fields and compute summary metrics", "terminal_diagnostics"),
        ("Extract failed job IDs from CI output log", "Match error lines and emit structured summary JSON", "terminal_diagnostics"),
        ("Summarize disk usage rows from tabular CLI output", "Parse columns cleanly and sort descending by size", "terminal_diagnostics"),
        # code_repair
        ("passing None raises TypeError not iterable in normalize_tags", "Add explicit None/empty guard before iteration", "code_repair"),
        ("mutable default list leaks state across Widget instances", "Default argument to None and allocate fresh list inside __init__", "code_repair"),
        ("dictionary changed size during iteration in prune_expired", "Snapshot keys to delete before mutating dictionary", "code_repair"),
        ("strip_prefix uses lstrip and deletes unintended characters", "Check startswith(prefix) and slice exact prefix length", "code_repair"),
        ("truthy check treats timeout=0 as unset default", "Compare explicitly against None rather than boolean truthiness", "code_repair"),
        ("flatten recurses into string objects splitting characters", "Exclude str and bytes from recursive container flattening", "code_repair"),
        ("binary search off-by-one IndexError on empty or boundary array", "Clamp high=len(arr)-1 and loop while low <= high", "code_repair"),
        ("pagination skips first item due to 0-based page offset", "Compute start index with (page - 1) * size clamped >= 0", "code_repair"),
        # build_refactor
        ("fix 32-bit signed integer overflow in C++ factorial summation", "Promote accumulator and loop variables to int64_t and compile -std=c++20", "build_refactor"),
        ("replace deprecated endpoint key across nested YAML configs", "Recursively rewrite YAML key/value across config directory", "build_refactor"),
        ("rename function old_hash to secure_hash across three Python files", "Update definition, imports, call sites, and unit tests consistently", "build_refactor"),
        ("fix 32-bit int overflow in mul_mod C++ helper", "Use int64_t operands and return type to avoid intermediate overflow", "build_refactor"),
        ("migrate OLD_CACHE_HOST across dev and prod env files", "Apply targeted key migration across environment manifests", "build_refactor"),
        ("rename LegacyClient class across package modules and tests", "Update class symbol across implementation and test suite", "build_refactor"),
        ("upgrade C++ build target to C++20 and eliminate signed overflow", "Use cstdint fixed-width 64-bit types and verify -O3 compilation", "build_refactor"),
        ("refactor deprecated config keys in nested directories", "Traverse config tree and apply consistent key replacement", "build_refactor"),
        # game_theory
        ("Alice and Bob remove stones from piles with Nim XOR rules", "Sprague-Grundy XOR sum P-position invariant", "game_theory"),
        ("Subtraction game with moves 1, 2, or K stones", "Modulo k+1 periodic Grundy cycle", "game_theory"),
        ("Deleting proper divisors game on integer N", "Odd/even and power-of-two exponent parity invariant", "game_theory"),
        ("Multi-pile Nim game determining first or second player win", "Compute bitwise XOR across all pile sizes", "game_theory"),
        # dynamic_programming
        ("Maximize points deleting adjacent values a_k - 1 and a_k + 1", "1D DP over frequency array dp[i]=max(dp[i-1], dp[i-2]+i*cnt[i])", "dynamic_programming"),
        ("Count ways to climb stairs or partition subsequence", "Optimal substructure DP transition over prefix states", "dynamic_programming"),
        ("Longest increasing subsequence maximum weight", "DP state transition tracking optimal prefix score", "dynamic_programming"),
        ("Minimum cost path in grid via dynamic programming", "Tabulate minimal cumulative cost over row/col states", "dynamic_programming"),
        # shortest_path
        ("Weighted directed graph shortest path from source 1 to N", "Dijkstra priority queue expanding minimum tentative distance", "shortest_path"),
        ("Minimum latency routing across weighted network edges", "Relax edges with min-heap respecting triangle inequality", "shortest_path"),
        ("Shortest weighted path with non-negative road costs", "Priority queue shortest-path invariant", "shortest_path"),
        ("Find shortest distance in weighted graph using Dijkstra", "Greedy min-distance extraction from heap", "shortest_path"),
        # math_number_theory
        ("Check if integers are T-primes with exactly 3 divisors", "Sieve primes up to sqrt(max) and check square of prime", "math_number_theory"),
        ("Compute modular inverse and GCD of large integers", "Euclidean GCD and Fermat little theorem modulo prime", "math_number_theory"),
        ("Count prime divisors under modulo constraint", "Prime sieve factorization up to sqrt(N)", "math_number_theory"),
        ("Check divisor parity and prime powers modulo M", "Prime sieve and modular arithmetic invariant", "math_number_theory"),
        # greedy
        ("Schedule TV shows on at most two TVs without overlap", "Sort intervals by start time and greedily assign earliest free slot", "greedy"),
        ("Select maximum non-overlapping intervals", "Sort by end time and greedily pick earliest finishing interval", "greedy"),
        ("Find minimum coins or second largest element greedily", "Sort values or scan linearly keeping optimal running state", "greedy"),
        ("Binary search affordable shops for budget queries", "Sort shop prices and answer queries with bisect_right", "greedy"),
    ]
    return [
        {"input_text": inp, "target_invariant": tgt, "paradigm": par}
        for inp, tgt, par in rows
    ]


def main() -> None:
    sft_rows = build_sft_examples()
    inv_rows = build_invariant_examples()

    out_dir = Path("data/curated")
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_path = out_dir / "swebench_terminalbench_sft.jsonl"
    with open(sft_path, "w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row) + "\n")

    inv_path = out_dir / "swebench_terminalbench_invariants.jsonl"
    with open(inv_path, "w", encoding="utf-8") as f:
        for row in inv_rows:
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {len(sft_rows)} SFT pairs -> {sft_path}")
    print(f"Wrote {len(inv_rows)} invariant rows -> {inv_path}")


if __name__ == "__main__":
    main()
