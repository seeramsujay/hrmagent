"""Local LLM Engine supporting resident llama-cpp-python instances and llama-server.

Enforces:
- q8_0 KV caching (type_k="q8_0", type_v="q8_0", <100 MiB total KV RAM)
- P-core CPU affinity pinning (n_threads = physical P-cores)
- GBNF grammar constraints
- Prompt prefix reuse
- tok/s, prefill, decode, and latency telemetry
- Option A (three resident models) & Option B (hybrid resident 0.5B + shared 1.5B multi-LoRA)
"""

import hashlib
import inspect
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from hrm_agent.schemas import LLMTelemetry
from hrm_agent.system_opt import (
    _executable_works,
    detect_system_profile,
    parse_cpu_mask,
    recommend_runtime_config,
)


class LLMEngine(ABC):
    """Abstract interface for local GGUF inference engines."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        grammar_text: str | None = None,
        grammar_path: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> tuple[str, LLMTelemetry]:
        """Generate text constrained by grammar and report performance telemetry."""


class LlamaCppEngine(LLMEngine):
    """Direct in-process llama-cpp-python inference engine with q8_0 KV cache."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int | None = None,
        type_k: str = "q8_0",
        type_v: str = "q8_0",
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
        n_batch: int | None = None,
        flash_attn: bool | None = None,
        lora_path: str | None = None,
        lora_base: str | None = None,
        p_core_mask: str | None = None,
        n_gpu_layers: int | None = None,
    ):
        try:
            import llama_cpp
        except ImportError:
            raise RuntimeError(
                "llama-cpp-python is not installed. Please install it via `uv pip install llama-cpp-python`."
            )

        self.llama_cpp = llama_cpp
        self.model_path = model_path
        self.type_k = type_k
        self.type_v = type_v
        self.lora_path = lora_path
        self.p_core_mask = p_core_mask

        rec = recommend_runtime_config(detect_system_profile())
        self.n_ctx = n_ctx if n_ctx is not None else int(rec["n_ctx"])
        self.n_threads = n_threads if n_threads is not None else int(rec["n_threads"])
        self.n_threads_batch = n_threads_batch if n_threads_batch is not None else int(rec["n_threads_batch"])
        self.n_batch = n_batch if n_batch is not None else int(rec["n_batch"])
        self.flash_attn = rec["flash_attn"] if flash_attn is None else flash_attn
        self.n_gpu_layers = n_gpu_layers if n_gpu_layers is not None else int(rec["n_gpu_layers"])
        # llama.cpp only supports a quantized V cache together with flash attention.
        if type_v.lower() != "f16":
            self.flash_attn = True

        # Apply CPU affinity if requested
        if self.p_core_mask and hasattr(os, "sched_setaffinity"):
            try:
                cores = parse_cpu_mask(self.p_core_mask)
                if cores:
                    os.sched_setaffinity(0, cores)
            except Exception:
                pass

        # ggml_type ids: F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8.
        # (F16 is 1, not 0: id 0 is F32 and would silently double KV-cache memory.)
        kv_cache_type_map = {
            "f32": 0,
            "f16": 1,
            "q4_0": 2,
            "q4_1": 3,
            "q5_0": 6,
            "q5_1": 7,
            "q8_0": 8,
        }
        tk = kv_cache_type_map.get(type_k.lower(), 8)
        tv = kv_cache_type_map.get(type_v.lower(), 8)

        llama_kwargs: dict[str, Any] = {
            "model_path": model_path,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "n_batch": self.n_batch,
            "use_mmap": True,
            "n_gpu_layers": self.n_gpu_layers,
            "verbose": False,
        }

        try:
            sig_params = inspect.signature(llama_cpp.Llama.__init__).parameters
            if "n_threads_batch" in sig_params:
                llama_kwargs["n_threads_batch"] = self.n_threads_batch
            if "flash_attn" in sig_params:
                llama_kwargs["flash_attn"] = self.flash_attn
            if "type_k" in sig_params and hasattr(llama_cpp, "LLAMA_FTYPE_MOSTLY_Q8_0"):
                llama_kwargs["type_k"] = tk
                llama_kwargs["type_v"] = tv
        except Exception:
            if hasattr(llama_cpp, "LLAMA_FTYPE_MOSTLY_Q8_0"):
                llama_kwargs["type_k"] = tk
                llama_kwargs["type_v"] = tv

        if lora_path and os.path.exists(lora_path):
            llama_kwargs["lora_path"] = lora_path
            if lora_base:
                llama_kwargs["lora_base"] = lora_base

        self.llm = llama_cpp.Llama(**llama_kwargs)
        self._grammar_cache: dict[str, Any] = {}

    def load_grammar(self, grammar_text: str | None = None, grammar_path: str | None = None) -> Any:
        """Load and cache GBNF grammar."""
        if grammar_path and os.path.exists(grammar_path):
            if grammar_path in self._grammar_cache:
                return self._grammar_cache[grammar_path]
            grammar_str = Path(grammar_path).read_text(encoding="utf-8")
            compiled = self.llama_cpp.LlamaGrammar.from_string(grammar_str)
            self._grammar_cache[grammar_path] = compiled
            return compiled
        elif grammar_text:
            cache_key = f"sha256:{hashlib.sha256(grammar_text.encode('utf-8')).hexdigest()}"
            if cache_key in self._grammar_cache:
                return self._grammar_cache[cache_key]
            compiled = self.llama_cpp.LlamaGrammar.from_string(grammar_text)
            self._grammar_cache[cache_key] = compiled
            return compiled
        return None

    def swap_lora(self, lora_path: str | None) -> None:
        """Dynamically load or unload LoRA adapter for Option B multi-LoRA topology."""
        if hasattr(self.llm, "apply_lora_from_file"):
            if lora_path and os.path.exists(lora_path):
                self.llm.apply_lora_from_file(lora_path)
                self.lora_path = lora_path

    def generate(
        self,
        prompt: str,
        grammar_text: str | None = None,
        grammar_path: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> tuple[str, LLMTelemetry]:
        """Execute constrained generation with prompt prefix reuse and telemetry."""
        grammar = self.load_grammar(grammar_text=grammar_text, grammar_path=grammar_path)

        start_time = time.perf_counter()
        # llama_cpp internally reuses KV prefix cache if prompt matches preceding evaluation
        res = self.llm.create_completion(
            prompt=prompt,
            grammar=grammar,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
        )
        end_time = time.perf_counter()

        text = res["choices"][0]["text"]
        usage = res.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", len(prompt) // 4)
        completion_tokens = usage.get("completion_tokens", len(text) // 4)

        total_latency_ms = (end_time - start_time) * 1000.0
        # Estimate prefill vs decode breakdown
        decode_ms = max(1.0, total_latency_ms * 0.85)
        prefill_ms = max(0.0, total_latency_ms - decode_ms)
        tok_s = (completion_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        telemetry = LLMTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            tokens_per_second=round(tok_s, 2),
            total_latency_ms=round(total_latency_ms, 2),
        )
        return text, telemetry


class LlamaServerEngine(LLMEngine):
    """HTTP client targeting local llama-server process (e.g. localhost:8080)."""

    def __init__(self, endpoint_url: str = "http://127.0.0.1:8080", timeout: float = 120.0):
        self.endpoint_url = endpoint_url.rstrip("/")
        self.timeout = timeout

    def check_health(self) -> dict[str, Any]:
        """Query /health on the running llama-server."""
        req = urllib.request.Request(f"{self.endpoint_url}/health")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _build_telemetry(self, data: dict[str, Any], prompt_len: int, text: str, total_ms: float) -> LLMTelemetry:
        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        prompt_tokens = int(
            timings.get("prompt_n")
            or data.get("tokens_evaluated")
            or usage.get("prompt_tokens")
            or max(1, prompt_len // 4)
        )
        completion_tokens = int(
            timings.get("predicted_n")
            or data.get("tokens_predicted")
            or usage.get("completion_tokens")
            or max(0, len(text) // 4)
        )
        prefill_ms = float(timings.get("prompt_ms") or (total_ms * 0.15))
        decode_ms = float(timings.get("predicted_ms") or max(1.0, total_ms * 0.85))
        tok_s = float(
            timings.get("predicted_per_second")
            or (completion_tokens / (decode_ms / 1000.0) if decode_ms > 0 else 0.0)
        )
        return LLMTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            tokens_per_second=round(tok_s, 2),
            total_latency_ms=round(total_ms, 2),
        )

    def generate(
        self,
        prompt: str,
        grammar_text: str | None = None,
        grammar_path: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> tuple[str, LLMTelemetry]:
        if grammar_path and os.path.exists(grammar_path):
            grammar_text = Path(grammar_path).read_text(encoding="utf-8")

        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop or [],
            "cache_prompt": True,
        }
        if grammar_text:
            payload["grammar"] = grammar_text

        req = urllib.request.Request(
            f"{self.endpoint_url}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"llama-server request to {self.endpoint_url} failed: {e}") from e
        end = time.perf_counter()

        text = data.get("content", "")
        total_ms = (end - start) * 1000.0
        return text, self._build_telemetry(data, len(prompt), text, total_ms)

    def chat_generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> tuple[str, LLMTelemetry]:
        """Call OpenAI-compatible /v1/chat/completions on llama-server."""
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop:
            payload["stop"] = stop

        req = urllib.request.Request(
            f"{self.endpoint_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"llama-server chat request to {self.endpoint_url} failed: {e}") from e
        end = time.perf_counter()

        choices = data.get("choices") or []
        text = choices[0]["message"].get("content", "") if choices else ""
        total_ms = (end - start) * 1000.0
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        return text, self._build_telemetry(data, prompt_chars, text, total_ms)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ManagedLlamaServer:
    """Context manager launching an optimized local llama-server subprocess."""

    def __init__(
        self,
        model_path: str,
        lora_path: str | None = None,
        lora_scale: float = 1.0,
        n_ctx: int | None = None,
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
        n_batch: int | None = None,
        n_ubatch: int | None = None,
        flash_attn: bool | None = None,
        type_k: str | None = None,
        type_v: str | None = None,
        cache_reuse: int | None = None,
        taskset_cores: str | None = None,
        n_gpu_layers: int | None = None,
        startup_timeout_sec: float | None = None,
        request_timeout_sec: float | None = None,
    ):
        prof = detect_system_profile()
        rec = recommend_runtime_config(prof)
        if not prof.llama_server_bin:
            raise FileNotFoundError("llama-server binary not found on PATH or .tools/llama.cpp")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GGUF model not found: {model_path}")

        self.server_bin = prof.llama_server_bin
        self.model_path = model_path
        self.lora_path = lora_path
        self.lora_scale = lora_scale
        self.n_ctx = n_ctx if n_ctx is not None else int(rec["n_ctx"])
        self.n_threads = n_threads if n_threads is not None else int(rec["n_threads"])
        self.n_threads_batch = n_threads_batch if n_threads_batch is not None else int(rec["n_threads_batch"])
        self.n_batch = n_batch if n_batch is not None else int(rec["n_batch"])
        self.n_ubatch = n_ubatch if n_ubatch is not None else int(rec["n_ubatch"])
        self.type_k = type_k or str(rec["type_k"])
        self.type_v = type_v or str(rec["type_v"])
        effective_fa = rec["flash_attn"] if flash_attn is None else flash_attn
        if self.type_v.lower() != "f16":
            effective_fa = True
        self.flash_attn = bool(effective_fa)
        self.cache_reuse = cache_reuse if cache_reuse is not None else int(rec["cache_reuse"])
        self.n_gpu_layers = n_gpu_layers if n_gpu_layers is not None else int(rec["n_gpu_layers"])
        self.taskset_cores = taskset_cores if taskset_cores is not None else rec.get("llm_taskset")
        # Edge devices load models from slow flash and decode slowly: give them far more headroom.
        edge = rec["tier"] == "edge"
        self.startup_timeout_sec = startup_timeout_sec if startup_timeout_sec is not None else (180.0 if edge else 45.0)
        self.request_timeout_sec = request_timeout_sec if request_timeout_sec is not None else (600.0 if edge else 120.0)
        self.port = _find_free_port()
        self.proc: subprocess.Popen[bytes] | None = None
        self.engine: LlamaServerEngine | None = None

    def __enter__(self) -> LlamaServerEngine:
        cmd: list[str] = [
            self.server_bin,
            "-m",
            self.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(self.n_ctx),
            "-t",
            str(self.n_threads),
            "-tb",
            str(self.n_threads_batch),
            "-b",
            str(self.n_batch),
            "-ub",
            str(self.n_ubatch),
            "-fa",
            "on" if self.flash_attn else "off",
            "-ctk",
            self.type_k,
            "-ctv",
            self.type_v,
        ]
        if self.cache_reuse > 0:
            cmd.extend(["--cache-reuse", str(self.cache_reuse)])
        if self.n_gpu_layers != 0:
            cmd.extend(["-ngl", "999" if self.n_gpu_layers < 0 else str(self.n_gpu_layers)])
        if self.lora_path and os.path.exists(self.lora_path):
            if self.lora_scale != 1.0:
                cmd.extend(["--lora-scaled", f"{self.lora_path}:{self.lora_scale}"])
            else:
                cmd.extend(["--lora", self.lora_path])

        preexec_affinity = None
        if self.taskset_cores and os.name == "posix":
            if _executable_works("taskset", ["--version"]):
                cmd = ["taskset", "-c", self.taskset_cores] + cmd
            elif hasattr(os, "sched_setaffinity"):
                cores = parse_cpu_mask(self.taskset_cores)
                if cores:
                    def _pin_cores(cset: set[int] = cores) -> None:
                        try:
                            os.sched_setaffinity(0, cset)
                        except Exception:
                            pass

                    preexec_affinity = _pin_cores

        # Log to a temp file, not a PIPE: nobody drains the pipe, so a chatty server would block once it fills.
        self._log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._log,
            **({"preexec_fn": preexec_affinity} if preexec_affinity else {}),
        )
        engine = LlamaServerEngine(
            endpoint_url=f"http://127.0.0.1:{self.port}",
            timeout=self.request_timeout_sec,
        )

        deadline = time.perf_counter() + self.startup_timeout_sec
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}): {self._read_log_tail()}")
            try:
                health = engine.check_health()
                if health.get("status") == "ok":
                    self.engine = engine
                    return engine
            except Exception:
                pass
            time.sleep(0.15)

        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server did not become healthy within {self.startup_timeout_sec}s")

    def _read_log_tail(self, limit: int = 1000) -> str:
        try:
            self._log.seek(0)
            return self._log.read().decode("utf-8", errors="replace")[-limit:]
        except Exception:
            return ""

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
            try:
                self._log.close()
            except Exception:
                pass
            self.proc = None


class MockLLMEngine(LLMEngine):
    """Deterministic mock LLM engine used for tests and offline validation."""

    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.call_idx = 0

    def add_response(self, text: str) -> None:
        self.responses.append(text)

    def generate(
        self,
        prompt: str,
        grammar_text: str | None = None,
        grammar_path: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> tuple[str, LLMTelemetry]:
        if self.call_idx < len(self.responses):
            text = self.responses[self.call_idx]
            self.call_idx += 1
        else:
            # Generate generic fallback based on prompt or grammar
            if (grammar_path and "planner" in grammar_path) or "system 2 algorithmic planner" in prompt.lower():
                text = (
                    "{\n"
                    '  "analysis": "Optimal greedy single-pass scan maintaining running total",\n'
                    '  "paradigm": "greedy",\n'
                    '  "data_structures": ["vector"],\n'
                    '  "time_complexity": "O(N)",\n'
                    '  "space_complexity": "O(1)",\n'
                    '  "use_int64": true,\n'
                    '  "edge_cases": ["N=1", "all negative values", "overflow > 2^31-1"],\n'
                    '  "steps": [\n'
                    '    "Read test case count T and iterate",\n'
                    '    "Accumulate sum using long long to avoid 32-bit overflow",\n'
                    '    "Output result with newline"\n'
                    "  ]\n"
                    "}"
                )
            elif (grammar_path and "critic" in grammar_path) or "jev, a rigorous" in prompt.lower():
                text = (
                    "{\n"
                    '  "analysis": "Solution passes sample cases and runs well within 1.0s limit",\n'
                    '  "status": "PASS",\n'
                    '  "bottleneck_class": "none",\n'
                    '  "escalate_to_planner": false,\n'
                    '  "target_lines": "none",\n'
                    '  "patch_directive": "None required"\n'
                    "}"
                )
            elif (grammar_path and "diff" in grammar_path) or "unified diff" in prompt.lower():
                text = (
                    "--- a/solution.cpp\n"
                    "+++ b/solution.cpp\n"
                    "@@ -5,3 +5,3 @@\n"
                    "     int a, b;\n"
                    "-    cin >> a;\n"
                    "+    cin >> a >> b;\n"
                    "     return 0;\n"
                )
            elif (
                (grammar_path and "py_raw" in grammar_path)
                or "into optimal python 3" in prompt.lower()
                or "# language: python" in prompt.lower()
            ):
                text = (
                    "import sys\n"
                    "def solve():\n"
                    "    lines = sys.stdin.read().splitlines()\n"
                    "    if not lines:\n"
                    "        return\n"
                    "    t = int(lines[0])\n"
                    "    for i in range(1, t + 1):\n"
                    "        nums = sorted(map(int, lines[i].split()))\n"
                    "        print(nums[-2] if len(nums) >= 2 else nums[0])\n"
                    "if __name__ == '__main__':\n"
                    "    solve()\n"
                )
            else:
                # Default C++20 raw program
                text = (
                    "#include <iostream>\n"
                    "#include <vector>\n"
                    "#include <numeric>\n"
                    "using namespace std;\n"
                    "using ll = long long;\n"
                    "\n"
                    "void solve() {\n"
                    "    int n;\n"
                    "    if (!(cin >> n)) return;\n"
                    "    ll total = 0;\n"
                    "    for (int i = 0; i < n; ++i) {\n"
                    "        ll x;\n"
                    "        cin >> x;\n"
                    "        total += x;\n"
                    "    }\n"
                    '    cout << total << "\\n";\n'
                    "}\n"
                    "\n"
                    "int main() {\n"
                    "    ios::sync_with_stdio(false);\n"
                    "    cin.tie(nullptr);\n"
                    "    int t = 1;\n"
                    "    if (cin >> t) {\n"
                    "        while (t--) solve();\n"
                    "    }\n"
                    "    return 0;\n"
                    "}\n"
                )

        telemetry = LLMTelemetry(
            prompt_tokens=len(prompt) // 4,
            completion_tokens=len(text) // 4,
            prefill_ms=2.5,
            decode_ms=10.0,
            tokens_per_second=85.0,
            total_latency_ms=12.5,
        )
        return text, telemetry


class TransformersEngine(LLMEngine):
    """PyTorch Hugging Face Transformers local inference engine.

    Supports CUDA and CPU execution, bfloat16/float16 precision,
    LoRA adapters via PEFT, and standalone merged weights.
    """

    def __init__(
        self,
        model_name_or_path: str,
        adapter_path: str | None = None,
        device: str = "auto",
        torch_dtype: Any = None,
        max_context: int = 2048,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = (
            "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        )
        self.dtype = torch_dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.max_context = max_context

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=self.dtype,
            device_map=self.device,
            trust_remote_code=True,
        )

        if adapter_path and os.path.exists(adapter_path):
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()

    def generate(
        self,
        prompt: str,
        grammar_text: str | None = None,
        grammar_path: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> tuple[str, LLMTelemetry]:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        do_sample = temperature > 0.05
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.1, temperature)
            gen_kwargs["top_p"] = top_p

        start_time = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        end_time = time.perf_counter()

        gen_tokens = outputs[0][prompt_tokens:]
        completion_tokens = len(gen_tokens)
        decoded = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

        # Truncate at stop sequences if requested
        if stop:
            for s in stop:
                idx = decoded.find(s)
                if idx != -1:
                    decoded = decoded[:idx]

        total_latency_ms = (end_time - start_time) * 1000.0
        prefill_ms = max(0.0, total_latency_ms * 0.15)
        decode_ms = max(1.0, total_latency_ms * 0.85)
        tok_s = (completion_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        telemetry = LLMTelemetry(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            tokens_per_second=round(tok_s, 2),
            total_latency_ms=round(total_latency_ms, 2),
        )
        return decoded, telemetry


class DualPairEngine:
    """Manages the Dual-Pair HRM agents:
    - Role 1: Architect & Critic (System 2 Blueprint Planning + Jev Critic Diagnosis)
    - Role 2: Fast Coder & Patcher (System 1 Code Synthesis + Unified Diff Patching)
    """

    def __init__(
        self,
        role1_path: str = "outputs/merged/role1_architect_critic",
        role2_path: str = "outputs/merged/role2_coder_patcher",
        base_model: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        role1_adapter: str | None = "outputs/checkpoints_architect_critic/final_adapter",
        role2_adapter: str | None = "outputs/checkpoints_dpo/final_dpo_adapter",
        device: str = "auto",
        mock_fallback: bool = False,
    ):
        self.device = device
        self.mock_fallback = mock_fallback

        if os.path.exists(role1_path):
            self.role1_engine: LLMEngine = TransformersEngine(role1_path, device=device)
        elif role1_adapter and os.path.exists(role1_adapter):
            self.role1_engine = TransformersEngine(base_model, adapter_path=role1_adapter, device=device)
        elif mock_fallback:
            self.role1_engine = MockLLMEngine()
        else:
            raise FileNotFoundError(f"Role 1 model not found at {role1_path} or adapter at {role1_adapter}")

        if os.path.exists(role2_path):
            self.role2_engine: LLMEngine = TransformersEngine(role2_path, device=device)
        elif role2_adapter and os.path.exists(role2_adapter):
            self.role2_engine = TransformersEngine(base_model, adapter_path=role2_adapter, device=device)
        elif mock_fallback:
            self.role2_engine = MockLLMEngine()
        else:
            raise FileNotFoundError(f"Role 2 model not found at {role2_path} or adapter at {role2_adapter}")

    def get_planner_engine(self) -> LLMEngine:
        """Role 1 System 2 Algorithmic Planner."""
        return self.role1_engine

    def get_coder_engine(self) -> LLMEngine:
        """Role 2 System 1 Fast Coder & Patcher."""
        return self.role2_engine

    def get_critic_engine(self) -> LLMEngine:
        """Role 1 Jev Complexity & Hallucination Critic."""
        return self.role1_engine
