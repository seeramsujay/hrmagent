"""Hardware detection and system-specific runtime optimization for HRM Agent.

Detects CPU topology (x86 AVX-512 / AVX2 / VNNI / BF16 and ARM NEON / dotprod / i8mm),
container (cgroup) CPU & memory limits, CUDA / Metal availability, C++ compilers, and
prebuilt llama.cpp binaries. Hosts are classified into three tiers so one codebase serves
both resource-constrained edge devices (Raspberry Pi, Jetson, small VMs, phones-class SoCs)
and main devices (laptops, workstations, GPU servers):

- ``edge``        <8 GB usable RAM or <=4 usable cores: one shared tiny model, small context,
                  no core pinning, no parallel sandboxes.
- ``standard``    mid-range laptops / desktops: resident 1.5B models, moderate context.
- ``performance`` >=16 GB and >=8 cores, or a capable GPU: full-size context and batches,
                  P-core / sandbox core partitioning.
"""

from __future__ import annotations

import importlib.util
import math
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def parse_cpu_mask(mask: str | None) -> set[int]:
    """Parse a Linux CPU list/mask such as '0-11' or '0-3,8-11' into core IDs."""
    if not mask:
        return set()
    cores: set[int] = set()
    for token in mask.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if len(bounds) == 2 and bounds[0].strip().isdigit() and bounds[1].strip().isdigit():
                start, end = int(bounds[0].strip()), int(bounds[1].strip())
                if start <= end:
                    cores.update(range(start, end + 1))
        elif part.isdigit():
            cores.add(int(part))
    return cores


def _executable_works(binary: str, probe_args: list[str] | None = None) -> str | None:
    """Return path to binary only if it exists AND is permitted to execute."""
    path = shutil.which(binary)
    if not path:
        return None
    try:
        subprocess.run([path, *(probe_args or ["--version"])], capture_output=True, timeout=2.0)
        return path
    except (OSError, subprocess.SubprocessError):
        return None


def _find_tool_binary(name: str) -> str | None:
    """Locate a binary on PATH or inside workspace/parent .tools directories."""
    on_path = shutil.which(name)
    if on_path:
        return on_path

    here = Path(__file__).resolve()
    candidate_roots = [
        here.parents[2] / ".tools",
        here.parents[3] / ".tools",
        Path.cwd() / ".tools",
    ]
    for root in candidate_roots:
        if not root.exists():
            continue
        for hit in root.rglob(name):
            if hit.is_file() and os.access(hit, os.X_OK):
                return str(hit)
    return None


def detect_cpp_compiler() -> list[str] | None:
    """Detect an available C++20 compiler command prefix.

    Preference order: g++ -> clang++ -> zig c++ -> `python -m ziglang c++`.
    """
    import sys

    for binary in ("g++", "clang++"):
        path = shutil.which(binary)
        if path:
            try:
                res = subprocess.run([path, "--version"], capture_output=True, timeout=2.0)
                if res.returncode == 0:
                    return [path]
            except Exception:
                pass

    zig = shutil.which("zig")
    if zig:
        try:
            res = subprocess.run([zig, "version"], capture_output=True, timeout=2.0)
            if res.returncode == 0:
                return [zig, "c++"]
        except Exception:
            pass

    if importlib.util.find_spec("ziglang") is not None:
        return [sys.executable, "-m", "ziglang", "c++"]

    return None


TIER_EDGE = "edge"
TIER_STANDARD = "standard"
TIER_PERFORMANCE = "performance"
VALID_TIERS = (TIER_EDGE, TIER_STANDARD, TIER_PERFORMANCE)

_EDGE_DEVICE_HINTS = ("raspberry", "jetson", "orange pi", "rock pi", "odroid", "beaglebone", "banana pi", "tegra")


def format_cpu_mask(cores: list[int] | set[int]) -> str:
    """Format core IDs as a compact Linux CPU list, e.g. [0,1,2,3,8] -> '0-3,8'."""
    ordered = sorted(set(cores))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for c in ordered[1:]:
        if c == prev + 1:
            prev = c
            continue
        ranges.append(f"{start}-{prev}" if prev > start else str(start))
        start = prev = c
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _sysctl(key: str) -> str | None:
    """Read a macOS sysctl value (None elsewhere or on failure)."""
    exe = shutil.which("sysctl")
    if not exe:
        return None
    try:
        res = subprocess.run([exe, "-n", key], capture_output=True, text=True, timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def _cgroup_cpu_limit() -> float | None:
    """CPU quota (in cores) imposed by a container cgroup, or None if unlimited."""
    v2 = _read_text("/sys/fs/cgroup/cpu.max")
    if v2:
        parts = v2.split()
        if len(parts) == 2 and parts[0] != "max" and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            return int(parts[0]) / int(parts[1])
        return None
    quota = _read_text("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period = _read_text("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    try:
        if quota and period and int(quota) > 0 and int(period) > 0:
            return int(quota) / int(period)
    except ValueError:
        pass
    return None


def _cgroup_mem_limit_gb() -> float | None:
    """Memory limit (GB) imposed by a container cgroup, or None if unlimited."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        raw = _read_text(path)
        if raw and raw.isdigit():
            gb = int(raw) / (1024**3)
            if gb < 1024 * 1024:  # v1 reports a ~2^63 sentinel when unlimited
                return round(gb, 2)
    return None


def _windows_memory_gb() -> tuple[float, float] | None:
    if os.name != "nt":
        return None
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
        return round(st.ullTotalPhys / 1024**3, 2), round(st.ullAvailPhys / 1024**3, 2)
    except Exception:
        return None


@dataclass
class SystemProfile:
    """Snapshot of host hardware and toolchain capabilities."""

    cpu_model: str = "unknown"
    physical_cores: int = 4
    logical_threads: int = 4
    isa_flags: list[str] = field(default_factory=list)
    has_avx2: bool = False
    has_avx512f: bool = False
    has_avx512_vnni: bool = False
    has_avx512_bf16: bool = False
    total_ram_gb: float = 8.0
    available_ram_gb: float = 4.0
    cuda_available: bool = False
    gpu_name: str | None = None
    cpp_compiler: list[str] | None = None
    llama_server_bin: str | None = None
    llama_bench_bin: str | None = None
    llama_quantize_bin: str | None = None
    convert_lora_script: str | None = None
    # Edge / cross-platform awareness
    arch: str = "x86_64"
    os_name: str = "linux"
    device_model: str | None = None
    is_arm: bool = False
    has_arm_dotprod: bool = False
    has_arm_i8mm: bool = False
    metal_available: bool = False
    vram_gb: float | None = None
    usable_cpus: list[int] = field(default_factory=list)
    cpu_quota: float | None = None
    mem_limit_gb: float | None = None

    @property
    def effective_cores(self) -> int:
        """Physical cores this process may really use (affinity & cgroup aware)."""
        cores = max(1, self.physical_cores)
        if self.usable_cpus:
            cores = min(cores, len(self.usable_cpus))
        if self.cpu_quota is not None:
            cores = min(cores, max(1, math.floor(self.cpu_quota)))
        return cores

    @property
    def effective_ram_gb(self) -> float:
        """RAM budget honouring container limits and what is actually free."""
        total = self.total_ram_gb
        if self.mem_limit_gb is not None:
            total = min(total, self.mem_limit_gb)
        # Budget against currently-free memory too so a loaded host is not over-committed.
        return max(0.25, min(total, max(self.available_ram_gb, total * 0.5)))

    @property
    def has_gpu(self) -> bool:
        return self.cuda_available or self.metal_available

    @property
    def tier(self) -> str:
        return classify_tier(self)


def classify_tier(prof: SystemProfile) -> str:
    """Classify a host into edge / standard / performance."""
    ram = prof.effective_ram_gb
    cores = prof.effective_cores
    name = f"{prof.device_model or ''} {prof.cpu_model}".lower()
    strong_gpu = prof.has_gpu and (prof.vram_gb is None or prof.vram_gb >= 6.0) and ram >= 8.0
    if not strong_gpu and (ram < 8.0 or cores <= 4 or any(h in name for h in _EDGE_DEVICE_HINTS)):
        return TIER_EDGE
    if strong_gpu or (ram >= 16.0 and cores >= 8):
        return TIER_PERFORMANCE
    return TIER_STANDARD


def _parse_cpuinfo(text: str) -> dict[str, Any]:
    info: dict[str, Any] = {"model": None, "hardware": None, "flags": set(), "pairs": set(), "cpu_cores": 0, "procs": 0}
    cur_phys, cur_core = "0", None
    for line in text.splitlines():
        if ":" not in line:
            if cur_core is not None:
                info["pairs"].add((cur_phys, cur_core))
                cur_core = None
            continue
        k, v = (p.strip() for p in line.split(":", 1))
        if k == "processor":
            info["procs"] += 1
        elif k == "model name" and not info["model"]:
            info["model"] = v
        elif k in ("Model", "Hardware") and not info["hardware"]:
            info["hardware"] = v
        elif k == "physical id":
            cur_phys = v
        elif k == "core id":
            cur_core = v
        elif k == "cpu cores" and not info["cpu_cores"] and v.isdigit():
            info["cpu_cores"] = int(v)
        elif k in ("flags", "Features") and not info["flags"]:
            info["flags"].update(v.split())
    if cur_core is not None:
        info["pairs"].add((cur_phys, cur_core))
    return info


def detect_system_profile() -> SystemProfile:
    """Inspect the host (Linux /proc, macOS sysctl, Windows kernel32), cgroups, GPU and toolchains."""
    os_name = platform.system().lower() or "linux"
    machine = platform.machine().lower()
    is_arm = machine.startswith(("arm", "aarch64"))
    logical_threads = os.cpu_count() or 4
    cpu_model = platform.processor() or "unknown"
    physical_cores = 0
    flags_set: set[str] = set()
    device_model: str | None = None

    try:
        usable = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        usable = list(range(logical_threads))

    text = _read_text("/proc/cpuinfo")
    if text:
        info = _parse_cpuinfo(text)
        cpu_model = info["model"] or info["hardware"] or cpu_model
        flags_set = info["flags"]
        if info["procs"]:
            logical_threads = max(logical_threads, info["procs"]) if not usable else logical_threads
        if info["pairs"]:
            physical_cores = len(info["pairs"])
        elif is_arm:
            physical_cores = logical_threads  # ARM SoCs here are not SMT; do not halve.
        device_model = (_read_text("/proc/device-tree/model") or info["hardware"] or "").replace("\x00", "") or None
    if os_name == "darwin":
        cpu_model = _sysctl("machdep.cpu.brand_string") or cpu_model
        phys = _sysctl("hw.physicalcpu")
        if phys and phys.isdigit():
            physical_cores = int(phys)
        if is_arm:
            feats = _sysctl("hw.optional.arm.FEAT_DotProd")
            if feats == "1":
                flags_set.add("asimddp")
            if _sysctl("hw.optional.arm.FEAT_I8MM") == "1":
                flags_set.add("i8mm")
    if _read_text("/etc/nv_tegra_release") is not None:
        device_model = device_model or "NVIDIA Jetson"

    if physical_cores <= 0:
        physical_cores = logical_threads if is_arm else max(1, logical_threads // 2)
    physical_cores = min(physical_cores, logical_threads)

    interesting_flags = sorted(f for f in flags_set if re.match(r"^(avx2|avx512.*|fma|f16c|asimd.*|sve.*|i8mm|bf16|neon)$", f))

    total_ram_gb, available_ram_gb = 8.0, 4.0
    mem_text = _read_text("/proc/meminfo")
    win_mem = _windows_memory_gb()
    if mem_text:
        m_tot = re.search(r"MemTotal:\s+(\d+)\s+kB", mem_text)
        m_avail = re.search(r"MemAvailable:\s+(\d+)\s+kB", mem_text)
        if m_tot:
            total_ram_gb = round(int(m_tot.group(1)) / (1024 * 1024), 2)
            available_ram_gb = total_ram_gb / 2
        if m_avail:
            available_ram_gb = round(int(m_avail.group(1)) / (1024 * 1024), 2)
    elif win_mem:
        total_ram_gb, available_ram_gb = win_mem
    elif os_name == "darwin":
        mem = _sysctl("hw.memsize")
        if mem and mem.isdigit():
            total_ram_gb = round(int(mem) / 1024**3, 2)
            available_ram_gb = round(total_ram_gb * 0.6, 2)  # unified memory; no cheap free-RAM probe

    cuda_avail = False
    gpu_name: str | None = None
    vram_gb: float | None = None
    try:
        import torch

        cuda_avail = bool(torch.cuda.is_available())
        if cuda_avail:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    except Exception:
        pass
    if not cuda_avail and _read_text("/etc/nv_tegra_release") is not None:
        # Jetson: CUDA-enabled llama.cpp works with unified memory even when torch is a CPU-only wheel.
        cuda_avail = True
        vram_gb = round(total_ram_gb, 2)
    metal = os_name == "darwin" and is_arm

    convert_lora = None
    here = Path(__file__).resolve()
    for base in (here.parents[2] / ".tools", here.parents[3] / ".tools", Path.cwd() / ".tools"):
        cand = base / "llama.cpp" / "convert_lora_to_gguf.py"
        if cand.exists():
            convert_lora = str(cand)
            break

    return SystemProfile(
        cpu_model=cpu_model,
        physical_cores=physical_cores,
        logical_threads=logical_threads,
        isa_flags=interesting_flags,
        has_avx2="avx2" in flags_set,
        has_avx512f="avx512f" in flags_set,
        has_avx512_vnni="avx512_vnni" in flags_set,
        has_avx512_bf16="avx512_bf16" in flags_set,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        cuda_available=cuda_avail,
        gpu_name=gpu_name,
        cpp_compiler=detect_cpp_compiler(),
        llama_server_bin=_find_tool_binary("llama-server"),
        llama_bench_bin=_find_tool_binary("llama-bench"),
        llama_quantize_bin=_find_tool_binary("llama-quantize"),
        convert_lora_script=convert_lora,
        arch=machine or "unknown",
        os_name=os_name,
        device_model=device_model,
        is_arm=is_arm,
        has_arm_dotprod=bool({"asimddp", "dotprod"} & flags_set),
        has_arm_i8mm="i8mm" in flags_set,
        metal_available=metal,
        vram_gb=vram_gb if vram_gb is not None else (round(total_ram_gb, 2) if metal else None),
        usable_cpus=usable,
        cpu_quota=_cgroup_cpu_limit(),
        mem_limit_gb=_cgroup_mem_limit_gb(),
    )


def _partition_cores(prof: SystemProfile, phys: int) -> tuple[str | None, str | None]:
    """Split usable cores into (llm_mask, sandbox_mask); (None, None) when pinning would hurt."""
    cores = list(prof.usable_cpus) or list(range(max(prof.logical_threads, phys)))
    n = len(cores)
    if n < 8:
        return None, None  # too few cores: sharing beats starving either side
    if n > phys:  # SMT: LLM gets one thread per physical core, sandboxes get the siblings
        llm, sandbox = cores[:phys], cores[phys:]
    else:  # no SMT: give LLM ~3/4, sandbox the rest
        split = max(1, math.ceil(n * 0.75))
        llm, sandbox = cores[:split], cores[split:]
    return format_cpu_mask(llm), (format_cpu_mask(sandbox) or None)


def recommend_runtime_config(profile: SystemProfile | None = None, tier: str | None = None) -> dict[str, Any]:
    """Compute tuned runtime parameters for local GGUF & PyTorch execution.

    ``tier`` forces a device tier (``edge`` / ``standard`` / ``performance``); by default it is auto-detected.
    """
    prof = profile or detect_system_profile()
    if tier is not None and tier not in VALID_TIERS:
        raise ValueError(f"unknown device tier {tier!r}; expected one of {VALID_TIERS}")
    tier = tier or prof.tier
    phys = prof.effective_cores
    ram = prof.effective_ram_gb

    # Threads. Decode is memory-bandwidth bound, prefill is compute bound.
    if prof.has_gpu:
        n_threads = max(1, min(8, phys))
        n_threads_batch = n_threads
    elif prof.has_avx512f and phys >= 8:
        # Zen 4: decode peaks at 4..6 threads, prefill scales to all physical cores.
        n_threads, n_threads_batch = 4, phys
    else:
        n_threads = max(1, min(8, phys))
        n_threads_batch = phys

    if tier == TIER_EDGE:
        n_ctx = 2048 if ram >= 3.0 else 1024
        n_batch, n_ubatch = 256, 128
        kv_type = "q8_0"
        model_profile = "edge"
    elif tier == TIER_STANDARD:
        n_ctx = 4096 if ram >= 12.0 else 2048
        n_batch = 512
        n_ubatch = 256
        kv_type = "f16" if ram >= 12.0 else "q8_0"
        model_profile = "main"
    else:
        n_ctx = 4096
        n_batch = 1024 if prof.has_avx512f or prof.has_gpu else 512
        n_ubatch = 512 if prof.has_avx512f or prof.has_gpu else 256
        kv_type = "f16" if ram >= 16.0 else "q8_0"
        model_profile = "main"

    # GPU offload (CUDA / Metal / Jetson unified memory).
    n_gpu_layers = 0
    if prof.has_gpu:
        vram = prof.vram_gb
        n_gpu_layers = -1 if vram is None or vram >= 4.0 else (20 if vram >= 2.0 else 0)

    llm_mask, sandbox_mask = (None, None) if tier == TIER_EDGE else _partition_cores(prof, phys)

    return {
        "tier": tier,
        "model_profile": model_profile,
        "n_threads": n_threads,
        "n_threads_batch": n_threads_batch,
        "n_batch": n_batch,
        "n_ubatch": n_ubatch,
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "flash_attn": True,
        "type_k": kv_type,
        "type_v": kv_type,
        "use_mmap": True,
        "use_mlock": False,
        "cache_reuse": 0 if tier == TIER_EDGE else 256,
        "llm_taskset": llm_mask,
        "sandbox_taskset": sandbox_mask,
        "sandbox_max_workers": 1 if tier == TIER_EDGE else max(1, min(4, max(1, prof.logical_threads - phys))),
        "torch_num_threads": phys,
        "use_bf16_cpu": prof.has_avx512_bf16 and not prof.has_gpu,
    }
