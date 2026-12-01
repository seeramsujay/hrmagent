"""Tests for system hardware detection, CPU mask parsing, and runtime tuning."""

from hrm_agent.system_opt import (
    SystemProfile,
    detect_cpp_compiler,
    detect_system_profile,
    parse_cpu_mask,
    recommend_runtime_config,
)


def test_parse_cpu_mask_ranges_and_lists():
    assert parse_cpu_mask("0-7") == {0, 1, 2, 3, 4, 5, 6, 7}
    assert parse_cpu_mask("0-11") == set(range(12))
    assert parse_cpu_mask("0-3,8-11") == {0, 1, 2, 3, 8, 9, 10, 11}
    assert parse_cpu_mask("2") == {2}
    assert parse_cpu_mask(None) == set()


def test_detect_system_profile_and_compiler():
    prof = detect_system_profile()
    assert prof.physical_cores >= 1
    assert prof.logical_threads >= prof.physical_cores
    assert prof.total_ram_gb > 0
    compiler = detect_cpp_compiler()
    assert compiler is not None and len(compiler) >= 1


def test_recommend_runtime_config_zen4_asymmetric():
    zen4 = SystemProfile(
        cpu_model="AMD Ryzen 9 7900X 12-Core Processor",
        physical_cores=12,
        logical_threads=24,
        has_avx2=True,
        has_avx512f=True,
        has_avx512_vnni=True,
        has_avx512_bf16=True,
        total_ram_gb=30.0,
        available_ram_gb=25.0,
        cuda_available=False,
    )
    rec = recommend_runtime_config(zen4)
    assert rec["n_threads"] == 4
    assert rec["n_threads_batch"] == 12
    assert rec["n_batch"] == 1024
    assert rec["n_ctx"] == 4096
    assert rec["flash_attn"] is True
    assert rec["type_k"] == "f16"
    assert rec["type_v"] == "f16"
    assert rec["use_bf16_cpu"] is True


# --- Edge / main device tiering -------------------------------------------------------------

import pytest

from hrm_agent.model_config import build_node_engines, load_models_config, resolve_node_configs
from hrm_agent.system_opt import _parse_cpuinfo, classify_tier, format_cpu_mask

RPI4 = SystemProfile(
    cpu_model="Cortex-A72", device_model="Raspberry Pi 4 Model B", arch="aarch64", is_arm=True,
    physical_cores=4, logical_threads=4, total_ram_gb=3.7, available_ram_gb=2.9, usable_cpus=[0, 1, 2, 3],
)
JETSON = SystemProfile(
    cpu_model="ARMv8", device_model="NVIDIA Jetson Orin Nano", arch="aarch64", is_arm=True,
    physical_cores=6, logical_threads=6, total_ram_gb=7.4, available_ram_gb=5.0, cuda_available=True,
    vram_gb=7.4, usable_cpus=list(range(6)),
)
LAPTOP = SystemProfile(
    cpu_model="Intel i7", physical_cores=6, logical_threads=12, has_avx2=True,
    total_ram_gb=16.0, available_ram_gb=11.0, usable_cpus=list(range(12)),
)
M_SERIES = SystemProfile(
    cpu_model="Apple M2 Pro", arch="arm64", os_name="darwin", is_arm=True, physical_cores=10, logical_threads=10,
    total_ram_gb=32.0, available_ram_gb=19.0, metal_available=True, vram_gb=32.0, usable_cpus=list(range(10)),
)


def test_tier_classification():
    assert classify_tier(RPI4) == "edge"
    assert classify_tier(JETSON) == "edge"  # Jetson-class boards stay edge even with a GPU
    assert classify_tier(LAPTOP) == "standard"
    assert classify_tier(M_SERIES) == "performance"


def test_edge_config_is_small_and_unpinned():
    rec = recommend_runtime_config(RPI4)
    assert rec["tier"] == "edge" and rec["model_profile"] == "edge"
    assert rec["n_ctx"] <= 2048 and rec["n_batch"] <= 256
    assert rec["type_k"] == "q8_0"
    assert rec["n_threads"] == 4 and rec["n_threads_batch"] == 4  # ARM cores are physical, not halved
    assert rec["llm_taskset"] is None and rec["sandbox_taskset"] is None
    assert rec["sandbox_max_workers"] == 1
    assert rec["n_gpu_layers"] == 0


def test_gpu_offload_for_jetson_and_metal():
    assert recommend_runtime_config(JETSON)["n_gpu_layers"] == -1
    assert recommend_runtime_config(M_SERIES)["n_gpu_layers"] == -1
    assert recommend_runtime_config(LAPTOP)["n_gpu_layers"] == 0


def test_force_edge_tier_on_big_host():
    rec = recommend_runtime_config(LAPTOP, tier="edge")
    assert rec["tier"] == "edge" and rec["n_ctx"] <= 2048
    with pytest.raises(ValueError):
        recommend_runtime_config(LAPTOP, tier="nope")


def test_cgroup_limits_demote_big_host_to_edge():
    limited = SystemProfile(
        physical_cores=16, logical_threads=32, total_ram_gb=64.0, available_ram_gb=60.0,
        usable_cpus=list(range(32)), cpu_quota=2.0, mem_limit_gb=3.0,
    )
    assert limited.effective_cores == 2
    assert limited.effective_ram_gb <= 3.0
    assert classify_tier(limited) == "edge"


def test_affinity_limits_effective_cores():
    pinned = SystemProfile(physical_cores=12, logical_threads=24, usable_cpus=[0, 1, 2, 3], total_ram_gb=32.0)
    assert pinned.effective_cores == 4


def test_core_partition_never_overlaps_and_uses_real_core_ids():
    smt = SystemProfile(physical_cores=8, logical_threads=16, total_ram_gb=32.0, available_ram_gb=30.0,
                        usable_cpus=list(range(16)))
    rec = recommend_runtime_config(smt)
    assert rec["llm_taskset"] == "0-7" and rec["sandbox_taskset"] == "8-15"

    no_smt = SystemProfile(physical_cores=8, logical_threads=8, total_ram_gb=32.0, available_ram_gb=30.0,
                           usable_cpus=list(range(8)))
    rec = recommend_runtime_config(no_smt)
    llm, sb = parse_cpu_mask(rec["llm_taskset"]), parse_cpu_mask(rec["sandbox_taskset"])
    assert llm and sb and not (llm & sb)

    # Non-contiguous allowed cores (e.g. container cpuset) must be respected.
    sparse = SystemProfile(physical_cores=8, logical_threads=16, total_ram_gb=32.0, available_ram_gb=30.0,
                           usable_cpus=[0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23][:16])
    rec = recommend_runtime_config(sparse)
    assert parse_cpu_mask(rec["llm_taskset"]) | parse_cpu_mask(rec["sandbox_taskset"]) <= set(sparse.usable_cpus)


def test_format_cpu_mask_roundtrip():
    assert format_cpu_mask([0, 1, 2, 3, 8, 10, 11]) == "0-3,8,10-11"
    assert parse_cpu_mask(format_cpu_mask([5, 6, 9])) == {5, 6, 9}
    assert format_cpu_mask([]) == ""


def test_parse_cpuinfo_arm_has_no_core_ids():
    text = "processor\t: 0\nmodel name\t: ARMv7\nFeatures\t: fp asimd asimddp\n\nprocessor\t: 1\nFeatures\t: fp asimd\n"
    info = _parse_cpuinfo(text)
    assert info["procs"] == 2 and not info["pairs"] and "asimddp" in info["flags"]


def test_detect_profile_is_consistent_on_this_host():
    prof = detect_system_profile()
    assert prof.physical_cores <= prof.logical_threads
    assert 1 <= prof.effective_cores <= prof.physical_cores
    assert recommend_runtime_config(prof)["tier"] in ("edge", "standard", "performance")


def test_model_topology_follows_device_profile():
    cfg = load_models_config()
    topo, nodes, rec = resolve_node_configs(cfg, "auto", RPI4)
    assert topo == "edge" and rec["tier"] == "edge"
    assert len({n["model_path"] for n in nodes.values()}) == 1
    assert all(n["context_length"] <= 2048 for n in nodes.values())

    topo, nodes, _ = resolve_node_configs(cfg, "auto", M_SERIES)
    assert topo == "option_a"
    assert len({n["model_path"] for n in nodes.values()}) == 2  # planner + shared coder/critic

    topo, _, _ = resolve_node_configs(cfg, "edge", M_SERIES)
    assert topo == "edge"
    with pytest.raises(ValueError):
        resolve_node_configs(cfg, "bogus", RPI4)


def test_engines_are_shared_per_distinct_model():
    cfg = load_models_config()
    created = []

    def factory(**kw):
        created.append(kw["model_path"])
        return object()

    _, nodes, _ = resolve_node_configs(cfg, "auto", RPI4)
    engines = build_node_engines(nodes, factory)
    assert len(created) == 1
    assert engines["node1_planner"] is engines["node2_coder"] is engines["node3_critic"]

    created.clear()
    _, nodes, _ = resolve_node_configs(cfg, "main", M_SERIES)
    build_node_engines(nodes, factory)
    assert len(created) == 2  # coder and critic share the 1.5B Qwen
