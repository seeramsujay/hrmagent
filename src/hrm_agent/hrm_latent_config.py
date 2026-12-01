"""Torch-free constants and config for the HRM latent reasoner."""

from pydantic import BaseModel

PARADIGM_LABELS: list[str] = [
    "game_theory",
    "dynamic_programming",
    "shortest_path",
    "math_number_theory",
    "greedy",
    "terminal_diagnostics",
    "code_repair",
    "build_refactor",
]

PARADIGM_INVARIANTS: dict[str, str] = {
    "game_theory": (
        "Sprague-Grundy XOR sum theorem; optimal moves preserve 0-XOR P-position; O(1) periodic cycles."
    ),
    "dynamic_programming": (
        "Optimal substructure via frequency state array; dp[i] = max(dp[i-1], dp[i-2] + count[i]*i)."
    ),
    "shortest_path": (
        "Dijkstra priority queue greedily expands minimal unvisited distance; triangle inequality invariant."
    ),
    "math_number_theory": "Prime sieve bounding; T-primes must be squares of distinct primes.",
    "greedy": "Sweep-line interval reservation sorting by start coordinates.",
    "terminal_diagnostics": (
        "Deterministic log/data parsing, aggregation, and schema-compliant CLI output generation."
    ),
    "code_repair": (
        "Boundary, null/empty guard, and off-by-one localization via targeted SEARCH/REPLACE diffs."
    ),
    "build_refactor": (
        "64-bit integer safety, multi-file symbol/config migration, and compiler/test verification."
    ),
}


class HRMLatentConfig(BaseModel):
    """Configuration for Sapient-style recurrent HRM latent engine."""

    hidden_size: int = 512
    num_heads: int = 8
    H_cycles: int = 2
    L_cycles: int = 3
    H_layers: int = 2
    L_layers: int = 2
    expansion: float = 2.0
    rms_norm_eps: float = 1e-5
    halt_threshold: float = 0.85
    max_steps: int = 12
    vocab_size: int = 32000
    forward_dtype: str = "float32"
