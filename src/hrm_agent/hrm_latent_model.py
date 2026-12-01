"""Torch implementation of the Sapient-style dual-timescale latent reasoner (training / reference).

Kept separate from ``hrm_latent_engine`` so inference on edge devices can run through ONNX Runtime
without importing torch. See ``hrm_agent.latent_onnx`` and ``training.export_onnx``.
"""

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hrm_agent.hrm_latent_config import PARADIGM_LABELS, HRMLatentConfig

@dataclass
class HRMLatentCarry:
    """Continuous latent memory carry for dual recurrent modules."""

    z_H: torch.Tensor
    z_L: torch.Tensor
    step: int = 0
    converged: bool = False
    halting_prob: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class SwiGLUMlp(nn.Module):
    def __init__(self, hidden_size: int, expansion: float = 2.0):
        super().__init__()
        intermediate = int(hidden_size * expansion)
        self.w1 = nn.Linear(hidden_size, intermediate, bias=False)
        self.w2 = nn.Linear(hidden_size, intermediate, bias=False)
        self.w3 = nn.Linear(intermediate, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class HRMAttentionBlock(nn.Module):
    """Recurrent block executing Multi-Head Attention and SwiGLU with RMSNorm."""

    def __init__(self, config: HRMLatentConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads,
            batch_first=True,
        )
        self.mlp = SwiGLUMlp(config.hidden_size, config.expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class HRMLatentModule(nn.Module):
    """Recurrent module stack (Module H or Module L)."""

    def __init__(self, num_layers: int, config: HRMLatentConfig):
        super().__init__()
        self.layers = nn.ModuleList([HRMAttentionBlock(config) for _ in range(num_layers)])

    def forward(self, hidden_states: torch.Tensor, state_injection: torch.Tensor) -> torch.Tensor:
        h = hidden_states + state_injection
        for layer in self.layers:
            h = layer(h)
        return h


class HRMLatentReasoner(nn.Module):
    """Sapient-style Dual-Timescale Latent Recurrent Reasoning Model."""

    def __init__(self, config: HRMLatentConfig | None = None):
        super().__init__()
        self.config = config or HRMLatentConfig()
        dim = self.config.hidden_size

        self.embed_tokens = nn.Embedding(self.config.vocab_size, dim)
        self.H_module = HRMLatentModule(self.config.H_layers, self.config)
        self.L_module = HRMLatentModule(self.config.L_layers, self.config)

        # ACT Halting head (Q-value: continue vs halt)
        self.halt_head = nn.Linear(dim, 2)

        # Invariant projection head (projects continuous attractor state into discrete concept tokens)
        self.concept_head = nn.Linear(dim, dim)

        # Learned domain paradigm classifier head
        self.paradigm_head = nn.Linear(dim, len(PARADIGM_LABELS))

        # Initial recurrent states
        self.H_init = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.L_init = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def init_carry(self, batch_size: int, seq_len: int) -> HRMLatentCarry:
        z_H = self.H_init.expand(batch_size, seq_len, -1).clone()
        z_L = self.L_init.expand(batch_size, seq_len, -1).clone()
        return HRMLatentCarry(z_H=z_H, z_L=z_L, step=0)

    def latent_cycles(
        self, input_embeds: torch.Tensor, z_H: torch.Tensor, z_L: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure tensor H_cycles x L_cycles recurrence (no Python-side state): traceable for ONNX export."""
        # Recurrent dual-timescale iteration (Sapient HRM Algorithm 1)
        for _h in range(self.config.H_cycles):
            for _l in range(self.config.L_cycles):
                # Low-level fast module receives additive injection of z_H and input embeddings
                z_L = self.L_module(z_L, z_H + input_embeds)
            # High-level slow module updates based on converged low-level state
            z_H = self.H_module(z_H, z_L)
        return z_H, z_L

    def forward_recurrent_step(
        self,
        input_embeds: torch.Tensor,
        carry: HRMLatentCarry,
    ) -> Tuple[HRMLatentCarry, torch.Tensor, torch.Tensor]:
        """Execute one complete dual-timescale recurrence step (H_cycles x L_cycles)."""
        z_H, z_L = self.latent_cycles(input_embeds, carry.z_H, carry.z_L)

        # Evaluate halting probability
        pooled = z_H.mean(dim=1)
        halt_logits = self.halt_head(pooled)
        halt_probs = F.softmax(halt_logits, dim=-1)
        prob_halt = halt_probs[:, 1].mean().item()

        converged = prob_halt >= self.config.halt_threshold or (carry.step + 1 >= self.config.max_steps)

        new_carry = HRMLatentCarry(
            z_H=z_H,
            z_L=z_L,
            step=carry.step + 1,
            converged=converged,
            halting_prob=prob_halt,
        )

        concept_repr = self.concept_head(z_H)
        return new_carry, concept_repr, halt_logits

    def reason_to_convergence(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, int, float]:
        """Iterate latent recurrence until adaptive halting convergence."""
        embeds = self.embed_tokens(input_ids)
        batch_size, seq_len, _ = embeds.shape
        carry = self.init_carry(batch_size, seq_len)

        steps = 0
        while not carry.converged:
            carry, concept_repr, _ = self.forward_recurrent_step(embeds, carry)
            steps += 1

        return concept_repr, steps, carry.halting_prob
