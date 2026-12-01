"""Training and fine-tuning pipeline for Sapient-style HRM Latent Reasoner.

Trains:
1. Module H and Module L recurrent weights on high-star (10k+ stars) code invariants
   and competitive programming blueprints.
2. ACT Halting Q-head to converge dynamically without redundant forward recurrence.
3. Invariant projection head to align latent attractor states with ground-truth invariants.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from rich.console import Console
from rich.panel import Panel

from hrm_agent.hrm_latent_engine import PARADIGM_LABELS, HRMLatentConfig, HRMLatentReasoner
from hrm_agent.system_opt import detect_system_profile, recommend_runtime_config


def load_training_corpus(
    production_code_path: str = "data/curated/production_code_10k_stars.jsonl",
    blueprints_path: str = "data/curated/node1_blueprints.jsonl",
    codechef_raw_path: str = "data/codechef_raw.json",
    domain_invariants_path: str = "data/curated/swebench_terminalbench_invariants.jsonl",
) -> list[dict[str, Any]]:
    """Load combined dataset of 10k+ stars invariants, CP blueprints, CodeChef, and SWE/TB domain invariants."""
    samples: list[dict[str, Any]] = []

    if os.path.exists(domain_invariants_path):
        with open(domain_invariants_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    samples.append(
                        {
                            "input_text": item.get("input_text", ""),
                            "target_invariant": item.get("target_invariant", ""),
                            "paradigm": item.get("paradigm", "code_repair"),
                        }
                    )

    # 1. Load 10k+ stars production code
    if os.path.exists(production_code_path):
        with open(production_code_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    samples.append(
                        {
                            "input_text": f"{item.get('task', '')} ({item.get('language', '')})",
                            "target_invariant": item.get("invariant", ""),
                            "paradigm": item.get("paradigm", "greedy"),
                        }
                    )

    # 2. Load CP blueprints
    if os.path.exists(blueprints_path):
        with open(blueprints_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    prompt = item.get("prompt", "")
                    completion = item.get("completion", "")
                    samples.append(
                        {
                            "input_text": prompt[:256],
                            "target_invariant": completion[:256],
                            "paradigm": "greedy",
                        }
                    )

    # 3. Load CodeChef problems and their algorithmic thought invariants
    if os.path.exists(codechef_raw_path):
        with open(codechef_raw_path, "r", encoding="utf-8") as f:
            try:
                cc_items = json.load(f)
                for item in cc_items:
                    title = item.get("title", "")
                    desc = item.get("description", "")
                    thought = item.get("thought", "")
                    paradigm = item.get("paradigm", "greedy")
                    if paradigm not in PARADIGM_LABELS:
                        paradigm = "greedy"
                    target = (
                        thought[:256] if thought else f"Paradigm: {paradigm}. Optimal invariant and state transitions."
                    )
                    samples.append(
                        {
                            "input_text": f"CodeChef: {title}\n{desc[:200]}",
                            "target_invariant": target,
                            "paradigm": paradigm,
                        }
                    )
            except Exception:
                pass

    return samples


def train_hrm_latent(
    output_dir: str = "outputs/checkpoints_hrm_latent",
    epochs: int = 12,
    learning_rate: float = 3e-4,
    device: str = "auto",
    metrics_output_path: str = "outputs/finetune_hrm_latent_metrics.json",
) -> str:
    """Train HRM latent recurrent reasoner on invariant discovery & paradigm classification."""
    console = Console()
    console.print(Panel.fit("[bold magenta]Training HRM Latent Recurrent Reasoner[/bold magenta]"))

    profile = detect_system_profile()
    rec = recommend_runtime_config(profile)
    dev = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        try:
            torch.set_num_threads(int(rec["torch_num_threads"]))
        except Exception:
            pass
    console.print(f"[cyan]Compute Device:[/cyan] {dev} (threads={torch.get_num_threads()})")

    corpus = load_training_corpus()
    if not corpus:
        raise ValueError("Training corpus is empty. Ensure data/curated/ has valid jsonl files.")

    console.print(f"[cyan]Loaded training samples:[/cyan] {len(corpus)}")

    config = HRMLatentConfig(
        hidden_size=256,
        num_heads=4,
        H_cycles=2,
        L_cycles=3,
        H_layers=2,
        L_layers=2,
        vocab_size=32000,
    )
    model = HRMLatentReasoner(config).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    model.train()
    target_embedder = nn.Embedding(config.vocab_size, config.hidden_size).to(dev)
    paradigm_to_idx = {label: i for i, label in enumerate(PARADIGM_LABELS)}

    epoch_losses: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(epochs):
        total_loss = 0.0
        correct_cls = 0
        for sample in corpus:
            inp_str = sample["input_text"]
            tgt_str = sample["target_invariant"]
            p_label = sample.get("paradigm", "greedy")
            p_idx = paradigm_to_idx.get(p_label, paradigm_to_idx["greedy"])

            inp_tokens = torch.tensor([[min(ord(c), 31999) for c in inp_str[:128]]], device=dev)
            tgt_tokens = torch.tensor([[min(ord(c), 31999) for c in tgt_str[:128]]], device=dev)
            if inp_tokens.shape[1] == 0:
                inp_tokens = torch.tensor([[1, 2, 3]], device=dev)
            if tgt_tokens.shape[1] == 0:
                tgt_tokens = torch.tensor([[4, 5, 6]], device=dev)

            optimizer.zero_grad()

            embeds = model.embed_tokens(inp_tokens)
            carry = model.init_carry(embeds.shape[0], embeds.shape[1])

            carry, concept_repr, halt_logits = model.forward_recurrent_step(embeds, carry)

            with torch.no_grad():
                tgt_repr = target_embedder(tgt_tokens).mean(dim=1)

            pred_pooled = concept_repr.mean(dim=1)
            align_loss = 1.0 - torch.cosine_similarity(pred_pooled, tgt_repr).mean()

            paradigm_logits = model.paradigm_head(pred_pooled)
            paradigm_target = torch.tensor([p_idx], device=dev)
            cls_loss = nn.functional.cross_entropy(paradigm_logits, paradigm_target)
            if int(paradigm_logits.argmax(dim=-1).item()) == p_idx:
                correct_cls += 1

            halt_target = torch.tensor([1 if carry.step >= 3 else 0], device=dev)
            halt_loss = nn.functional.cross_entropy(halt_logits, halt_target)

            loss = align_loss + cls_loss + 0.1 * halt_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(corpus)
        acc = correct_cls / len(corpus)
        epoch_losses.append({"epoch": epoch + 1, "loss": round(avg_loss, 4), "paradigm_acc": round(acc, 4)})
        console.print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} | Paradigm Acc: {acc * 100:.1f}%")

    wall_sec = round(time.perf_counter() - t0, 2)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model_file = out_path / "hrm_latent_reasoner.pt"
    torch.save({"config": config.model_dump(), "state_dict": model.state_dict()}, model_file)

    metrics = {
        "samples": len(corpus),
        "epochs": epochs,
        "device": dev,
        "threads": torch.get_num_threads(),
        "wall_seconds": wall_sec,
        "initial_loss": epoch_losses[0]["loss"] if epoch_losses else None,
        "final_loss": epoch_losses[-1]["loss"] if epoch_losses else None,
        "final_paradigm_acc": epoch_losses[-1]["paradigm_acc"] if epoch_losses else None,
        "epoch_history": epoch_losses,
        "checkpoint_path": str(model_file),
    }
    Path(metrics_output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_output_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    console.print(f"[bold green]Saved trained HRM Latent model to {model_file} ({wall_sec}s)[/bold green]")
    return str(model_file)


if __name__ == "__main__":
    train_hrm_latent()
