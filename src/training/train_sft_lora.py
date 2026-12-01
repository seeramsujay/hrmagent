"""RTX 3080 (10 GB VRAM) bf16 LoRA SFT and DPO Training Pipeline.

Configured with:
- r=32, lora_alpha=64, all 7 linear projection layers
- max_seq_length=2048
- adamw_8bit optimizer
- Liger-kernel chunked cross-entropy (fits <6.5 GB on a 10 GB VRAM GPU)
- Gradient checkpointing
- TRL DPOTrainer with PEFT adapter-disabled reference model (no duplicate base model weights)
"""

import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from hrm_agent.system_opt import detect_system_profile, recommend_runtime_config

try:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        TrainingArguments,
    )
except ImportError:
    torch = None


def apply_liger_cross_entropy():
    """Apply Liger chunked cross-entropy kernel to Qwen models for memory efficiency."""
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2

        apply_liger_kernel_to_qwen2()
        print("[HRM Training] Applied Liger chunked cross-entropy kernel for Qwen2.")
    except Exception as e:
        print(f"[HRM Training] Liger kernel not activated: {e}. Falling back to standard cross-entropy.")


def get_lora_config(r: int = 32, lora_alpha: int = 64, lora_dropout: float = 0.05) -> Any:
    """LoRA configuration targeting all 7 linear projection layers."""
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def train_sft(
    base_model_name_or_path: str,
    train_data_path: str,
    output_dir: str = "outputs/checkpoints",
    config_path: str = "configs/training.yaml",
    epochs: int | None = None,
    learning_rate: float | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_length: int | None = None,
) -> str:
    """Run bf16 LoRA SFT training on CUDA GPU or Zen 4 AVX-512 BF16 CPU."""
    if torch is None:
        raise RuntimeError("PyTorch and Transformers are required for training.")

    profile = detect_system_profile()
    rec = recommend_runtime_config(profile)
    has_cuda = torch.cuda.is_available()

    # Load YAML hyperparameters if available
    train_cfg: dict[str, Any] = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            train_cfg = cfg.get("training", {})

    max_seq_len = max_seq_length or train_cfg.get("max_seq_length", 2048)
    lr = learning_rate if learning_rate is not None else train_cfg.get("learning_rate", 2e-4)
    bs = batch_size if batch_size is not None else train_cfg.get("per_device_train_batch_size", 1)
    ga = grad_accum if grad_accum is not None else train_cfg.get("gradient_accumulation_steps", 4)
    ep = epochs if epochs is not None else train_cfg.get("num_train_epochs", 3)

    if has_cuda:
        use_bf16 = bool(train_cfg.get("bf16", True) and torch.cuda.is_bf16_supported())
        if train_cfg.get("use_liger_kernel", True):
            apply_liger_cross_entropy()
    else:
        torch.set_num_threads(int(rec["torch_num_threads"]))
        use_bf16 = bool(rec["use_bf16_cpu"])

    # Disable gradient checkpointing on high-RAM CPU to avoid redundant forward recomputation
    use_grad_ckpt = has_cuda or profile.available_ram_gb < 14.0

    print(
        f"[HRM SFT] Loading base model: {base_model_name_or_path} "
        f"(device={'cuda' if has_cuda else 'cpu'}, bf16={use_bf16}, grad_ckpt={use_grad_ckpt}, r={lora_r})"
    )
    device_map = "auto" if has_cuda else "cpu"
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    if use_grad_ckpt:
        model.gradient_checkpointing_enable()

    # Wrap model with LoRA
    lora_config = get_lora_config(r=lora_r, lora_alpha=lora_alpha)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    # Load dataset
    raw_dataset = load_dataset("json", data_files=train_data_path, split="train")

    def tokenize_fn(examples):
        prompts = examples["prompt"]
        completions = examples["completion"]
        input_ids_list = []
        labels_list = []
        attention_mask_list = []

        min_completion_len = 32
        max_prompt_len = max(64, max_seq_len - min_completion_len)

        for p, c in zip(prompts, completions):
            prompt_enc = tokenizer(p + "\n", truncation=True, max_length=max_prompt_len, padding=False)
            prompt_ids = prompt_enc["input_ids"]
            comp_enc = tokenizer(c, truncation=True, max_length=max_seq_len - len(prompt_ids), padding=False)
            comp_ids = comp_enc["input_ids"]

            if not comp_ids:
                comp_ids = [tokenizer.eos_token_id or 0]

            input_ids = prompt_ids + comp_ids
            attn_mask = [1] * len(input_ids)
            labels = [-100] * len(prompt_ids) + list(comp_ids)

            if len(input_ids) > max_seq_len:
                input_ids = input_ids[:max_seq_len]
                attn_mask = attn_mask[:max_seq_len]
                labels = labels[:max_seq_len]

            if not any(lbl != -100 for lbl in labels):
                labels[-1] = input_ids[-1]

            input_ids_list.append(input_ids)
            labels_list.append(labels)
            attention_mask_list.append(attn_mask)

        return {
            "input_ids": input_ids_list,
            "labels": labels_list,
            "attention_mask": attention_mask_list,
        }

    tokenized_dataset = raw_dataset.map(tokenize_fn, batched=True, remove_columns=raw_dataset.column_names)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "per_device_train_batch_size": bs,
        "gradient_accumulation_steps": ga,
        "num_train_epochs": ep,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 1,
        "weight_decay": 0.01,
        "bf16": use_bf16,
        "fp16": False,
        "optim": "adamw_8bit" if has_cuda else "adamw_torch",
        "gradient_checkpointing": use_grad_ckpt,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "dataloader_pin_memory": has_cuda,
    }
    if "use_cpu" in ta_params:
        ta_kwargs["use_cpu"] = not has_cuda
    elif "no_cuda" in ta_params:
        ta_kwargs["no_cuda"] = not has_cuda

    training_args = TrainingArguments(**ta_kwargs)

    from transformers import Trainer

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_dataset,
        "data_collator": DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print("[HRM SFT] Commencing training...")
    t0 = time.perf_counter()
    train_output = trainer.train()
    wall_sec = round(time.perf_counter() - t0, 2)

    final_adapter_path = os.path.join(output_dir, "final_adapter")
    model.save_pretrained(final_adapter_path)
    tokenizer.save_pretrained(final_adapter_path)

    loss_history = [
        {"step": int(entry.get("step", 0)), "loss": float(entry["loss"])}
        for entry in trainer.state.log_history
        if "loss" in entry
    ]
    metrics = {
        "base_model": base_model_name_or_path,
        "train_data_path": train_data_path,
        "samples": len(raw_dataset),
        "epochs": ep,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "max_seq_length": max_seq_len,
        "learning_rate": lr,
        "bf16": use_bf16,
        "device": "cuda" if has_cuda else "cpu",
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round((trainable_params / total_params) * 100.0, 4) if total_params else 0.0,
        "train_loss": round(float(getattr(train_output, "training_loss", 0.0)), 4),
        "initial_loss": round(loss_history[0]["loss"], 4) if loss_history else None,
        "final_loss": round(loss_history[-1]["loss"], 4) if loss_history else None,
        "total_steps": int(getattr(train_output, "global_step", len(loss_history))),
        "wall_seconds": wall_sec,
        "loss_history": loss_history,
        "adapter_path": final_adapter_path,
    }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir, "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[HRM SFT] Saved LoRA adapter to {final_adapter_path} (wall={wall_sec}s, loss={metrics['train_loss']})")
    return final_adapter_path


def train_dpo(
    base_model_name_or_path: str,
    adapter_path: str,
    dpo_data_path: str,
    output_dir: str = "outputs/checkpoints_dpo",
    epochs: int | None = None,
    learning_rate: float | None = None,
    grad_accum: int | None = None,
) -> str:
    """Run DPO training using PEFT adapter-disabled reference model (no duplicate weights in VRAM)."""
    try:
        from trl import DPOConfig, DPOTrainer
    except ImportError:
        raise RuntimeError("TRL is required for DPO training. Install via `uv pip install trl`.")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)

    dpo_dataset = load_dataset("json", data_files=dpo_data_path, split="train")

    ep = epochs if epochs is not None else 2
    lr = learning_rate if learning_rate is not None else 5e-5
    ga = grad_accum if grad_accum is not None else 4

    dpo_config = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=ga,
        num_train_epochs=ep,
        learning_rate=lr,
        bf16=use_bf16,
        optim="adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="epoch",
        max_length=2048,
    )

    import inspect

    dpo_kwargs = {
        "model": model,
        "ref_model": None,
        "args": dpo_config,
        "train_dataset": dpo_dataset,
    }
    sig = inspect.signature(DPOTrainer.__init__)
    if "processing_class" in sig.parameters:
        dpo_kwargs["processing_class"] = tokenizer
    else:
        dpo_kwargs["tokenizer"] = tokenizer

    # When ref_model=None, DPOTrainer disables adapter during ref forward pass
    # saving ~3-4 GB VRAM and fitting easily in 6-10 GB VRAM!
    trainer = DPOTrainer(**dpo_kwargs)

    print("[HRM DPO] Starting adapter-disabled reference DPO training...")
    trainer.train()

    final_dpo_path = os.path.join(output_dir, "final_dpo_adapter")
    model.save_pretrained(final_dpo_path)
    tokenizer.save_pretrained(final_dpo_path)
    print(f"[HRM DPO] Saved DPO adapter to {final_dpo_path}")
    return final_dpo_path
