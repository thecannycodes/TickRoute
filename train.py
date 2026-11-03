"""LoRA supervised fine-tuning script for Qwen2.5-0.5B-Instruct on TickRoute."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from tickroute.metrics import count_parameters
from tickroute.modeling import (
    build_lora_model,
    encode_sft_example,
    load_base_model,
    load_tokenizer,
    select_device,
    set_seed,
)


class _MpsCacheCallback(TrainerCallback):
    """Release cached MPS allocator blocks after evaluation/logging to prevent unified-RAM thrashing."""

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step % 25 == 0 and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class SftTargetOnlyTrainer(Trainer):
    """Computes exact SFT cross-entropy solely on non-(-100) target token positions."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        core_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
        backbone_out = base_causal.model(**core_inputs, use_cache=False)
        hidden = backbone_out.last_hidden_state[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels != -100

        if not bool(mask.any()):
            loss = hidden.sum() * 0.0
            return (loss, None) if return_outputs else loss

        logits = base_causal.lm_head(hidden[mask])
        loss = torch.nn.functional.cross_entropy(logits.float(), shift_labels[mask], reduction="mean")
        return (loss, (loss.detach(),)) if return_outputs else loss


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train_lora(
    config_path: Path,
    rank: int | None = None,
    lora_alpha: int | None = None,
    epochs: int | None = None,
    learning_rate: float | None = None,
    train_path: Path = Path("data/processed/train.jsonl"),
    val_path: Path = Path("data/processed/val.jsonl"),
    out_dir: Path = Path("outputs"),
    device_arg: str = "auto",
    seed_override: int | None = None,
) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = seed_override if seed_override is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    base_model_name = cfg["base_model"]
    max_length = int(cfg.get("max_length", 384))
    lora_cfg = dict(cfg["lora"])
    train_cfg = dict(cfg["training"])

    r = int(rank if rank is not None else lora_cfg["r"])
    # Keep scaling ratio alpha/r = 2.0 consistent across rank ablation runs unless overridden.
    alpha = int(lora_alpha if lora_alpha is not None else (2 * r))
    dropout = float(lora_cfg.get("lora_dropout", 0.05))
    target_modules = list(lora_cfg["target_modules"])

    lr = float(learning_rate if learning_rate is not None else train_cfg["learning_rate"])
    num_epochs = int(epochs if epochs is not None else train_cfg["num_train_epochs"])
    per_device_bs = int(train_cfg.get("per_device_train_batch_size", 4))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 2))
    eval_bs = int(train_cfg.get("per_device_eval_batch_size", 8))
    eval_steps = int(train_cfg.get("eval_steps", 100))
    patience = int(train_cfg.get("early_stopping_patience", 2))

    device = select_device(device_arg)
    print(f"Training LoRA r={r}, alpha={alpha}, lr={lr}, epochs={num_epochs}, seed={seed} on device={device}")

    tokenizer = load_tokenizer(base_model_name)
    # Right padding during training ensures clean causal attention with label masking.
    tokenizer.padding_side = "right"

    raw_train = load_jsonl(train_path)
    raw_val = load_jsonl(val_path)

    train_encoded = [
        encode_sft_example(tokenizer, rec["text"], rec["category"], rec["priority"], max_length=max_length)
        for rec in raw_train
    ]
    val_encoded = [
        encode_sft_example(tokenizer, rec["text"], rec["category"], rec["priority"], max_length=max_length)
        for rec in raw_val
    ]

    train_ds = Dataset.from_list(train_encoded)
    val_ds = Dataset.from_list(val_encoded)

    # Load model in float32 on CPU, bfloat16 on CUDA/MPS when supported;
    # keep Trainer amp flags safe for Apple Silicon MPS.
    if device.type == "cuda":
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_bf16 = torch.cuda.is_bf16_supported()
        use_fp16 = not use_bf16
    elif device.type == "mps":
        model_dtype = torch.bfloat16
        use_bf16 = False
        use_fp16 = False
    else:
        model_dtype = torch.float32
        use_bf16 = False
        use_fp16 = False

    base_model = load_base_model(base_model_name, device=device, dtype=model_dtype)
    base_model.config.use_cache = False
    model = build_lora_model(
        base_model,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
    )
    param_stats = count_parameters(model)
    print(
        f"Parameters: total={param_stats['total_params']:,}, "
        f"trainable={param_stats['trainable_params']:,} ({param_stats['trainable_pct']:.4f}%)"
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (per_device_bs * grad_accum)))
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    run_name = f"lora_r{r}"
    ckpt_dir = out_dir / "checkpoints" / run_name
    adapter_dir = out_dir / "adapters" / run_name
    metrics_dir = out_dir / "metrics"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=lr,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=eval_bs,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=num_epochs,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        warmup_steps=warmup_steps,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_fp16,
        prediction_loss_only=True,
        seed=seed,
        data_seed=seed,
        dataloader_pin_memory=False,
        report_to=[],
        remove_unused_columns=False,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    trainer = SftTargetOnlyTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=patience),
            _MpsCacheCallback(),
        ],
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    train_seconds = round(time.perf_counter() - t0, 2)

    eval_result = trainer.evaluate()
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Extract clean train/eval log history for plotting & auditability.
    history = list(trainer.state.log_history)
    summary = {
        "run_name": run_name,
        "base_model": base_model_name,
        "seed": seed,
        "device": str(device),
        "dtype": str(model_dtype),
        "lora": {
            "r": r,
            "lora_alpha": alpha,
            "lora_dropout": dropout,
            "target_modules": target_modules,
        },
        "hyperparameters": {
            "learning_rate": lr,
            "per_device_train_batch_size": per_device_bs,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": per_device_bs * grad_accum,
            "num_train_epochs": num_epochs,
            "lr_scheduler_type": training_args.lr_scheduler_type,
            "warmup_steps": warmup_steps,
            "weight_decay": training_args.weight_decay,
            "max_length": max_length,
            "early_stopping_patience": patience,
            "eval_steps": eval_steps,
        },
        "params": param_stats,
        "train_seconds": train_seconds,
        "train_loss": round(float(train_result.training_loss), 5),
        "best_val_loss": round(float(eval_result["eval_loss"]), 5),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": trainer.state.global_step,
        "adapter_dir": str(adapter_dir),
        "log_history": history,
    }
    summary_path = metrics_dir / f"train_{run_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete in {train_seconds}s | best_val_loss={summary['best_val_loss']} | saved to {adapter_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-0.5B-Instruct with LoRA for TickRoute.")
    parser.add_argument("--config", type=Path, default=Path("configs/lora_default.json"))
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    train_lora(
        config_path=args.config,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        learning_rate=args.lr,
        train_path=args.train_path,
        val_path=args.val_path,
        out_dir=args.out_dir,
        device_arg=args.device,
        seed_override=args.seed,
    )


if __name__ == "__main__":
    main()
