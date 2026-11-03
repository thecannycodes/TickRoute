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


