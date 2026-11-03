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


