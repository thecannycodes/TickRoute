"""Model loading, deterministic seeding, LoRA configuration, and inference helpers."""

from __future__ import annotations

import os
import random
import time
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from tickroute.schema import ParsedPrediction, build_baseline_messages, build_sft_messages, parse_prediction


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def select_device(requested: str | None = None) -> torch.device:
    """Select computation device: explicit request or auto-detect (cuda > mps > cpu)."""
    if requested and requested != "auto":
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS device requested but torch.backends.mps.is_available() is False.")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
        return torch.device(requested)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(device: torch.device) -> torch.dtype:
    """Choose a numerically stable dtype supported by the target device."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        # bfloat16 works on modern Apple Silicon PyTorch, while float16 has broad MPS kernel coverage.
        return torch.bfloat16
    return torch.float32


