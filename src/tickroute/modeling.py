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


def sync_device(device: torch.device) -> None:
    """Synchronize accelerator streams for accurate wall-clock latency measurements."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load_tokenizer(model_name_or_path: str) -> Any:
    """Load tokenizer with left-padding configured for causal LM batch generation."""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_base_model(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> Any:
    """Load base causal language model onto the requested device."""
    target_dtype = dtype or resolve_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=target_dtype,
    )
    model.to(device)
    if model.config.pad_token_id is None and model.config.eos_token_id is not None:
        model.config.pad_token_id = model.config.eos_token_id
    return model


def build_lora_model(
    base_model: Any,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
) -> Any:
    """Wrap a base model with a LoRA PEFT adapter."""
    modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=modules,
        bias="none",
    )
    peft_model = get_peft_model(base_model, config)
    return peft_model


def load_adapter_model(
    base_model_name: str,
    adapter_path: str,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> tuple[Any, Any]:
    """Load base model + trained LoRA adapter and tokenizer."""
    tokenizer = load_tokenizer(base_model_name)
    base_model = load_base_model(base_model_name, device=device, dtype=dtype)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.to(device)
    model.eval()
    return model, tokenizer


def encode_sft_example(
    tokenizer: Any,
    text: str,
    category: str,
    priority: str,
    max_length: int = 384,
) -> dict[str, list[int]]:
    """Tokenize a single SFT example with loss masked (-100) on prompt tokens."""
    prompt_messages = build_sft_messages(text)
    full_messages = build_sft_messages(text, category=category, priority=priority)

    prompt_str = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_str = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_enc = tokenizer(
        full_str,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]

    # Ensure target tokens remain intact even if ticket body is long.
    if len(prompt_ids) >= len(input_ids):
        # Truncate ticket body aggressively if needed so the target JSON stays unmasked.
        target_len = max(len(input_ids) - min(len(prompt_ids), max_length - 32), 0)
        if target_len < 16:
            trimmed_text = text[:600]
            prompt_messages = build_sft_messages(trimmed_text)
            full_messages = build_sft_messages(trimmed_text, category=category, priority=priority)
            prompt_str = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            full_str = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=max_length)
            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


@torch.inference_mode()
def predict_single(
    model: Any,
    tokenizer: Any,
    text: str,
    device: torch.device,
    mode: str = "sft",
    max_new_tokens: int = 48,
) -> tuple[ParsedPrediction, float]:
    """Run deterministic inference for one ticket and return (ParsedPrediction, latency_ms)."""
    messages = build_baseline_messages(text) if mode == "baseline" else build_sft_messages(text)
    prompt_str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = inputs["input_ids"].shape[1]

    sync_device(device)
    t0 = time.perf_counter()
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    sync_device(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = output_ids[0, prompt_len:]
    raw_output = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return parse_prediction(raw_output), latency_ms


@torch.inference_mode()
def predict_batch(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    mode: str = "sft",
    batch_size: int = 16,
    max_new_tokens: int = 48,
) -> tuple[list[ParsedPrediction], list[float]]:
    """Run deterministic batched inference and record amortized per-ticket latency."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    predictions: list[ParsedPrediction] = []
    latencies_ms: list[float] = []

    try:
        for start in tqdm(range(0, len(texts), batch_size), desc=f"Infer({mode})", unit="batch"):
            chunk = texts[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    build_baseline_messages(t) if mode == "baseline" else build_sft_messages(t),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for t in chunk
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024 if mode == "baseline" else 512,
                add_special_tokens=False,
            ).to(device)
            prompt_len = inputs["input_ids"].shape[1]

            sync_device(device)
            t0 = time.perf_counter()
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            sync_device(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / max(len(chunk), 1)

            gen_tokens = outputs[:, prompt_len:]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
            for raw in decoded:
                predictions.append(parse_prediction(raw))
                latencies_ms.append(per_item_ms)
    finally:
        tokenizer.padding_side = orig_padding_side

    return predictions, latencies_ms
