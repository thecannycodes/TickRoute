"""Evaluation, CPU/GPU latency benchmarking, and error extraction for TickRoute."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tickroute.metrics import count_parameters, evaluate_predictions
from tickroute.modeling import (
    load_adapter_model,
    load_base_model,
    load_tokenizer,
    predict_batch,
    predict_single,
    select_device,
    set_seed,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def benchmark_single_ticket_latency(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    mode: str,
    n_samples: int = 25,
) -> dict[str, float]:
    """Measure real single-ticket inference latency (warmed up) on a target device."""
    sample_texts = [r["text"] for r in records[:n_samples]]
    # Warm up kernels on the first ticket.
    if sample_texts:
        predict_single(model, tokenizer, sample_texts[0], device=device, mode=mode)

    latencies = []
    for text in sample_texts:
        _, ms = predict_single(model, tokenizer, text, device=device, mode=mode)
        latencies.append(ms)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "n_samples": len(sample_texts),
        "device": str(device),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


