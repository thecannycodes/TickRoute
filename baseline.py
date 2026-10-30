"""Prompted few-shot baseline evaluation for TickRoute (zero training)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tickroute.metrics import count_parameters, evaluate_predictions
from tickroute.modeling import load_base_model, load_tokenizer, predict_batch, predict_single, select_device, set_seed
import numpy as np
import torch


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


