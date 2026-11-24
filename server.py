"""FastAPI backend serving TickRoute evaluation data and live LoRA ticket classification."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tickroute.modeling import (
    load_adapter_model,
    load_base_model,
    load_tokenizer,
    predict_single,
    select_device,
)

BASE_MODEL = os.environ.get("TICKROUTE_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = os.environ.get("TICKROUTE_ADAPTER_DIR", "")
BUNDLE_PATH = Path(os.environ.get("TICKROUTE_BUNDLE_PATH", "web/public/data/dashboard_bundle.json"))

app = FastAPI(title="TickRoute API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: dict[str, Any] = {}


def _resolve_best_adapter_ref() -> str:
    if ADAPTER_DIR:
        return ADAPTER_DIR
    ablation_file = Path("outputs/metrics/ablation_val.json")
    if ablation_file.exists():
        ablation = json.loads(ablation_file.read_text(encoding="utf-8"))
        best_dir = Path(ablation["best_adapter_dir"])
        if best_dir.exists():
            return str(best_dir)
    fallback = Path("outputs/adapters/lora_r16")
    return str(fallback)


def _adapter_is_ready(ref: str) -> bool:
    return Path(ref).exists() or ("/" in ref and not ref.startswith("."))


def _get_models() -> dict[str, Any]:
    if "lora_model" not in _STATE:
        device = select_device(os.environ.get("TICKROUTE_DEVICE", "auto"))
        adapter_ref = _resolve_best_adapter_ref()
        if not _adapter_is_ready(adapter_ref):
            raise HTTPException(status_code=503, detail=f"Trained adapter not found at {adapter_ref}")
        lora_model, tokenizer = load_adapter_model(BASE_MODEL, adapter_ref, device=device)
        base_model = load_base_model(BASE_MODEL, device=device)
        base_model.eval()
        _STATE["device"] = device
        _STATE["tokenizer"] = tokenizer
        _STATE["lora_model"] = lora_model
        _STATE["base_model"] = base_model
    return _STATE


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=4000)
    compare_baseline: bool = True


@app.get("/api/health")
def health() -> dict[str, Any]:
    adapter_ref = _resolve_best_adapter_ref()
    return {
        "status": "ok",
        "base_model": BASE_MODEL,
        "adapter_dir": adapter_ref,
        "adapter_ready": _adapter_is_ready(adapter_ref),
    }


@app.get("/api/bundle")
def get_bundle() -> dict[str, Any]:
    if not BUNDLE_PATH.exists():
        raise HTTPException(status_code=404, detail="Dashboard bundle not generated yet.")
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


@app.post("/api/classify")
def classify(req: ClassifyRequest) -> dict[str, Any]:
    state = _get_models()
    device = state["device"]
    tokenizer = state["tokenizer"]

    lora_pred, lora_ms = predict_single(
        state["lora_model"],
        tokenizer,
        req.text,
        device=device,
        mode="sft",
    )
    resp: dict[str, Any] = {
        "lora": {
            "mode": "lora",
            "category": lora_pred.category,
            "priority": lora_pred.priority,
            "parse_ok": lora_pred.parse_ok,
            "strict_json_ok": lora_pred.strict_json_ok,
            "error_reason": lora_pred.error_reason,
            "raw_output": lora_pred.raw_output,
            "latency_ms": round(lora_ms, 2),
            "device": str(device),
        }
    }

    if req.compare_baseline:
        base_pred, base_ms = predict_single(
            state["base_model"],
            tokenizer,
            req.text,
            device=device,
            mode="baseline",
        )
        resp["baseline"] = {
            "mode": "baseline",
            "category": base_pred.category,
            "priority": base_pred.priority,
            "parse_ok": base_pred.parse_ok,
            "strict_json_ok": base_pred.strict_json_ok,
            "error_reason": base_pred.error_reason,
            "raw_output": base_pred.raw_output,
            "latency_ms": round(base_ms, 2),
            "device": str(device),
        }

    return resp


dist_dir = Path("web/dist")
if dist_dir.exists():
    app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="static")
