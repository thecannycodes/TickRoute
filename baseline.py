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


def run_baseline(
    model_name: str,
    input_path: Path,
    out_dir: Path,
    split_name: str,
    device_arg: str = "auto",
    batch_size: int = 8,
    limit: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    device = select_device(device_arg)
    records = load_jsonl(input_path)
    if limit is not None:
        records = records[:limit]

    print(f"Running prompted baseline ({model_name}) on {len(records)} '{split_name}' tickets [device={device}]...")
    tokenizer = load_tokenizer(model_name)
    model = load_base_model(model_name, device=device)
    model.eval()
    param_stats = count_parameters(model)

    texts = [r["text"] for r in records]
    preds, latencies_ms = predict_batch(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        device=device,
        mode="baseline",
        batch_size=batch_size,
        max_new_tokens=48,
    )

    metrics = evaluate_predictions(records, preds, latencies_ms=latencies_ms)
    metrics["model_name"] = f"Base model, prompted ({model_name})"
    metrics["base_model"] = model_name
    metrics["split"] = split_name
    metrics["device"] = str(device)
    metrics["params"] = param_stats

    # Single-ticket latency benchmark on GPU (MPS/CUDA) and CPU for apples-to-apples comparison.
    sample_texts = [r["text"] for r in records[:25]]
    if sample_texts:
        predict_single(model, tokenizer, sample_texts[0], device=device, mode="baseline")
    gpu_lats = [predict_single(model, tokenizer, t, device=device, mode="baseline")[1] for t in sample_texts]
    if gpu_lats:
        arr = np.asarray(gpu_lats, dtype=np.float64)
        metrics["single_ticket_latency_gpu"] = {
            "n_samples": len(sample_texts),
            "device": str(device),
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }
    if device.type != "cpu" and split_name == "test":
        cpu_dev = torch.device("cpu")
        cpu_model = load_base_model(model_name, device=cpu_dev, dtype=torch.float32)
        cpu_model.eval()
        cpu_samples = [r["text"] for r in records[:15]]
        if cpu_samples:
            predict_single(cpu_model, tokenizer, cpu_samples[0], device=cpu_dev, mode="baseline")
        cpu_lats = [predict_single(cpu_model, tokenizer, t, device=cpu_dev, mode="baseline")[1] for t in cpu_samples]
        if cpu_lats:
            arr_c = np.asarray(cpu_lats, dtype=np.float64)
            metrics["single_ticket_latency_cpu"] = {
                "n_samples": len(cpu_samples),
                "device": "cpu",
                "mean_ms": round(float(arr_c.mean()), 2),
                "median_ms": round(float(np.median(arr_c)), 2),
                "p95_ms": round(float(np.percentile(arr_c, 95)), 2),
            }
        del cpu_model

    pred_dir = out_dir / "predictions"
    metric_dir = out_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"baseline_{split_name}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for rec, pred, lat in zip(records, preds, latencies_ms):
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "text": rec["text"],
                        "gold_category": rec["category"],
                        "gold_priority": rec["priority"],
                        "pred_category": pred.category,
                        "pred_priority": pred.priority,
                        "parse_ok": pred.parse_ok,
                        "strict_json_ok": pred.strict_json_ok,
                        "error_reason": pred.error_reason,
                        "raw_output": pred.raw_output,
                        "latency_ms": round(lat, 2),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    metric_path = metric_dir / f"baseline_{split_name}.json"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved baseline metrics to {metric_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompted baseline on TickRoute tickets.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = args.input or Path(f"data/processed/{args.split}.jsonl")
    metrics = run_baseline(
        model_name=args.model,
        input_path=input_path,
        out_dir=args.out_dir,
        split_name=args.split,
        device_arg=args.device,
        batch_size=args.batch_size,
        limit=args.limit,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in metrics.items() if "matrix" not in k}, indent=2))


if __name__ == "__main__":
    main()
