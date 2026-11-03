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


def evaluate_adapter(
    base_model_name: str,
    adapter_dir: Path,
    input_path: Path,
    out_dir: Path,
    split_name: str,
    tag: str,
    device_arg: str = "auto",
    batch_size: int = 16,
    benchmark_cpu: bool = False,
    latency_samples: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    device = select_device(device_arg)
    records = load_jsonl(input_path)

    print(f"Evaluating {tag} ({adapter_dir}) on {len(records)} '{split_name}' tickets [device={device}]...")
    model, tokenizer = load_adapter_model(base_model_name, str(adapter_dir), device=device)
    param_stats = count_parameters(model)

    # Read adapter rank if available so param accounting reflects trainable LoRA params.
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if adapter_cfg_path.exists():
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        lora_r = adapter_cfg.get("r")
        lora_alpha = adapter_cfg.get("lora_alpha")
        # PeftModel.from_pretrained defaults is_trainable=False unless explicitly set;
        # compute exact trainable LoRA parameter count from lora_ weights.
        lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
        param_stats["trainable_params"] = int(lora_params)
        param_stats["trainable_pct"] = round(100.0 * lora_params / max(param_stats["total_params"], 1), 4)
    else:
        lora_r = None
        lora_alpha = None

    texts = [r["text"] for r in records]
    preds, batch_latencies = predict_batch(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        device=device,
        mode="sft",
        batch_size=batch_size,
        max_new_tokens=48,
    )

    metrics = evaluate_predictions(records, preds, latencies_ms=batch_latencies)
    metrics["tag"] = tag
    metrics["base_model"] = base_model_name
    metrics["adapter_dir"] = str(adapter_dir)
    metrics["lora_r"] = lora_r
    metrics["lora_alpha"] = lora_alpha
    metrics["split"] = split_name
    metrics["device"] = str(device)
    metrics["params"] = param_stats

    # Single-ticket latency on primary accelerator / device.
    metrics["single_ticket_latency_gpu"] = benchmark_single_ticket_latency(
        model, tokenizer, records, device=device, mode="sft", n_samples=latency_samples
    )

    if benchmark_cpu and device.type != "cpu":
        cpu_device = torch.device("cpu")
        cpu_model, cpu_tok = load_adapter_model(
            base_model_name, str(adapter_dir), device=cpu_device, dtype=torch.float32
        )
        metrics["single_ticket_latency_cpu"] = benchmark_single_ticket_latency(
            cpu_model, cpu_tok, records, device=cpu_device, mode="sft", n_samples=min(latency_samples, 15)
        )
        del cpu_model

    pred_dir = out_dir / "predictions"
    metric_dir = out_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{tag}_{split_name}.jsonl"
    errors = []
    with pred_path.open("w", encoding="utf-8") as f:
        for rec, pred, lat in zip(records, preds, batch_latencies):
            row = {
                "id": rec["id"],
                "text": rec["text"],
                "source": rec.get("source"),
                "gold_category": rec["category"],
                "gold_priority": rec["priority"],
                "pred_category": pred.category,
                "pred_priority": pred.priority,
                "parse_ok": pred.parse_ok,
                "strict_json_ok": pred.strict_json_ok,
                "error_reason": pred.error_reason,
                "raw_output": pred.raw_output,
                "latency_ms": round(lat, 2),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (not pred.parse_ok) or (pred.category != rec["category"]) or (pred.priority != rec["priority"]):
                errors.append(row)

    metric_path = metric_dir / f"{tag}_{split_name}.json"
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    err_path = metric_dir / f"errors_{tag}_{split_name}.json"
    err_path.write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[{tag} | {split_name}] cat_acc={metrics['category_accuracy']:.4f}, "
        f"cat_f1={metrics['category_macro_f1']:.4f}, pri_acc={metrics['priority_accuracy']:.4f}, "
        f"pri_f1={metrics['priority_macro_f1']:.4f}, parse={metrics['parse_success_rate']:.4f}"
    )
    return metrics


def benchmark_baseline_latencies(
    base_model_name: str,
    records: list[dict[str, Any]],
    device_arg: str = "auto",
    benchmark_cpu: bool = True,
    latency_samples: int = 25,
) -> dict[str, Any]:
    """Measure single-ticket prompted baseline latency on GPU (MPS/CUDA) and CPU."""
    results: dict[str, Any] = {}
    device = select_device(device_arg)
    tok = load_tokenizer(base_model_name)
    model = load_base_model(base_model_name, device=device)
    model.eval()
    results["gpu"] = benchmark_single_ticket_latency(
        model, tok, records, device=device, mode="baseline", n_samples=latency_samples
    )
    del model

    if benchmark_cpu and device.type != "cpu":
        cpu_device = torch.device("cpu")
        cpu_model = load_base_model(base_model_name, device=cpu_device, dtype=torch.float32)
        cpu_model.eval()
        results["cpu"] = benchmark_single_ticket_latency(
            cpu_model, tok, records, device=cpu_device, mode="baseline", n_samples=min(latency_samples, 15)
        )
        del cpu_model
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TickRoute LoRA adapters.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--benchmark-cpu", action="store_true")
    parser.add_argument("--latency-samples", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tag = args.tag or args.adapter.name
    input_path = args.input or Path(f"data/processed/{args.split}.jsonl")
    evaluate_adapter(
        base_model_name=args.base_model,
        adapter_dir=args.adapter,
        input_path=input_path,
        out_dir=args.out_dir,
        split_name=args.split,
        tag=tag,
        device_arg=args.device,
        batch_size=args.batch_size,
        benchmark_cpu=args.benchmark_cpu,
        latency_samples=args.latency_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
