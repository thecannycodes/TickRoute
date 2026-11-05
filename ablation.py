"""Orchestrate LoRA rank ablation (r = 4, 8, 16, 32) on validation set."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch

from evaluate import evaluate_adapter
from train import train_lora


def run_ablation(
    config_path: Path = Path("configs/lora_default.json"),
    ranks: list[int] | None = None,
    train_path: Path = Path("data/processed/train.jsonl"),
    val_path: Path = Path("data/processed/val.jsonl"),
    out_dir: Path = Path("outputs"),
    device: str = "auto",
    skip_existing: bool = False,
) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    base_model = cfg["base_model"]
    rank_list = ranks or list(cfg.get("ablation_ranks", [4, 8, 16, 32]))

    results: list[dict[str, Any]] = []
    for r in rank_list:
        run_name = f"lora_r{r}"
        train_metric_file = out_dir / "metrics" / f"train_{run_name}.json"
        val_metric_file = out_dir / "metrics" / f"{run_name}_val.json"
        adapter_dir = out_dir / "adapters" / run_name

        if skip_existing and train_metric_file.exists() and val_metric_file.exists() and adapter_dir.exists():
            print(f"\n================ ABLATION: Reusing existing LoRA rank r={r} ================")
            train_summary = json.loads(train_metric_file.read_text(encoding="utf-8"))
            val_metrics = json.loads(val_metric_file.read_text(encoding="utf-8"))
        else:
            print(f"\n================ ABLATION: LoRA rank r={r} ================")
            train_summary = train_lora(
                config_path=config_path,
                rank=r,
                lora_alpha=2 * r,
                train_path=train_path,
                val_path=val_path,
                out_dir=out_dir,
                device_arg=device,
            )
            val_metrics = evaluate_adapter(
                base_model_name=base_model,
                adapter_dir=Path(train_summary["adapter_dir"]),
                input_path=val_path,
                out_dir=out_dir,
                split_name="val",
                tag=run_name,
                device_arg=device,
                batch_size=16,
                benchmark_cpu=False,
                latency_samples=15,
                seed=int(cfg.get("seed", 42)),
            )

        combined_macro_f1 = round(
            0.5 * (val_metrics["category_macro_f1"] + val_metrics["priority_macro_f1"]),
            4,
        )
        results.append(
            {
                "rank": r,
                "lora_alpha": 2 * r,
                "total_params": train_summary["params"]["total_params"],
                "trainable_params": train_summary["params"]["trainable_params"],
                "trainable_pct": train_summary["params"]["trainable_pct"],
                "train_seconds": train_summary["train_seconds"],
                "best_val_loss": train_summary["best_val_loss"],
                "val_category_accuracy": val_metrics["category_accuracy"],
                "val_category_macro_f1": val_metrics["category_macro_f1"],
                "val_priority_accuracy": val_metrics["priority_accuracy"],
                "val_priority_macro_f1": val_metrics["priority_macro_f1"],
                "val_joint_exact_accuracy": val_metrics["joint_exact_accuracy"],
                "val_combined_macro_f1": combined_macro_f1,
                "val_parse_success_rate": val_metrics["parse_success_rate"],
                "adapter_dir": train_summary["adapter_dir"],
            }
        )
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    best_entry = max(
        results,
        key=lambda x: (x["val_combined_macro_f1"], x["val_category_macro_f1"], -x["trainable_params"]),
    )
    summary = {
        "base_model": base_model,
        "selection_metric": "val_combined_macro_f1",
        "best_rank": best_entry["rank"],
        "best_adapter_dir": best_entry["adapter_dir"],
        "runs": results,
    }
    metric_dir = out_dir / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    ablation_path = metric_dir / "ablation_val.json"
    ablation_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAblation complete. Best validation rank: r={best_entry['rank']} -> {ablation_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoRA rank ablation (r = 4, 8, 16, 32).")
    parser.add_argument("--config", type=Path, default=Path("configs/lora_default.json"))
    parser.add_argument("--ranks", type=int, nargs="+", default=None)
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    summary = run_ablation(
        config_path=args.config,
        ranks=args.ranks,
        train_path=args.train_path,
        val_path=args.val_path,
        out_dir=args.out_dir,
        device=args.device,
        skip_existing=args.skip_existing,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
