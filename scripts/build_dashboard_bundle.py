"""Generate reports/figures/*.png and web/public/data/dashboard_bundle.json from evaluation artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tickroute.plotting import (
    plot_ablation_curve,
    plot_banner,
    plot_error_breakdown,
    plot_flat_confusion_matrix,
    plot_model_comparison,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_bundle(
    data_dir: Path = Path("data/processed"),
    outputs_dir: Path = Path("outputs"),
    figures_dir: Path = Path("reports/figures"),
    web_data_path: Path = Path("web/public/data/dashboard_bundle.json"),
) -> dict[str, Any]:
    dataset_stats = json.loads((data_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    ablation = json.loads((outputs_dir / "metrics" / "ablation_val.json").read_text(encoding="utf-8"))
    best_rank = int(ablation["best_rank"])

    baseline_test = json.loads((outputs_dir / "metrics" / "baseline_test.json").read_text(encoding="utf-8"))
    baseline_test["tag"] = "baseline"
    baseline_test["label"] = "Base model, prompted"

    lora_r16_test = json.loads((outputs_dir / "metrics" / "lora_r16_test.json").read_text(encoding="utf-8"))
    lora_r16_test["tag"] = "lora_r16"
    lora_r16_test["label"] = (
        "LoRA fine-tuned (r=16, Best Rank)" if best_rank == 16 else "LoRA fine-tuned (r=16)"
    )

    comparison = [baseline_test]
    r8_test_file = outputs_dir / "metrics" / "lora_r8_test.json"
    if best_rank == 16 and r8_test_file.exists():
        r8_test = json.loads(r8_test_file.read_text(encoding="utf-8"))
        r8_test["tag"] = "lora_r8"
        r8_test["label"] = "LoRA compact (r=8)"
        comparison.append(r8_test)

    comparison.append(lora_r16_test)
    best_tag = f"lora_r{best_rank}"
    best_test_file = outputs_dir / "metrics" / f"{best_tag}_test.json"
    if best_rank != 16 and best_test_file.exists():
        best_test = json.loads(best_test_file.read_text(encoding="utf-8"))
        best_test["tag"] = best_tag
        best_test["label"] = f"Best LoRA rank (r={best_rank})"
        comparison.append(best_test)

    error_analysis = json.loads((outputs_dir / "metrics" / "error_analysis_20.json").read_text(encoding="utf-8"))

    # Generate all flat dark-theme figures.
    best_report = comparison[-1]
    plot_banner(figures_dir / "banner.png")
    plot_model_comparison(comparison, figures_dir / "comparison_test.png")
    plot_ablation_curve(ablation, figures_dir / "ablation_ranks.png")
    plot_flat_confusion_matrix(
        best_report["category_confusion_matrix"]["labels"],
        best_report["category_confusion_matrix"]["matrix"],
        f"Test Category Confusion Matrix — {best_report['label']}",
        figures_dir / "confusion_category.png",
    )
    plot_flat_confusion_matrix(
        best_report["priority_confusion_matrix"]["labels"],
        best_report["priority_confusion_matrix"]["matrix"],
        f"Test Priority Confusion Matrix — {best_report['label']}",
        figures_dir / "confusion_priority.png",
    )
    plot_error_breakdown(error_analysis["cause_counts"], figures_dir / "error_breakdown.png")

    # Build diverse held-out preset samples for interactive dashboard mode.
    base_preds = {r["id"]: r for r in _load_jsonl(outputs_dir / "predictions" / "baseline_test.jsonl")}
    lora_preds = {r["id"]: r for r in _load_jsonl(outputs_dir / "predictions" / f"{best_tag}_test.jsonl")}
    test_records = _load_jsonl(data_dir / "test.jsonl")

    chosen_samples: list[dict[str, Any]] = []
    seen_cats: set[str] = set()
    for rec in test_records:
        tid = rec["id"]
        bp = base_preds.get(tid, {})
        lp = lora_preds.get(tid, {})
        # Pick clean examples covering all categories where LoRA improved or showcases realistic routing.
        cat = rec["category"]
        if cat not in seen_cats or (len(chosen_samples) < 12 and bp.get("pred_category") != cat and lp.get("pred_category") == cat):
            seen_cats.add(cat)
            chosen_samples.append(
                {
                    "id": tid,
                    "text": rec["text"],
                    "gold_category": cat,
                    "gold_priority": rec["priority"],
                    "baseline_pred_category": bp.get("pred_category"),
                    "baseline_pred_priority": bp.get("pred_priority"),
                    "baseline_raw": bp.get("raw_output", ""),
                    "baseline_latency_ms": bp.get("latency_ms", 0),
                    "lora_pred_category": lp.get("pred_category"),
                    "lora_pred_priority": lp.get("pred_priority"),
                    "lora_raw": lp.get("raw_output", ""),
                    "lora_latency_ms": lp.get("latency_ms", 0),
                }
            )
        if len(chosen_samples) >= 12 and len(seen_cats) == 6:
            break

    bundle = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_model": ablation["base_model"],
        "dataset_stats": dataset_stats,
        "comparison": comparison,
        "ablation": ablation,
        "error_analysis": error_analysis,
        "sample_tickets": chosen_samples,
    }

    web_data_path.parent.mkdir(parents=True, exist_ok=True)
    web_data_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Built dashboard bundle at {web_data_path} and 5 flat dark-theme figures in {figures_dir}")
    return bundle


if __name__ == "__main__":
    build_bundle()
