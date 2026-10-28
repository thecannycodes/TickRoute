"""Evaluation metrics, confusion matrices, and parameter accounting for TickRoute."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from tickroute.schema import CATEGORIES, PRIORITIES, ParsedPrediction


def _per_class_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict[str, dict[str, float | int]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    report: dict[str, dict[str, float | int]] = {}
    for idx, label in enumerate(labels):
        report[label] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(support[idx]),
        }
    return report


def evaluate_predictions(
    gold_records: Sequence[dict[str, Any]],
    parsed_preds: Sequence[ParsedPrediction],
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute primary and secondary metrics, treating parse failures as errors.

    When a prediction fails JSON parsing or emits an invalid label, it is mapped
    to a sentinel error token ("__parse_error__") so accuracy and macro-F1 over
    the full dataset strictly penalize parse failures.
    """
    if len(gold_records) != len(parsed_preds):
        raise ValueError(f"Mismatched lengths: {len(gold_records)} vs {len(parsed_preds)}")

    n = len(gold_records)
    y_true_cat = [r["category"] for r in gold_records]
    y_true_pri = [r["priority"] for r in gold_records]

    parse_ok_count = sum(1 for p in parsed_preds if p.parse_ok)
    strict_json_count = sum(1 for p in parsed_preds if p.strict_json_ok)

    y_pred_cat = [p.category if (p.parse_ok and p.category is not None) else "__parse_error__" for p in parsed_preds]
    y_pred_pri = [p.priority if (p.parse_ok and p.priority is not None) else "__parse_error__" for p in parsed_preds]

    cat_acc = float(accuracy_score(y_true_cat, y_pred_cat))
    cat_macro_f1 = float(f1_score(y_true_cat, y_pred_cat, labels=list(CATEGORIES), average="macro", zero_division=0))

    pri_acc = float(accuracy_score(y_true_pri, y_pred_pri))
    pri_macro_f1 = float(f1_score(y_true_pri, y_pred_pri, labels=list(PRIORITIES), average="macro", zero_division=0))

    joint_exact = sum(
        1
        for tc, tp, pc, pp in zip(y_true_cat, y_true_pri, y_pred_cat, y_pred_pri)
        if tc == pc and tp == pp
    ) / max(n, 1)

    cat_cm = confusion_matrix(y_true_cat, y_pred_cat, labels=list(CATEGORIES)).tolist()
    pri_cm = confusion_matrix(y_true_pri, y_pred_pri, labels=list(PRIORITIES)).tolist()

    parse_error_reasons: dict[str, int] = {}
    for p in parsed_preds:
        if not p.parse_ok:
            key = p.error_reason or "unknown"
            parse_error_reasons[key] = parse_error_reasons.get(key, 0) + 1

    latency_summary: dict[str, float] = {}
    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        latency_summary = {
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    return {
        "num_examples": n,
        "parse_success_count": parse_ok_count,
        "parse_success_rate": round(parse_ok_count / max(n, 1), 4),
        "strict_json_rate": round(strict_json_count / max(n, 1), 4),
        "parse_error_reasons": parse_error_reasons,
        "category_accuracy": round(cat_acc, 4),
        "category_macro_f1": round(cat_macro_f1, 4),
        "priority_accuracy": round(pri_acc, 4),
        "priority_macro_f1": round(pri_macro_f1, 4),
        "joint_exact_accuracy": round(float(joint_exact), 4),
        "category_per_class": _per_class_report(y_true_cat, y_pred_cat, CATEGORIES),
        "priority_per_class": _per_class_report(y_true_pri, y_pred_pri, PRIORITIES),
        "category_confusion_matrix": {"labels": list(CATEGORIES), "matrix": cat_cm},
        "priority_confusion_matrix": {"labels": list(PRIORITIES), "matrix": pri_cm},
        "latency": latency_summary,
    }


def count_parameters(model: Any) -> dict[str, Any]:
    """Return total, trainable, and trainable-percentage parameter counts."""
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        num = param.numel()
        total_params += num
        if param.requires_grad:
            trainable_params += num
    pct = (100.0 * trainable_params / total_params) if total_params else 0.0
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(float(pct), 4),
    }
