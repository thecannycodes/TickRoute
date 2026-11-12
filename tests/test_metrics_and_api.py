"""Unit tests for evaluation metrics, parameter counting, and flat dark-theme plotting."""

from __future__ import annotations

from pathlib import Path
import tempfile

from tickroute.metrics import evaluate_predictions
from tickroute.plotting import plot_flat_confusion_matrix, plot_model_comparison
from tickroute.schema import ParsedPrediction


def test_evaluate_predictions_penalizes_parse_failures() -> None:
    gold = [
        {"category": "network", "priority": "high"},
        {"category": "email", "priority": "critical"},
        {"category": "software", "priority": "low"},
    ]
    preds = [
        ParsedPrediction(True, True, "network", "high", None, '{"category":"network","priority":"high"}'),
        ParsedPrediction(False, False, None, None, "invalid_json", "not json"),
        ParsedPrediction(True, True, "software", "low", None, '{"category":"software","priority":"low"}'),
    ]
    m = evaluate_predictions(gold, preds, latencies_ms=[10.0, 20.0, 30.0])
    assert m["num_examples"] == 3
    assert m["parse_success_count"] == 2
    assert abs(m["parse_success_rate"] - 0.6667) < 1e-3
    assert abs(m["category_accuracy"] - 0.6667) < 1e-3
    assert m["parse_error_reasons"] == {"invalid_json": 1}
    assert m["latency"]["mean_ms"] == 20.0


def test_flat_plotting_outputs_png() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        plot_model_comparison(
            [
                {"label": "Baseline", "category_macro_f1": 0.34, "priority_macro_f1": 0.27, "parse_success_rate": 0.90},
                {"label": "LoRA r=16", "category_macro_f1": 0.85, "priority_macro_f1": 0.78, "parse_success_rate": 1.00},
            ],
            out_dir / "cmp.png",
        )
        plot_flat_confusion_matrix(
            ["a", "b"],
            [[10, 2], [1, 12]],
            "Test CM",
            out_dir / "cm.png",
        )
        assert (out_dir / "cmp.png").stat().st_size > 5000
        assert (out_dir / "cm.png").stat().st_size > 5000
