"""Unit tests for evaluation metrics, parameter counting, and flat dark-theme plotting."""

from __future__ import annotations

from pathlib import Path
import tempfile

from tickroute.metrics import evaluate_predictions
from tickroute.plotting import plot_flat_confusion_matrix, plot_model_comparison
from tickroute.schema import ParsedPrediction


