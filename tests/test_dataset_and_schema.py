"""Unit tests for TickRoute label schema, JSON parsing, and dataset integrity."""

from __future__ import annotations

import json
from pathlib import Path

from tickroute.data_prep import text_hash
from tickroute.schema import CATEGORIES, PRIORITIES, format_target_json, parse_prediction


def test_parse_prediction_strict_and_fallback() -> None:
    strict = parse_prediction('{"category":"network","priority":"high"}')
    assert strict.parse_ok is True
    assert strict.strict_json_ok is True
    assert strict.category == "network"
    assert strict.priority == "high"

    fenced = parse_prediction('```json\n{"category": "email", "priority": "critical"}\n```')
    assert fenced.parse_ok is True
    assert fenced.strict_json_ok is False
    assert fenced.category == "email"
    assert fenced.priority == "critical"

    bad_cat = parse_prediction('{"category":"billing","priority":"low"}')
    assert bad_cat.parse_ok is False
    assert bad_cat.error_reason == "invalid_category:billing"

    malformed = parse_prediction("I think this is a network ticket with high priority.")
    assert malformed.parse_ok is False
    assert malformed.error_reason == "invalid_json"


