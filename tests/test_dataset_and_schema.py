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


def test_format_target_json_roundtrip() -> None:
    s = format_target_json("access_and_accounts", "medium")
    parsed = parse_prediction(s)
    assert parsed.parse_ok is True
    assert parsed.strict_json_ok is True
    assert parsed.category == "access_and_accounts"
    assert parsed.priority == "medium"


def test_processed_splits_no_leakage() -> None:
    data_dir = Path("data/processed")
    split_hashes: dict[str, set[str]] = {}
    seen_ids: set[str] = set()

    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.jsonl"
        assert path.exists(), f"Missing split: {path}"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) > 0
        hashes: set[str] = set()
        cats: set[str] = set()
        pris: set[str] = set()
        for row in rows:
            assert row["id"] not in seen_ids
            seen_ids.add(row["id"])
            assert row["category"] in CATEGORIES
            assert row["priority"] in PRIORITIES
            assert isinstance(row["text"], str) and len(row["text"]) >= 20
            hashes.add(text_hash(row["text"]))
            cats.add(row["category"])
            pris.add(row["priority"])
        assert cats == set(CATEGORIES)
        assert pris == set(PRIORITIES)
        split_hashes[split] = hashes

    assert len(split_hashes["train"] & split_hashes["val"]) == 0
    assert len(split_hashes["train"] & split_hashes["test"]) == 0
    assert len(split_hashes["val"] & split_hashes["test"]) == 0
