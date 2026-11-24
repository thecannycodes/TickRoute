"""API smoke tests for TickRoute FastAPI server."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import server


def test_health_endpoint() -> None:
    client = TestClient(server.app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "base_model" in body
    assert "adapter_ready" in body


def test_classify_rejects_short_text() -> None:
    client = TestClient(server.app)
    res = client.post("/api/classify", json={"text": "hi"})
    assert res.status_code == 422


def test_bundle_endpoint_reads_json(tmp_path: Path) -> None:
    sample = tmp_path / "bundle.json"
    sample.write_text(json.dumps({"ok": True}), encoding="utf-8")
    orig = server.BUNDLE_PATH
    server.BUNDLE_PATH = sample
    try:
        client = TestClient(server.app)
        res = client.get("/api/bundle")
        assert res.status_code == 200
        assert res.json() == {"ok": True}
    finally:
        server.BUNDLE_PATH = orig
