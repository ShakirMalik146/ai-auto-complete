import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import main as gateway


@pytest.fixture()
def gw(monkeypatch):
    monkeypatch.setattr(gateway, "PROVIDER", "mock")
    monkeypatch.setattr(gateway, "RAG_ENABLED", False)
    monkeypatch.setattr(gateway, "log_event", lambda event: None)
    gateway._cache.clear()
    return gateway


@pytest.fixture()
def client(gw):
    from fastapi.testclient import TestClient

    return TestClient(gateway.app)