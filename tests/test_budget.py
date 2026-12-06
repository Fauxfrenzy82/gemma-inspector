import pytest
from app.services import storage
from app.services.storage import ensure_budget, StorageError


class FakeDB:
    pass


def test_budget_rejects_overflow(monkeypatch):
    monkeypatch.setattr(storage.settings, "storage_budget_bytes", 100)
    monkeypatch.setattr(storage, "database_bytes", lambda _db: 80)
    with pytest.raises(StorageError):
        ensure_budget(FakeDB(), incoming_bytes=21)


def test_budget_accepts_within_limit(monkeypatch):
    monkeypatch.setattr(storage.settings, "storage_budget_bytes", 100)
    monkeypatch.setattr(storage, "database_bytes", lambda _db: 80)
    ensure_budget(FakeDB(), incoming_bytes=20)
