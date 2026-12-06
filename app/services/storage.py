from sqlalchemy import text
from sqlalchemy.orm import Session
from app.config import settings


def database_bytes(db: Session) -> int:
    if db.bind and db.bind.dialect.name == "postgresql":
        return int(db.execute(text("SELECT pg_database_size(current_database())")).scalar_one())
    # SQLite: use page_count * page_size; in-memory DBs may report zero.
    try:
        pages = int(db.execute(text("PRAGMA page_count")).scalar_one())
        size = int(db.execute(text("PRAGMA page_size")).scalar_one())
        return pages * size
    except Exception:
        return 0


def ensure_budget(db: Session, incoming_bytes: int = 0) -> None:
    used = database_bytes(db)
    if used + incoming_bytes > settings.storage_budget_bytes:
        raise StorageError(
            f"Storage budget reached: used={used:,} bytes, incoming={incoming_bytes:,}, "
            f"budget={settings.storage_budget_bytes:,}."
        )


class StorageError(RuntimeError):
    pass
