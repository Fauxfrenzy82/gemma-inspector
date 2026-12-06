"""Start the API and launch a one-time initial research ingestion on an empty database."""
from __future__ import annotations

import os
import subprocess
import sys

from sqlalchemy import select

from app.db import SessionLocal, init_db
from app.models import IngestionRun


def main() -> None:
    init_db()
    enabled = os.getenv("AUTO_INGEST_ON_EMPTY", "true").lower() in {"1", "true", "yes"}
    if not enabled:
        print("AUTO_INGEST_ON_EMPTY disabled; skipping bootstrap collector.", flush=True)
        return

    with SessionLocal() as db:
        latest = db.scalar(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1)
        )

    if latest is not None:
        print(
            f"Existing ingestion history found (run={latest.id}, status={latest.status}); "
            "not launching another bootstrap run.",
            flush=True,
        )
        return

    print("Empty research registry detected; starting initial ingestion in background.", flush=True)
    subprocess.Popen(
        [sys.executable, "worker.py", "--trigger", "bootstrap"],
        close_fds=True,
    )


if __name__ == "__main__":
    main()
