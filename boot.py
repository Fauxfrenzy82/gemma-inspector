"""Start the API, ingestion scheduler and one-shot static research experiments."""
from __future__ import annotations

import os
import subprocess
import sys

from app.db import init_db


def enabled(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes"}


def main() -> None:
    init_db()
    if enabled("AUTO_INGEST_ON_EMPTY", "true"):
        print("Starting the persistent Gemma research scheduler.", flush=True)
        subprocess.Popen([sys.executable, "scheduler.py"], close_fds=True)
    else:
        print("AUTO_INGEST_ON_EMPTY disabled; ingestion scheduler not started.", flush=True)

    if enabled("AUTO_RUN_EXPERIMENTS", "false"):
        print("Starting one-shot CPU-only Gemma research experiments.", flush=True)
        subprocess.Popen(
            [sys.executable, "-m", "app.services.experiments"],
            close_fds=True,
        )


if __name__ == "__main__":
    main()
