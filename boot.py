"""Start the API container's persistent research scheduler."""
from __future__ import annotations

import os
import subprocess
import sys

from app.db import init_db


def main() -> None:
    init_db()
    enabled = os.getenv("AUTO_INGEST_ON_EMPTY", "true").lower() in {"1", "true", "yes"}
    if not enabled:
        print("AUTO_INGEST_ON_EMPTY disabled; scheduler not started.", flush=True)
        return
    print("Starting the persistent Gemma research scheduler.", flush=True)
    subprocess.Popen([sys.executable, "scheduler.py"], close_fds=True)


if __name__ == "__main__":
    main()
