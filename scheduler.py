"""Run initial ingestion and refresh the research registry every 24 hours."""
from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.db import SessionLocal, init_db
from app.models import IngestionRun
from app.collectors.runner import run_ingestion

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
CHECK_SECONDS = int(os.getenv("INGEST_CHECK_SECONDS", "3600"))
INTERVAL_HOURS = int(os.getenv("INGEST_INTERVAL_HOURS", "24"))
STALE_RUNNING_MINUTES = int(os.getenv("INGEST_STALE_RUNNING_MINUTES", "1"))
ERROR_RETRY_HOURS = int(os.getenv("INGEST_ERROR_RETRY_HOURS", "6"))


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def rate_limit_retry_due(errors_json: str | None, now: datetime) -> bool | None:
    """Return whether a recorded GitHub quota reset has passed; None means no reset marker."""
    match = re.search(r"reset_epoch=(\\d+)", errors_json or "")
    if not match:
        return None
    retry_at = datetime.fromtimestamp(int(match.group(1)) + 60, timezone.utc)
    return now >= retry_at


def due_to_run() -> tuple[bool, str]:
    now = datetime.now(timezone.utc)
    stale_cutoff = now - timedelta(minutes=STALE_RUNNING_MINUTES)
    with SessionLocal() as db:
        stale_runs = db.scalars(
            select(IngestionRun).where(
                IngestionRun.status == "running",
                IngestionRun.started_at < stale_cutoff,
            )
        ).all()
        for stale in stale_runs:
            stale.status = "interrupted"
            stale.finished_at = now
            stale.summary = (stale.summary + " | interrupted by process restart").strip(" |")
        if stale_runs:
            db.commit()

        latest = db.scalar(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1))
        if latest is None:
            return True, "bootstrap"
        started = as_utc(latest.started_at)
        age = now - started
        if latest.status == "running":
            return False, "already-running"

        force_once = os.getenv("INGEST_FORCE_ONCE", "false").lower() in {"1", "true", "yes"}
        if force_once:
            force_after_raw = os.getenv("INGEST_FORCE_AFTER")
            forced_query = select(IngestionRun.id).where(IngestionRun.trigger == "forced-refresh")
            if force_after_raw:
                try:
                    force_after = datetime.fromisoformat(force_after_raw.replace("Z", "+00:00"))
                    forced_query = forced_query.where(IngestionRun.started_at >= as_utc(force_after))
                except ValueError:
                    force_after_raw = None
            already_forced = db.scalar(forced_query.limit(1))
            if already_forced is None:
                return True, "forced-refresh"

        if latest.status == "interrupted":
            return True, "stale-recovery"
        if latest.status == "completed_with_errors":
            quota_due = rate_limit_retry_due(latest.errors_json, now)
            if quota_due is False:
                return False, "rate-limited"
            if quota_due is True:
                return True, "rate-limit-recovery"
        interval = ERROR_RETRY_HOURS if latest.status == "completed_with_errors" else INTERVAL_HOURS
        if age >= timedelta(hours=interval):
            return True, "scheduled"
        return False, "fresh"


def main() -> None:
    init_db()
    logging.info("Research scheduler online; interval=%sh check=%ss", INTERVAL_HOURS, CHECK_SECONDS)
    while True:
        sleep_seconds = CHECK_SECONDS
        try:
            due, trigger = due_to_run()
            if due:
                logging.info("Starting ingestion trigger=%s", trigger)
                with SessionLocal() as db:
                    run = run_ingestion(db, trigger=trigger)
                    logging.info("Ingestion run=%s status=%s summary=%s", run.id, run.status, run.summary)
                    if run.errors_json and run.errors_json != "[]":
                        logging.warning("Ingestion errors: %s", run.errors_json[:12000])
            elif trigger == "already-running":
                # A run left by a previous container may have been killed during a deploy.
                # Recheck shortly rather than waiting the full idle polling interval.
                sleep_seconds = max(60, STALE_RUNNING_MINUTES * 60 + 10)
        except Exception:
            logging.exception("Scheduler cycle failed")
        time.sleep(sleep_seconds)


if __name__ == "__main__":
    main()
