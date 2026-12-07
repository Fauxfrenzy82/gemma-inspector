from datetime import datetime, timezone
from sqlalchemy.orm import Session
from app.models import IngestionRun
from app.collectors.huggingface import HuggingFaceCollector
from app.collectors.webdocs import WebDocsCollector
from app.collectors.arxiv import ArxivCollector
from app.collectors.github import GitHubCollector
from app.services.storage import database_bytes


def run_ingestion(db: Session, trigger: str = "manual") -> IngestionRun:
    bytes_before = database_bytes(db)
    run = IngestionRun(trigger=trigger, status="running")
    run.errors = []  # transient collector accumulator; persisted as JSON below
    db.add(run)
    db.commit()
    db.refresh(run)
    for collector in (WebDocsCollector(), HuggingFaceCollector(), GitHubCollector(), ArxivCollector()):
        try:
            collector.ingest(db, run)
        except Exception as exc:
            run.errors.append(f"{collector.__class__.__name__}: {type(exc).__name__}: {exc}")
    run.finished_at = datetime.now(timezone.utc)
    run.status = "completed_with_errors" if run.errors else "completed"
    run.errors_json = __import__("json").dumps(run.errors, ensure_ascii=False)
    bytes_after = database_bytes(db)
    run.bytes_added = max(0, bytes_after - bytes_before)
    run.summary = (f"models={run.models_seen}; files={run.files_seen}; documents={run.documents_seen}; "
                   f"bytes_added={run.bytes_added}; database_bytes={bytes_after}")
    db.commit()
    db.refresh(run)
    return run
