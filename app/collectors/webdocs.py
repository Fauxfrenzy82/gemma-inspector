from __future__ import annotations
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.models import Source, ResearchDocument, utcnow
from app.collectors.common import html_to_text, sha256_text
from app.services.storage import ensure_budget

OFFICIAL_URLS = [
    "https://gemma.ai/models/",
    "https://gemma.ai/get-started/",
    "https://ai.google.dev/gemma/docs",
    "https://ai.google.dev/gemma/docs/core",
    "https://ai.google.dev/gemma/docs/capabilities/function-calling",
    "https://ai.google.dev/gemma/docs/capabilities/vision",
    "https://ai.google.dev/gemma/docs/capabilities/audio",
    "https://ai.google.dev/gemma/docs/capabilities/video",
    "https://ai.google.dev/gemma/docs/model_card",
    "https://deepmind.google/models/gemma/",
]


class WebDocsCollector:
    def __init__(self) -> None:
        self.client = httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=True,
                                   headers={"User-Agent": settings.user_agent})

    def ingest(self, db: Session, run) -> None:
        for url in OFFICIAL_URLS:
            try:
                response = self.client.get(url)
                response.raise_for_status()
                body = html_to_text(response.text)
                if not body.strip():
                    continue
                digest = sha256_text(body)
                source = db.scalar(select(Source).where(Source.canonical_url == str(response.url)))
                if source is None:
                    source = Source(canonical_url=str(response.url), source_type="official_documentation",
                                    publisher="Google / Google DeepMind")
                    db.add(source)
                    db.flush()
                source.http_status = response.status_code
                source.content_sha256 = digest
                source.content_bytes = len(body.encode("utf-8"))
                source.etag = response.headers.get("etag")
                source.last_modified = response.headers.get("last-modified")
                source.last_checked_at = utcnow()
                existing = db.scalar(select(ResearchDocument).where(
                    ResearchDocument.source_id == source.id,
                    ResearchDocument.text_sha256 == digest))
                if existing is None:
                    ensure_budget(db, len(body.encode("utf-8")))
                    db.add(ResearchDocument(source_id=source.id, title=url.rstrip("/").split("/")[-1] or "Gemma documentation",
                                            document_kind="documentation", full_text=body,
                                            text_sha256=digest, text_bytes=len(body.encode("utf-8"))))
                    run.documents_seen += 1
                db.commit()
            except Exception as exc:
                db.rollback()
                run.errors.append(f"DOC {url}: {type(exc).__name__}: {exc}")
        db.commit()
