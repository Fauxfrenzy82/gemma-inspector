from __future__ import annotations
import io
import xml.etree.ElementTree as ET
import httpx
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.models import Source, ResearchDocument
from app.collectors.common import sha256_text
from app.services.storage import ensure_budget

ARXIV_API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}


class ArxivCollector:
    def __init__(self) -> None:
        self.client = httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=True,
                                   headers={"User-Agent": settings.user_agent})

    def ingest(self, db: Session, run) -> None:
        params = {"search_query": 'all:Gemma AND (all:Google OR all:DeepMind)', "start": 0,
                  "max_results": settings.max_papers_per_run, "sortBy": "submittedDate", "sortOrder": "descending"}
        try:
            response = self.client.get(ARXIV_API, params=params)
            response.raise_for_status()
            root = ET.fromstring(response.text)
            for entry in root.findall("a:entry", NS):
                title = " ".join((entry.findtext("a:title", default="", namespaces=NS)).split())
                abstract = " ".join((entry.findtext("a:summary", default="", namespaces=NS)).split()).replace("\x00", "")
                arxiv_url = entry.findtext("a:id", default="", namespaces=NS)
                published = entry.findtext("a:published", default=None, namespaces=NS)
                authors = "; ".join(a.findtext("a:name", default="", namespaces=NS)
                                     for a in entry.findall("a:author", NS))
                pdf_url = next((l.attrib.get("href") for l in entry.findall("a:link", NS)
                                if l.attrib.get("title") == "pdf"), arxiv_url.replace("abs", "pdf") + ".pdf")
                source = db.scalar(select(Source).where(Source.canonical_url == arxiv_url))
                if source is None:
                    source = Source(canonical_url=arxiv_url, source_type="research_paper", publisher="arXiv")
                    db.add(source)
                    db.flush()
                existing = db.scalar(select(ResearchDocument).where(ResearchDocument.source_id == source.id))
                if existing:
                    continue
                pdf = self.client.get(pdf_url)
                pdf.raise_for_status()
                if len(pdf.content) > settings.max_document_bytes:
                    run.errors.append(f"arXiv PDF skipped over size limit: {pdf_url}")
                    continue
                reader = PdfReader(io.BytesIO(pdf.content))
                text = "\n\n".join(page.extract_text() or "" for page in reader.pages).replace("\x00", "")
                if not text.strip():
                    text = abstract
                size = len(text.encode("utf-8"))
                ensure_budget(db, size)
                digest = sha256_text(text)
                source.http_status = response.status_code
                source.content_sha256 = digest
                source.content_bytes = len(pdf.content)
                db.add(ResearchDocument(source_id=source.id, title=title, authors=authors,
                                        published_at=published, document_kind="research_paper",
                                        abstract=abstract, full_text=text, text_sha256=digest,
                                        text_bytes=size, metadata_json=f'{{"pdf_url":"{pdf_url}"}}'))
                run.documents_seen += 1
                db.commit()
        except Exception as exc:
            db.rollback()
            run.errors.append(f"arXiv: {type(exc).__name__}: {exc}")
