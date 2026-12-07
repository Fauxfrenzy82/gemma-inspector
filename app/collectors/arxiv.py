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
        page_size = 50
        max_pages = 20
        added = 0
        start = 0
        for _ in range(max_pages):
            if added >= settings.max_papers_per_run:
                break
            params = {"search_query": "all:Gemma AND (all:Google OR all:DeepMind)",
                      "start": start, "max_results": page_size,
                      "sortBy": "submittedDate", "sortOrder": "descending"}
            try:
                response = self.client.get(ARXIV_API, params=params)
                response.raise_for_status()
                root = ET.fromstring(response.text)
                entries = root.findall("a:entry", NS)
                if not entries:
                    break
                for entry in entries:
                    if added >= settings.max_papers_per_run:
                        break
                    title = " ".join(entry.findtext("a:title", default="", namespaces=NS).split())
                    abstract = " ".join(entry.findtext("a:summary", default="", namespaces=NS).split()).replace("\x00", "")
                    arxiv_url = entry.findtext("a:id", default="", namespaces=NS)
                    if not arxiv_url:
                        continue
                    published = entry.findtext("a:published", default=None, namespaces=NS)
                    authors = "; ".join(a.findtext("a:name", default="", namespaces=NS)
                                        for a in entry.findall("a:author", NS))
                    pdf_url = next((link.attrib.get("href") for link in entry.findall("a:link", NS)
                                    if link.attrib.get("title") == "pdf"),
                                   arxiv_url.replace("abs", "pdf") + ".pdf")
                    source = db.scalar(select(Source).where(Source.canonical_url == arxiv_url))
                    if source is None:
                        source = Source(canonical_url=arxiv_url, source_type="research_paper", publisher="arXiv")
                        db.add(source)
                        db.flush()
                    existing = db.scalar(select(ResearchDocument).where(ResearchDocument.source_id == source.id))
                    if existing and existing.full_text.strip():
                        source.last_checked_at = source.last_checked_at
                        continue
                    try:
                        pdf = self.client.get(pdf_url)
                        pdf.raise_for_status()
                        if len(pdf.content) > settings.max_document_bytes:
                            run.errors.append(f"arXiv PDF skipped over size limit: {pdf_url}")
                            continue
                        reader = PdfReader(io.BytesIO(pdf.content))
                        extracted = "\n\n".join(page.extract_text() or "" for page in reader.pages).replace("\x00", "")
                        text = extracted if extracted.strip() else abstract
                        if not text.strip():
                            run.errors.append(f"arXiv document has neither extractable text nor abstract: {arxiv_url}")
                            continue
                        size = len(text.encode("utf-8"))
                        ensure_budget(db, size)
                        digest = sha256_text(text)
                        source.http_status = response.status_code
                        source.content_sha256 = digest
                        source.content_bytes = len(pdf.content)
                        metadata = __import__("json").dumps({"pdf_url": pdf_url, "pdf_bytes": len(pdf.content),
                            "text_extraction": "pdf" if extracted.strip() else "abstract_fallback"})
                        if existing:
                            existing.title, existing.authors = title, authors
                            existing.published_at, existing.abstract = published, abstract
                            existing.full_text, existing.text_sha256, existing.text_bytes = text, digest, size
                            existing.metadata_json = metadata
                        else:
                            db.add(ResearchDocument(source_id=source.id, title=title, authors=authors,
                                published_at=published, document_kind="research_paper", abstract=abstract,
                                full_text=text, text_sha256=digest, text_bytes=size, metadata_json=metadata))
                        db.commit()
                        added += 1
                        run.documents_seen += 1
                    except Exception as exc:
                        db.rollback()
                        run.errors.append(f"arXiv paper {arxiv_url}: {type(exc).__name__}: {exc}")
                start += len(entries)
                if len(entries) < page_size:
                    break
            except Exception as exc:
                run.errors.append(f"arXiv page start={start}: {type(exc).__name__}: {exc}")
                break
