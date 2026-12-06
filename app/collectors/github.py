from __future__ import annotations
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.models import Source, ResearchDocument
from app.collectors.common import sha256_text
from app.services.storage import ensure_budget

REPOS = ["google-deepmind/gemma", "google-gemma/cookbook", "google-gemma/docs",
         "google-gemma/gemma-skills", "google-gemma/awesome-gemma",
         "google/gemma_pytorch", "huggingface/transformers"]
INTERESTING = ("gemma",)
ALLOWED_SUFFIXES = (".py", ".md", ".json", ".yaml", ".yml", ".jinja", ".ipynb")

def relevant_path(repo: str, path: str) -> bool:
    low = path.lower()
    if not low.endswith(ALLOWED_SUFFIXES):
        return False
    if repo == "huggingface/transformers":
        return "gemma" in low
    if repo == "google-gemma/awesome-gemma":
        return low.endswith("readme.md")
    if repo == "google-gemma/gemma-skills":
        return "gemma" in low or low.endswith("skill.md")
    if repo == "google-gemma/docs":
        return low.startswith(("docs/", "models/", "capabilities/"))
    if repo == "google-gemma/cookbook":
        return low.startswith(("docs/", "tutorials/", "experiments/", "apps/"))
    return "gemma" in low or low.startswith("gemma/")


class GitHubCollector:
    def __init__(self) -> None:
        self.client = httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=True,
                                   headers={"User-Agent": settings.user_agent,
                                            "Accept": "application/vnd.github+json"})

    def ingest(self, db: Session, run) -> None:
        for repo in REPOS:
            try:
                meta = self.client.get(f"https://api.github.com/repos/{repo}")
                if meta.status_code == 404:
                    continue
                meta.raise_for_status()
                branch = meta.json().get("default_branch", "main")
                tree = self.client.get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
                tree.raise_for_status()
                paths = [x for x in tree.json().get("tree", []) if x.get("type") == "blob"
                         and relevant_path(repo, x.get("path", ""))]
                for item in paths[:settings.max_github_files_per_repo]:
                    path = item["path"]
                    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
                    r = self.client.get(raw_url)
                    if r.status_code != 200 or len(r.content) > settings.max_artifact_bytes:
                        continue
                    content = r.text
                    canonical = f"https://github.com/{repo}/blob/{branch}/{path}"
                    source = db.scalar(select(Source).where(Source.canonical_url == canonical))
                    if source is None:
                        source = Source(canonical_url=canonical, source_type="source_code",
                                        publisher=repo, content_bytes=len(r.content),
                                        content_sha256=sha256_text(content), http_status=200)
                        db.add(source)
                        db.flush()
                    digest = sha256_text(content)
                    existing = db.scalar(select(ResearchDocument).where(
                        ResearchDocument.source_id == source.id,
                        ResearchDocument.text_sha256 == digest))
                    if existing:
                        continue
                    ensure_budget(db, len(r.content))
                    source.content_bytes = len(r.content)
                    source.content_sha256 = digest
                    db.add(ResearchDocument(source_id=source.id, title=f"{repo}/{path}",
                                            document_kind="source_code", full_text=content,
                                            text_sha256=digest, text_bytes=len(r.content)))
                    run.documents_seen += 1
                db.commit()
            except Exception as exc:
                db.rollback()
                run.errors.append(f"GitHub {repo}: {type(exc).__name__}: {exc}")
