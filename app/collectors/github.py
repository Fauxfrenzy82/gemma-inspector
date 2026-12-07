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

    def _complete_tree(self, repo: str, tree_sha: str) -> list[dict]:
        response = self.client.get(f"https://api.github.com/repos/{repo}/git/trees/{tree_sha}")
        response.raise_for_status()
        completed: list[dict] = []
        for item in response.json().get("tree", []):
            if item.get("type") == "blob":
                completed.append(item)
            elif item.get("type") == "tree" and item.get("sha"):
                child = self.client.get(f"https://api.github.com/repos/{repo}/git/trees/{item['sha']}?recursive=1")
                child.raise_for_status()
                payload = child.json()
                completed.extend(self._complete_tree(repo, item["sha"]) if payload.get("truncated") else payload.get("tree", []))
        return completed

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
                tree_payload = tree.json()
                tree_items = tree_payload.get("tree", [])
                if tree_payload.get("truncated"):
                    tree_items = self._complete_tree(repo, tree_payload.get("sha") or branch)
                paths = [x for x in tree_items if x.get("type") == "blob"
                         and relevant_path(repo, x.get("path", ""))]
                known = set(db.scalars(select(Source.canonical_url).where(Source.publisher == repo)).all())
                paths.sort(key=lambda x: (f"https://github.com/{repo}/blob/{branch}/{x.get('path','')}" in known, x.get("path", "")))
                if len(paths) > settings.max_github_files_per_repo:
                    run.errors.append(f"GitHub {repo}: {len(paths) - settings.max_github_files_per_repo} paths deferred; uncatalogued paths prioritized next run.")
                for item in paths[:settings.max_github_files_per_repo]:
                    path = item["path"]
                    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
                    r = self.client.get(raw_url)
                    if r.status_code != 200 or len(r.content) > settings.max_artifact_bytes:
                        continue
                    content = r.text
                    if not content.strip():
                        continue
                    canonical = f"https://github.com/{repo}/blob/{branch}/{path}"
                    source = db.scalar(select(Source).where(Source.canonical_url == canonical))
                    if source is None:
                        source = Source(canonical_url=canonical, source_type="source_code",
                                        publisher=repo, content_bytes=len(r.content),
                                        content_sha256=sha256_text(content), http_status=200)
                        db.add(source)
                        db.flush()
                    digest = sha256_text(content)
                    existing = db.scalar(select(ResearchDocument).where(ResearchDocument.source_id == source.id, ResearchDocument.text_sha256 == digest))
                    if existing:
                        continue
                    empty_existing = db.scalar(select(ResearchDocument).where(ResearchDocument.source_id == source.id,
                        (ResearchDocument.full_text == "") | (ResearchDocument.text_bytes == 0)))
                    ensure_budget(db, len(r.content))
                    source.content_bytes = len(r.content)
                    source.content_sha256 = digest
                    source.http_status = 200
                    if empty_existing:
                        empty_existing.title = f"{repo}/{path}"
                        empty_existing.document_kind = "source_code"
                        empty_existing.full_text = content
                        empty_existing.text_sha256 = digest
                        empty_existing.text_bytes = len(r.content)
                        empty_existing.metadata_json = '{"recovered_from_empty_extraction":true}'
                    else:
                        db.add(ResearchDocument(source_id=source.id, title=f"{repo}/{path}", document_kind="source_code", full_text=content, text_sha256=digest, text_bytes=len(r.content)))
                    run.documents_seen += 1
                db.commit()
            except Exception as exc:
                db.rollback()
                run.errors.append(f"GitHub {repo}: {type(exc).__name__}: {exc}")
