from __future__ import annotations
import os
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.models import Source, ResearchDocument
from app.collectors.common import sha256_text, json_text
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
        headers = {"User-Agent": settings.user_agent, "Accept": "application/vnd.github+json"}
        token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.client = httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=True,
                                   headers=headers)

    def _complete_tree(self, repo: str, tree_sha: str, prefix: str = "") -> list[dict]:
        """Walk a Git tree without losing directory prefixes when GitHub truncates recursion."""
        response = self.client.get(f"https://api.github.com/repos/{repo}/git/trees/{tree_sha}?recursive=1")
        response.raise_for_status()
        payload = response.json()
        if not payload.get("truncated"):
            return [{**item, "path": f"{prefix}/{item.get('path','')}".strip("/")}
                    for item in payload.get("tree", []) if item.get("type") == "blob"]
        root = self.client.get(f"https://api.github.com/repos/{repo}/git/trees/{tree_sha}")
        root.raise_for_status()
        completed: list[dict] = []
        for item in root.json().get("tree", []):
            item_path = f"{prefix}/{item.get('path','')}".strip("/")
            if item.get("type") == "blob":
                completed.append({**item, "path": item_path})
            elif item.get("type") == "tree" and item.get("sha"):
                completed.extend(self._complete_tree(repo, item["sha"], item_path))
        return completed

    def _record_zero_byte_blob(self, db: Session, repo: str, branch: str, path: str) -> bool:
        """Record a GitHub tree-confirmed empty blob as intentional, not failed extraction."""
        canonical = f"https://github.com/{repo}/blob/{branch}/{path}"
        source = db.scalar(select(Source).where(Source.canonical_url == canonical))
        if source is None:
            source = Source(canonical_url=canonical, source_type="source_code", publisher=repo)
            db.add(source)
            db.flush()
        source.http_status = 200
        source.content_bytes = 0
        source.content_sha256 = sha256_text("")
        document = db.scalar(select(ResearchDocument).where(ResearchDocument.source_id == source.id))
        metadata = {"empty_file_expected": True, "reason": "GitHub Git tree reports a zero-byte blob"}
        if document is None:
            db.add(ResearchDocument(source_id=source.id, title=f"{repo}/{path}",
                document_kind="source_code", full_text="", text_sha256=sha256_text(""),
                text_bytes=0, metadata_json=json_text(metadata)))
            return True
        previous = json_text(metadata)
        if "empty_file_expected" in (document.metadata_json or ""):
            return False
        document.metadata_json = previous
        return True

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
                incomplete = set(db.scalars(select(Source.canonical_url).join(
                    ResearchDocument, ResearchDocument.source_id == Source.id
                ).where(Source.publisher == repo,
                    ((ResearchDocument.full_text == "") | (ResearchDocument.text_bytes == 0)),
                    ResearchDocument.metadata_json.notilike("%empty_file_expected%true%"))).all())
                paths.sort(key=lambda x: (
                    f"https://github.com/{repo}/blob/{branch}/{x.get('path','')}" in known
                    and f"https://github.com/{repo}/blob/{branch}/{x.get('path','')}" not in incomplete,
                    x.get("path", "")))
                if len(paths) > settings.max_github_files_per_repo:
                    run.errors.append(f"GitHub {repo}: {len(paths) - settings.max_github_files_per_repo} paths deferred; uncatalogued paths prioritized next run.")
                for item in paths[:settings.max_github_files_per_repo]:
                    path = item["path"]
                    if item.get("size") == 0:
                        if self._record_zero_byte_blob(db, repo, branch, path):
                            run.documents_seen += 1
                        continue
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
                response = getattr(exc, "response", None)
                if (response is not None and response.status_code == 403
                    and "rate limit" in (response.text or "").lower()):
                    reset = response.headers.get("x-ratelimit-reset", "unknown")
                    remaining = response.headers.get("x-ratelimit-remaining", "unknown")
                    run.errors.append(
                        f"GitHub API rate limit reached at {repo}; remaining={remaining}; "
                        f"reset_epoch={reset}. Remaining repositories deferred to the next run."
                    )
                    break
                run.errors.append(f"GitHub {repo}: {type(exc).__name__}: {exc}")
