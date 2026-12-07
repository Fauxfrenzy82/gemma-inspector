import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db import Base
from app.models import Source, ResearchDocument
from app.collectors.github import GitHubCollector


def test_zero_byte_github_blob_is_recorded_as_expected_empty():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    collector = GitHubCollector.__new__(GitHubCollector)
    with Session(engine) as db:
        changed = collector._record_zero_byte_blob(
            db, "huggingface/transformers", "main", "tests/models/gemma4/__init__.py")
        db.flush()
        source = db.scalar(select(Source))
        doc = db.scalar(select(ResearchDocument))
        metadata = json.loads(doc.metadata_json)
        assert changed is True
        assert source.http_status == 200
        assert source.content_bytes == 0
        assert doc.text_bytes == 0
        assert metadata["empty_file_expected"] is True
        assert collector._record_zero_byte_blob(
            db, "huggingface/transformers", "main", "tests/models/gemma4/__init__.py") is False
