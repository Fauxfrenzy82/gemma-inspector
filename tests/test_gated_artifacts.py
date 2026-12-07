import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db import Base
from app.models import ModelFile, ModelRecord
from app.collectors.huggingface import HuggingFaceCollector


class UnauthorizedResponse:
    status_code = 401
    headers = {}
    content = b""

    def raise_for_status(self):
        raise AssertionError("401 must be handled as an optional gated artifact")


class UnauthorizedClient:
    def get(self, _url):
        return UnauthorizedResponse()


def test_gated_tokenizer_does_not_abort_model_ingestion():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    collector = HuggingFaceCollector.__new__(HuggingFaceCollector)
    collector.client = UnauthorizedClient()
    with Session(engine) as db:
        model = ModelRecord(model_id="google/gated-test", source_url="https://huggingface.co/google/gated-test",
                            revision="abc123")
        db.add(model)
        db.flush()
        collector._upsert_binary_tokenizer(db, model, "tokenizer.model", {"size": 1234})
        db.flush()
        item = db.scalar(select(ModelFile).where(ModelFile.model_id == model.id))
        metadata = json.loads(item.metadata_json)
        assert item.file_type == "tokenizer_binary_reference"
        assert item.size_bytes == 1234
        assert metadata["http_status"] == 401
        assert metadata["availability"] == "gated_or_unauthorized"
