import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db import Base
from app.models import ModelFile, ModelRecord
from app.collectors.huggingface import HuggingFaceCollector


class RangeResponse:
    status_code = 206
    headers = {"content-range": "bytes 0-7/987654"}

    def iter_bytes(self):
        yield b"12345678"


class RangeContext:
    def __enter__(self):
        return RangeResponse()

    def __exit__(self, *_args):
        return False


class RangeClient:
    headers = {}

    def stream(self, *_args, **_kwargs):
        return RangeContext()


def test_range_reader_captures_total_file_size_without_payload_download():
    collector = HuggingFaceCollector.__new__(HuggingFaceCollector)
    collector.client = RangeClient()
    assert collector._range_read("https://example.invalid/model.safetensors", 0, 7) == b"12345678"
    assert collector._last_range_total == 987654


def test_previous_401_header_failure_is_classified_and_not_retried_anonymously():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    collector = HuggingFaceCollector.__new__(HuggingFaceCollector)
    collector.client = RangeClient()
    with Session(engine) as db:
        model = ModelRecord(model_id="google/paligemma2-gated-test",
                            source_url="https://huggingface.co/google/paligemma2-gated-test",
                            revision="abc123")
        db.add(model)
        db.flush()
        item = ModelFile(model_id=model.id, path="model.safetensors",
            file_type="safetensors_weights_reference", size_bytes=0,
            source_url="https://huggingface.co/google/paligemma2-gated-test/blob/abc123/model.safetensors",
            metadata_json=json.dumps({"header_inspection_note":
                "Safetensors header unavailable: HTTPStatusError: Client error '401 Unauthorized'"}))
        db.add(item)
        db.flush()
        assert collector._inspect_tensor_header(db, model, "model.safetensors") is None
        db.flush()
        saved = db.scalar(select(ModelFile).where(ModelFile.id == item.id))
        metadata = json.loads(saved.metadata_json)
        assert metadata["header_access_status"] == 401
        assert metadata["header_availability"] == "gated_or_unauthorized"
