from __future__ import annotations
import base64
import hashlib
import json
import math
import os
import struct
from typing import Any
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.models import ModelRecord, ModelFile, TensorRecord, EvidenceFinding
from app.collectors.common import classify_model, json_text, sha256_text
from app.services.storage import ensure_budget
from app.services.architecture import upsert_architecture_profile

HF_API = "https://huggingface.co/api"
HF_WEB = "https://huggingface.co"
TEXT_ARTIFACT_NAMES = {
    "README.md", "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "processor_config.json",
    "preprocessor_config.json", "chat_template.jinja", "model.safetensors.index.json",
    "added_tokens.json", "vocab.json", "merges.txt", "audio_processor_config.json",
    "video_preprocessor_config.json", "chat_template.json",
}


class HuggingFaceCollector:
    def __init__(self) -> None:
        headers = {"User-Agent": settings.user_agent}
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.client = httpx.Client(timeout=settings.http_timeout_seconds, follow_redirects=True, headers=headers)

    def discover_models(self) -> list[dict[str, Any]]:
        # Search fully-qualified Google model namespaces. The Hub's generic
        # author=google + search=gemma query can be dominated by the newest
        # Gemma 4 checkpoints, so query each official lineage explicitly.
        terms = (
            "google/gemma", "google/paligemma", "google/codegemma",
            "google/functiongemma", "google/embeddinggemma", "google/shieldgemma",
            "google/datagemma", "google/recurrentgemma", "google/translategemma",
            "google/diffusiongemma", "google/cellgemma", "google/medgemma", "google/t5gemma",
            "google-deepmind/gemma", "google-deepmind/paligemma",
        )
        found: dict[str, dict[str, Any]] = {}
        for term in terms:
            params = {
                "search": term,
                "limit": 100,
                "full": "true",
                "sort": "lastModified",
                "direction": "-1",
            }
            response = self.client.get(f"{HF_API}/models", params=params)
            response.raise_for_status()
            for item in response.json():
                model_id = item.get("modelId") or item.get("id")
                if not model_id:
                    continue
                low = model_id.lower()
                if low.startswith(("google/", "google-deepmind/")) and "gemma" in low:
                    found[model_id] = item
        models = sorted(
            found.values(),
            key=lambda item: item.get("lastModified") or "",
            reverse=True,
        )
        return models[:settings.max_models_per_run]

    def list_files(self, model_id: str) -> list[dict[str, Any]]:
        response = self.client.get(f"{HF_API}/models/{model_id}")
        response.raise_for_status()
        return response.json().get("siblings", [])

    def fetch_small_file(self, model_id: str, path: str, revision: str | None = None) -> str | None:
        url = f"{HF_WEB}/{model_id}/raw/{revision or 'main'}/{path}"
        response = self.client.get(url)
        if response.status_code in (401, 403, 404):
            # Some Hub model cards/artifacts are gated or unavailable to anonymous requests.
            # Skip inaccessible optional text artifacts without failing the entire model record.
            return None
        response.raise_for_status()
        if len(response.content) > settings.max_artifact_bytes:
            return None
        return response.text

    def ingest(self, db: Session, run) -> None:
        models = self.discover_models()
        for item in models:
            model_id = item.get("modelId") or item.get("id")
            if not model_id:
                continue
            run.models_seen += 1
            family, generation, variant = classify_model(model_id, item.get("tags"))
            record = db.scalar(select(ModelRecord).where(ModelRecord.model_id == model_id))
            if record is None:
                record = ModelRecord(model_id=model_id, source_url=f"{HF_WEB}/{model_id}")
                db.add(record)
            record.family = family
            record.generation = generation
            record.revision = item.get("sha")
            record.variant = variant
            record.pipeline_tag = item.get("pipeline_tag")
            record.library_name = item.get("library_name")
            record.license = (item.get("cardData") or {}).get("license")
            record.downloads = item.get("downloads")
            record.likes = item.get("likes")
            record.last_modified = item.get("lastModified")
            record.raw_metadata = json_text(item)
            db.flush()
            try:
                siblings = self.list_files(model_id)
                for sibling in siblings:
                    path = sibling.get("rfilename", "")
                    if not path:
                        continue
                    run.files_seen += 1
                    if path.endswith(".safetensors"):
                        self._upsert_weight_metadata(db, record, path, sibling)
                        # SessionLocal disables autoflush; persist the ModelFile before querying it
                        # from the header inspector.
                        db.flush()
                        header_error = self._inspect_tensor_header(db, record, path)
                        if header_error:
                            run.errors.append(header_error)
                    elif path in TEXT_ARTIFACT_NAMES or path.endswith(".safetensors.index.json"):
                        content = self.fetch_small_file(model_id, path, record.revision)
                        if content is not None:
                            self._upsert_text_file(db, record, path, content, sibling)
                            if path == "config.json" or path.endswith("/config.json"):
                                try:
                                    config = json.loads(content)
                                    if isinstance(config, dict):
                                        db.flush()
                                        config_file = db.scalar(select(ModelFile).where(
                                            ModelFile.model_id == record.id, ModelFile.path == path
                                        ))
                                        if config_file is not None:
                                            upsert_architecture_profile(db, record, config_file, config)
                                            self._record_config_evidence(db, record, config_file, config)
                                except (json.JSONDecodeError, TypeError) as exc:
                                    run.errors.append(f"Architecture config {model_id}/{path}: {type(exc).__name__}: {exc}")
                    elif path.endswith(("spiece.model", "tokenizer.model")):
                        self._upsert_binary_tokenizer(db, record, path, sibling)
                db.commit()
            except Exception as exc:  # keep one unavailable model from aborting the full catalogue
                db.rollback()
                run.errors.append(f"HF {model_id}: {type(exc).__name__}: {exc}")
        db.commit()

    def _upsert_weight_metadata(self, db: Session, record: ModelRecord, path: str, sibling: dict[str, Any]) -> None:
        existing = db.scalar(select(ModelFile).where(ModelFile.model_id == record.id, ModelFile.path == path))
        lfs = sibling.get("lfs") or {}
        previous = json.loads(existing.metadata_json or "{}") if existing else {}
        api_size = int(sibling.get("size") or lfs.get("size") or 0)
        size_bytes = api_size or (existing.size_bytes if existing else 0)
        size_source = "hub_api" if api_size else previous.get("size_source")
        metadata = {**previous, "weights_downloaded": False,
            "inspection": "Safetensors header/index metadata only", "lfs": lfs,
            "hub_size_bytes": size_bytes, "size_source": size_source,
            "lfs_oid": lfs.get("oid"), "pointer_size": lfs.get("pointerSize"),
            "revision": record.revision or "main"}
        if existing is None:
            db.add(ModelFile(model_id=record.id, path=path, file_type="safetensors_weights_reference",
                             size_bytes=size_bytes, metadata_json=json_text(metadata),
                             source_url=f"{HF_WEB}/{record.model_id}/blob/{record.revision or 'main'}/{path}"))
        else:
            existing.size_bytes = size_bytes
            existing.metadata_json = json_text(metadata)

    def _record_config_evidence(self, db: Session, record: ModelRecord, source_file: ModelFile, config: dict[str, Any]) -> None:
        revision = record.revision or "main"
        evidence_url = f"{HF_WEB}/{record.model_id}/blob/{revision}/config.json"
        text_config = config.get("text_config") or config.get("language_config") or config
        keys = ("model_type", "architectures", "hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "num_local_experts", "num_experts", "top_k_experts",
                "num_experts_per_tok", "moe_intermediate_size", "layer_types", "max_position_embeddings")
        excerpt = json_text({key: (text_config.get(key) if key in text_config else config.get(key))
                             for key in keys if key in text_config or key in config})
        claim_key = f"checkpoint-config:{record.model_id}:{revision}"
        existing = db.scalar(select(EvidenceFinding).where(
            EvidenceFinding.claim_key == claim_key, EvidenceFinding.evidence_url == evidence_url))
        if existing is None:
            db.add(EvidenceFinding(claim_key=claim_key,
                claim=f"The immutable checkpoint configuration for {record.model_id} declares the architecture fields recorded in the evidence excerpt.",
                evidence_class="verified", evidence_url=evidence_url, excerpt=excerpt,
                rationale="Verified as the contents of the checkpoint configuration artifact; this does not independently establish runtime behavior."))

    def _upsert_binary_tokenizer(self, db: Session, record: ModelRecord, path: str, sibling: dict[str, Any]) -> None:
        url = f"{HF_WEB}/{record.model_id}/raw/{record.revision or 'main'}/{path}"
        response = self.client.get(url)
        if response.status_code in (401, 403, 404):
            # Optional tokenizer artifacts may be gated while config and weights
            # remain public. Record the access boundary; never roll back the model.
            existing = db.scalar(select(ModelFile).where(ModelFile.model_id == record.id, ModelFile.path == path))
            status = response.status_code
            metadata = {"downloaded": False, "availability": "gated_or_unauthorized" if status in (401, 403) else "not_found",
                        "http_status": status, "hub_size": sibling.get("size"),
                        "revision": record.revision or "main"}
            if existing is None:
                db.add(ModelFile(model_id=record.id, path=path, file_type="tokenizer_binary_reference",
                    size_bytes=int(sibling.get("size") or 0), metadata_json=json_text(metadata),
                    source_url=f"{HF_WEB}/{record.model_id}/blob/{record.revision or 'main'}/{path}"))
            else:
                existing.metadata_json = json_text({**json.loads(existing.metadata_json or "{}"), **metadata})
            return
        response.raise_for_status()
        if len(response.content) > settings.max_artifact_bytes:
            return
        encoded = base64.b64encode(response.content).decode("ascii")
        digest = hashlib.sha256(response.content).hexdigest()
        existing = db.scalar(select(ModelFile).where(ModelFile.model_id == record.id, ModelFile.path == path))
        ensure_budget(db, len(encoded.encode("utf-8")))
        metadata = {"encoding": "base64", "original_bytes": len(response.content),
                    "hub_size": sibling.get("size")}
        if existing is None:
            db.add(ModelFile(model_id=record.id, path=path, file_type="tokenizer_binary_base64",
                             size_bytes=len(response.content), sha256=digest, content_text=encoded,
                             metadata_json=json_text(metadata), source_url=f"{HF_WEB}/{record.model_id}/blob/{record.revision or 'main'}/{path}"))
        else:
            existing.size_bytes = len(response.content)
            existing.sha256 = digest
            existing.content_text = encoded
            existing.metadata_json = json_text(metadata)

    def _range_read(self, url: str, start: int, end: int) -> bytes:
        expected = end - start + 1
        data = bytearray()
        self._last_range_total = None
        with self.client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
            content_range = response.headers.get("content-range", "")
            if "/" in content_range and content_range.rsplit("/", 1)[-1].isdigit():
                self._last_range_total = int(content_range.rsplit("/", 1)[-1])
            elif response.status_code == 200:
                content_length = response.headers.get("content-length", "")
                if content_length.isdigit():
                    self._last_range_total = int(content_length)
            if response.status_code not in (200, 206):
                response.raise_for_status()
                raise RuntimeError(f"Unexpected range response: {response.status_code}")
            for chunk in response.iter_bytes():
                remaining = expected - len(data)
                if remaining <= 0:
                    break
                data.extend(chunk[:remaining])
                if len(data) >= expected:
                    break
        if len(data) != expected:
            raise RuntimeError(f"Incomplete range response: expected {expected}, got {len(data)}")
        return bytes(data)

    def _inspect_tensor_header(self, db: Session, record: ModelRecord, path: str) -> str | None:
        # Pin range inspection to the immutable Hub revision; never download tensor payloads.
        model_file = db.scalar(select(ModelFile).where(ModelFile.model_id == record.id, ModelFile.path == path))
        if model_file is None:
            return f"Safetensors metadata missing for {record.model_id}/{path}"
        metadata = json.loads(model_file.metadata_json or "{}")
        revision = record.revision or "main"
        has_auth = bool(self.client.headers.get("Authorization"))
        old_note = metadata.get("header_inspection_note", "")
        if not has_auth and (metadata.get("header_availability") == "gated_or_unauthorized"
            or "401 Unauthorized" in old_note or "403 Forbidden" in old_note or "404 Not Found" in old_note):
            status = 401 if "401 Unauthorized" in old_note else 403 if "403 Forbidden" in old_note else 404
            metadata.update({"header_access_status": status,
                "header_availability": "gated_or_unauthorized" if status in (401, 403) else "not_found"})
            model_file.metadata_json = json_text(metadata)
            return None
        if (metadata.get("safetensors_header_inspected") and metadata.get("inspected_revision") == revision
            and model_file.size_bytes > 0):
            return None
        url = f"{HF_WEB}/{record.model_id}/resolve/{revision}/{path}"
        try:
            prefix = self._range_read(url, 0, 7)
            range_total = self._last_range_total
            header_length = struct.unpack("<Q", prefix)[0]
            if header_length <= 1 or header_length > 16 * 1024 * 1024:
                raise RuntimeError(f"Safetensors header length outside safety bound: {header_length}")
            raw_header = self._range_read(url, 8, 7 + header_length)
            range_total = self._last_range_total or range_total
            header = json.loads(raw_header.decode("utf-8"))
            model_file = db.scalar(select(ModelFile).where(
                ModelFile.model_id == record.id, ModelFile.path == path))
            if model_file is None:
                return
            tensor_count = 0
            for tensor_name, spec in header.items():
                if tensor_name == "__metadata__" or not isinstance(spec, dict):
                    continue
                shape = spec.get("shape", [])
                parameters = math.prod(shape) if shape and all(isinstance(x, int) for x in shape) else None
                existing = db.scalar(select(TensorRecord).where(
                    TensorRecord.model_file_id == model_file.id, TensorRecord.tensor_name == tensor_name))
                values = {"dtype": spec.get("dtype"), "shape_json": json.dumps(shape),
                          "estimated_parameters": parameters,
                          "byte_offsets_json": json.dumps(spec.get("data_offsets"))}
                if existing is None:
                    db.add(TensorRecord(model_file_id=model_file.id, tensor_name=tensor_name, **values))
                else:
                    for key, value in values.items():
                        setattr(existing, key, value)
                tensor_count += 1
            metadata = json.loads(model_file.metadata_json or "{}")
            metadata.pop("header_inspection_note", None)
            metadata.pop("header_access_status", None)
            metadata.pop("header_availability", None)
            if range_total:
                model_file.size_bytes = range_total
                metadata.update({"hub_size_bytes": range_total, "size_source": "content-range"})
            metadata.update({"safetensors_header_inspected": True, "inspected_revision": revision,
                             "header_bytes": header_length, "tensor_count": tensor_count,
                             "weights_downloaded": False})
            model_file.metadata_json = json_text(metadata)
            evidence_url = f"{HF_WEB}/{record.model_id}/blob/{revision}/{path}"
            claim_key = f"safetensors-header:{record.model_id}:{revision}:{path}"
            existing_finding = db.scalar(select(EvidenceFinding).where(
                EvidenceFinding.claim_key == claim_key, EvidenceFinding.evidence_url == evidence_url))
            if existing_finding is None:
                db.add(EvidenceFinding(claim_key=claim_key,
                    claim=f"The Safetensors header for {record.model_id}/{path} enumerates {tensor_count} tensor entries.",
                    evidence_class="verified", evidence_url=evidence_url,
                    excerpt=json_text({"header_bytes": header_length, "tensor_count": tensor_count}),
                    rationale="Verified from the checkpoint's Safetensors header only; tensor payload values were not downloaded or decoded."))
            return None
        except Exception as exc:
            run_note = f"Safetensors header unavailable for {record.model_id}/{path}: {type(exc).__name__}: {exc}"
            # Store the failure as metadata rather than aborting the model catalogue.
            model_file = db.scalar(select(ModelFile).where(
                ModelFile.model_id == record.id, ModelFile.path == path))
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if model_file is not None:
                metadata = json.loads(model_file.metadata_json or "{}")
                metadata["header_inspection_note"] = run_note
                metadata["safetensors_header_inspected"] = False
                if status in (401, 403, 404):
                    metadata["header_access_status"] = status
                    metadata["header_availability"] = "gated_or_unauthorized" if status in (401, 403) else "not_found"
                    model_file.metadata_json = json_text(metadata)
                    return None
                model_file.metadata_json = json_text(metadata)
            return run_note

    def _upsert_text_file(self, db: Session, record: ModelRecord, path: str, content: str, sibling: dict[str, Any]) -> None:
        digest = sha256_text(content)
        existing = db.scalar(select(ModelFile).where(ModelFile.model_id == record.id, ModelFile.path == path))
        if existing and existing.sha256 == digest:
            return
        ensure_budget(db, len(content.encode("utf-8")))
        if existing is None:
            db.add(ModelFile(model_id=record.id, path=path, file_type=self._kind(path),
                             size_bytes=len(content.encode("utf-8")), sha256=digest,
                             content_text=content, metadata_json=json_text({"hub_size": sibling.get("size")}),
                             source_url=f"{HF_WEB}/{record.model_id}/blob/main/{path}"))
        else:
            existing.file_type = self._kind(path)
            existing.size_bytes = len(content.encode("utf-8"))
            existing.sha256 = digest
            existing.content_text = content
            existing.metadata_json = json_text({"hub_size": sibling.get("size")})

    @staticmethod
    def _kind(path: str) -> str:
        if path == "README.md": return "model_card"
        if path.endswith("config.json"): return "configuration"
        if "tokenizer" in path or path in {"vocab.json", "merges.txt", "spiece.model"}: return "tokenizer"
        if "processor" in path or "preprocessor" in path: return "processor_config"
        if path.endswith(".jinja"): return "chat_template"
        return "index_metadata"
