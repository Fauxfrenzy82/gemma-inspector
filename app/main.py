from fastapi import FastAPI, Depends, Header, HTTPException, BackgroundTasks
import logging
from pydantic import BaseModel, Field
import json
from fastapi.responses import HTMLResponse
from sqlalchemy import select, func, or_
from sqlalchemy.orm import Session
from app.config import settings
from app.db import init_db, get_db, SessionLocal
from app.models import (ModelRecord, Source, ResearchDocument, IngestionRun, ModelFile, TensorRecord, ArchitectureProfile, EvidenceFinding, Experiment, BenchmarkResult)
from app.collectors.runner import run_ingestion
from app.services.storage import database_bytes

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

app = FastAPI(title=settings.app_name, version="0.1.0", description="Evidence-first Gemma model research registry")


class ExperimentInput(BaseModel):
    experiment_key: str = Field(min_length=3, max_length=240)
    experiment_type: str = Field(min_length=2, max_length=80)
    model_id: int | None = None
    hypothesis: str | None = None
    protocol: dict = Field(default_factory=dict)
    environment: dict = Field(default_factory=dict)
    status: str = "planned"


class BenchmarkInput(BaseModel):
    model_id: int
    experiment_id: int | None = None
    benchmark_name: str = Field(min_length=2, max_length=200)
    task: str | None = None
    split: str | None = None
    metric: str = Field(min_length=1, max_length=100)
    value: float
    unit: str | None = None
    sample_count: int | None = None
    configuration: dict = Field(default_factory=dict)
    source_url: str | None = None


class FindingInput(BaseModel):
    claim_key: str = Field(min_length=3, max_length=300)
    claim: str = Field(min_length=5)
    evidence_class: str
    evidence_url: str
    excerpt: str | None = None
    rationale: str | None = None


@app.on_event("startup")
def startup() -> None:
    init_db()


def authorize(authorization: str | None) -> None:
    if not settings.ingest_token:
        if settings.app_env == "production":
            raise HTTPException(503, "INGEST_TOKEN must be configured in production")
        return
    if authorization != f"Bearer {settings.ingest_token}":
        raise HTTPException(401, "Invalid ingestion token")


@app.get("/health")
def health():
    # Liveness only: the Render heartbeat should not wake the database compute.
    return {"status": "ok", "service": settings.app_name}


@app.get("/ready")
def ready(db: Session = Depends(get_db)):
    # Readiness check: verifies PostgreSQL connectivity and reports storage usage.
    return {"status": "ready", "database": "connected",
            "database_bytes": database_bytes(db), "storage_budget_bytes": settings.storage_budget_bytes}


@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    return {
        "models": db.scalar(select(func.count()).select_from(ModelRecord)) or 0,
        "sources": db.scalar(select(func.count()).select_from(Source)) or 0,
        "documents": db.scalar(select(func.count()).select_from(ResearchDocument)) or 0,
        "architectures": db.scalar(select(func.count()).select_from(ArchitectureProfile)) or 0,
        "database_bytes": database_bytes(db),
        "storage_budget_bytes": settings.storage_budget_bytes,
        "storage_used_percent": round(database_bytes(db) / settings.storage_budget_bytes * 100, 2),
    }


@app.get("/api/quality")
def quality(db: Session = Depends(get_db)):
    weight_filter = ModelFile.file_type == "safetensors_weights_reference"
    empty_document = (((ResearchDocument.full_text == "") | (ResearchDocument.text_bytes == 0))
                      & ResearchDocument.metadata_json.notilike("%empty_file_expected%true%"))
    latest = db.scalar(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1))
    return {
        "models": db.scalar(select(func.count()).select_from(ModelRecord)) or 0,
        "model_files": db.scalar(select(func.count()).select_from(ModelFile)) or 0,
        "safetensors_references": db.scalar(select(func.count()).select_from(ModelFile).where(weight_filter)) or 0,
        "safetensors_missing_size": db.scalar(select(func.count()).select_from(ModelFile).where(weight_filter, ModelFile.size_bytes == 0)) or 0,
        "safetensors_headers_pending": db.scalar(select(func.count()).select_from(ModelFile).where(weight_filter, ModelFile.metadata_json.notilike("%safetensors_header_inspected%true%"), ModelFile.metadata_json.notilike("%gated_or_unauthorized%"))) or 0,
        "safetensors_access_restricted": db.scalar(select(func.count()).select_from(ModelFile).where(weight_filter, ModelFile.metadata_json.ilike("%gated_or_unauthorized%"))) or 0,
        "tensors": db.scalar(select(func.count()).select_from(TensorRecord)) or 0,
        "architecture_profiles": db.scalar(select(func.count()).select_from(ArchitectureProfile)) or 0,
        "moe_profiles_missing_top_k": db.scalar(select(func.count()).select_from(ArchitectureProfile).where(ArchitectureProfile.num_experts.is_not(None), ArchitectureProfile.experts_per_token.is_(None))) or 0,
        "sources": db.scalar(select(func.count()).select_from(Source)) or 0,
        "documents": db.scalar(select(func.count()).select_from(ResearchDocument)) or 0,
        "empty_documents": db.scalar(select(func.count()).select_from(ResearchDocument).where(empty_document)) or 0,
        "findings": db.scalar(select(func.count()).select_from(EvidenceFinding)) or 0,
        "experiments": db.scalar(select(func.count()).select_from(Experiment)) or 0,
        "benchmarks": db.scalar(select(func.count()).select_from(BenchmarkResult)) or 0,
        "latest_run": {"id": latest.id, "status": latest.status, "started_at": latest.started_at,
                       "finished_at": latest.finished_at, "bytes_added": latest.bytes_added} if latest else None,
        "database_bytes": database_bytes(db),
        "storage_budget_bytes": settings.storage_budget_bytes,
    }


@app.get("/api/models")
def models(limit: int = 100, offset: int = 0, db: Session = Depends(get_db)):
    rows = db.scalars(select(ModelRecord).order_by(ModelRecord.generation.desc(), ModelRecord.model_id).offset(max(0, offset)).limit(min(max(1, limit), 500))).all()
    return [{"model_id": x.model_id, "generation": x.generation, "variant": x.variant,
             "license": x.license, "downloads": x.downloads, "likes": x.likes,
             "last_modified": x.last_modified, "source_url": x.source_url} for x in rows]


@app.get("/api/architectures")
def architectures(limit: int = 100, db: Session = Depends(get_db)):
    tensor_stats = (
        select(
            ModelFile.model_id.label("model_id"),
            func.count(TensorRecord.id).label("tensor_count"),
            func.coalesce(func.sum(TensorRecord.estimated_parameters), 0).label("tensor_parameter_sum"),
        )
        .join(TensorRecord, TensorRecord.model_file_id == ModelFile.id)
        .group_by(ModelFile.model_id)
        .subquery()
    )
    query = (
        select(ArchitectureProfile, ModelRecord.model_id, tensor_stats.c.tensor_count,
               tensor_stats.c.tensor_parameter_sum)
        .join(ModelRecord, ModelRecord.id == ArchitectureProfile.model_id)
        .outerjoin(tensor_stats, tensor_stats.c.model_id == ModelRecord.id)
        .order_by(ModelRecord.generation.desc(), ModelRecord.model_id)
        .limit(min(limit, 500))
    )
    rows = db.execute(query).all()
    return [{
        "model_id": model_id,
        "model_type": profile.model_type,
        "architectures": profile.architectures_json,
        "hidden_size": profile.hidden_size,
        "layers": profile.num_hidden_layers,
        "intermediate_size": profile.intermediate_size,
        "attention_heads": profile.num_attention_heads,
        "key_value_heads": profile.num_key_value_heads,
        "head_dim": profile.head_dim,
        "vocab_size": profile.vocab_size,
        "context_length": profile.max_position_embeddings,
        "sliding_window": profile.sliding_window,
        "rope_theta": profile.rope_theta,
        "activation": profile.hidden_activation,
        "norm_epsilon": profile.norm_epsilon,
        "experts": profile.num_experts,
        "experts_per_token": profile.experts_per_token,
        "tie_word_embeddings": profile.tie_word_embeddings,
        "vision_config": profile.vision_config_json,
        "audio_config": profile.audio_config_json,
        "config_parameter_estimate": profile.estimated_total_parameters,
        "active_parameter_estimate": profile.estimated_active_parameters,
        "tensor_count": tensor_count or 0,
        "tensor_parameter_sum": tensor_parameter_sum or 0,
        "parsed_at": profile.parsed_at.isoformat() if profile.parsed_at else None,
    } for profile, model_id, tensor_count, tensor_parameter_sum in rows]


@app.get("/api/models/{model_pk}/architecture")
def model_architecture(model_pk: int, db: Session = Depends(get_db)):
    model = db.get(ModelRecord, model_pk)
    if model is None:
        raise HTTPException(404, "Model not found")
    profile = db.scalar(select(ArchitectureProfile).where(ArchitectureProfile.model_id == model.id))
    if profile is None:
        raise HTTPException(404, "Architecture configuration not ingested")
    return {
        "model_id": model.model_id,
        "model_type": profile.model_type,
        "architectures": profile.architectures_json,
        "config": profile.config_json,
        "hidden_size": profile.hidden_size,
        "layers": profile.num_hidden_layers,
        "intermediate_size": profile.intermediate_size,
        "attention_heads": profile.num_attention_heads,
        "key_value_heads": profile.num_key_value_heads,
        "head_dim": profile.head_dim,
        "vocab_size": profile.vocab_size,
        "context_length": profile.max_position_embeddings,
        "sliding_window": profile.sliding_window,
        "rope_theta": profile.rope_theta,
        "activation": profile.hidden_activation,
        "norm_epsilon": profile.norm_epsilon,
        "experts": profile.num_experts,
        "experts_per_token": profile.experts_per_token,
        "vision_config": profile.vision_config_json,
        "audio_config": profile.audio_config_json,
        "config_parameter_estimate": profile.estimated_total_parameters,
        "active_parameter_estimate": profile.estimated_active_parameters,
        "parsed_at": profile.parsed_at.isoformat() if profile.parsed_at else None,
    }


@app.get("/api/documents")
def documents(limit: int = 100, offset: int = 0, kind: str | None = None, db: Session = Depends(get_db)):
    query = select(ResearchDocument).order_by(ResearchDocument.created_at.desc())
    if kind:
        query = query.where(ResearchDocument.document_kind == kind)
    rows = db.scalars(query.offset(max(0, offset)).limit(min(max(1, limit), 500))).all()
    return [{"id": x.id, "title": x.title, "kind": x.document_kind,
             "authors": x.authors, "published_at": x.published_at,
             "text_bytes": x.text_bytes, "source_url": x.source.canonical_url} for x in rows]


@app.get("/api/documents/{document_pk}")
def document_detail(document_pk: int, db: Session = Depends(get_db)):
    record = db.get(ResearchDocument, document_pk)
    if record is None:
        raise HTTPException(404, "Document not found")
    return {"id": record.id, "title": record.title, "kind": record.document_kind,
            "authors": record.authors, "published_at": record.published_at,
            "abstract": record.abstract, "full_text": record.full_text,
            "metadata": record.metadata_json, "source_url": record.source.canonical_url,
            "text_sha256": record.text_sha256}


@app.get("/api/model-files/{file_pk}")
def model_file_detail(file_pk: int, db: Session = Depends(get_db)):
    record = db.get(ModelFile, file_pk)
    if record is None:
        raise HTTPException(404, "Model file not found")
    return {"id": record.id, "model_id": record.model.model_id, "path": record.path,
            "type": record.file_type, "size_bytes": record.size_bytes, "sha256": record.sha256,
            "content": record.content_text, "metadata": record.metadata_json,
            "source_url": record.source_url}


@app.get("/api/models/{model_pk}")
def model_detail(model_pk: int, db: Session = Depends(get_db)):
    record = db.get(ModelRecord, model_pk)
    if record is None:
        raise HTTPException(404, "Model not found")
    files = db.scalars(select(ModelFile).where(ModelFile.model_id == record.id).order_by(ModelFile.path)).all()
    return {
        "model": {"id": record.id, "model_id": record.model_id, "generation": record.generation,
                  "revision": record.revision, "variant": record.variant, "license": record.license,
                  "metadata": record.raw_metadata, "source_url": record.source_url},
        "files": [{"id": f.id, "path": f.path, "type": f.file_type, "size_bytes": f.size_bytes,
                   "sha256": f.sha256, "metadata": f.metadata_json, "source_url": f.source_url}
                  for f in files],
    }


@app.get("/api/tensors")
def tensors(model_pk: int | None = None, limit: int = 500, offset: int = 0, db: Session = Depends(get_db)):
    query = select(TensorRecord, ModelFile, ModelRecord).join(ModelFile, TensorRecord.model_file_id == ModelFile.id).join(
        ModelRecord, ModelFile.model_id == ModelRecord.id)
    if model_pk is not None:
        query = query.where(ModelRecord.id == model_pk)
    rows = db.execute(query.offset(max(0, offset)).limit(min(max(1, limit), 5000))).all()
    return [{"model_id": model.model_id, "file": file.path, "tensor": tensor.tensor_name,
             "dtype": tensor.dtype, "shape": tensor.shape_json,
             "estimated_parameters": tensor.estimated_parameters, "byte_offsets": tensor.byte_offsets_json}
            for tensor, file, model in rows]


@app.get("/api/sources")
def sources(limit: int = 100, source_type: str | None = None, db: Session = Depends(get_db)):
    query = select(Source).order_by(Source.last_checked_at.desc())
    if source_type:
        query = query.where(Source.source_type == source_type)
    rows = db.scalars(query.limit(min(limit, 500))).all()
    return [{"id": x.id, "url": x.canonical_url, "type": x.source_type, "publisher": x.publisher,
             "http_status": x.http_status, "content_bytes": x.content_bytes,
             "sha256": x.content_sha256, "last_checked_at": x.last_checked_at}
            for x in rows]


@app.get("/api/findings")
def findings(limit: int = 100, evidence_class: str | None = None, db: Session = Depends(get_db)):
    query = select(EvidenceFinding).order_by(EvidenceFinding.observed_at.desc())
    if evidence_class:
        query = query.where(EvidenceFinding.evidence_class == evidence_class)
    rows = db.scalars(query.limit(min(limit, 500))).all()
    return [{"id": x.id, "claim_key": x.claim_key, "claim": x.claim,
             "evidence_class": x.evidence_class, "evidence_url": x.evidence_url,
             "excerpt": x.excerpt, "rationale": x.rationale, "observed_at": x.observed_at}
            for x in rows]


@app.get("/api/experiments")
def experiments(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.scalars(select(Experiment).order_by(Experiment.created_at.desc()).limit(min(limit, 500))).all()
    return [{"id": x.id, "model_id": x.model_id, "key": x.experiment_key,
             "type": x.experiment_type, "status": x.status, "hypothesis": x.hypothesis,
             "protocol": x.protocol_json, "environment": x.environment_json,
             "result_summary": x.result_summary, "artifact_uri": x.artifact_uri}
            for x in rows]


@app.get("/api/experiments/{experiment_pk}")
def experiment_detail(experiment_pk: int, db: Session = Depends(get_db)):
    record = db.get(Experiment, experiment_pk)
    if record is None:
        raise HTTPException(404, "Experiment not found")
    return {
        "id": record.id,
        "key": record.experiment_key,
        "type": record.experiment_type,
        "status": record.status,
        "hypothesis": record.hypothesis,
        "protocol": record.protocol_json,
        "environment": record.environment_json,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "result_summary": record.result_summary,
        "artifact_uri": record.artifact_uri,
    }


@app.post("/api/experiments/run")
def execute_experiments(authorization: str | None = Header(default=None),
                        db: Session = Depends(get_db)):
    authorize(authorization)
    from app.services.experiments import run_experiments
    return {"results": run_experiments(db, force=True)}


@app.get("/api/benchmarks")
def benchmarks(limit: int = 200, model_pk: int | None = None, db: Session = Depends(get_db)):
    query = select(BenchmarkResult).order_by(BenchmarkResult.run_at.desc())
    if model_pk is not None:
        query = query.where(BenchmarkResult.model_id == model_pk)
    rows = db.scalars(query.limit(min(limit, 1000))).all()
    return [{"id": x.id, "model_id": x.model_id, "experiment_id": x.experiment_id,
             "benchmark": x.benchmark_name, "task": x.task, "metric": x.metric,
             "value": x.value, "unit": x.unit, "sample_count": x.sample_count,
             "source_url": x.source_url, "run_at": x.run_at}
            for x in rows]


@app.get("/api/search")
def search(q: str, limit: int = 30, db: Session = Depends(get_db)):
    term = f"%{q.strip()}%"
    if not q.strip():
        raise HTTPException(400, "Search query cannot be empty")
    docs = db.scalars(select(ResearchDocument).where(or_(ResearchDocument.title.ilike(term),
        ResearchDocument.abstract.ilike(term), ResearchDocument.full_text.ilike(term))).limit(min(limit, 100))).all()
    models_found = db.scalars(select(ModelRecord).where(ModelRecord.model_id.ilike(term)).limit(min(limit, 100))).all()
    return {"documents": [{"id": d.id, "title": d.title, "kind": d.document_kind,
                           "source_url": d.source.canonical_url} for d in docs],
            "models": [{"id": m.id, "model_id": m.model_id, "source_url": m.source_url} for m in models_found]}


@app.get("/api/runs")
def runs(limit: int = 20, db: Session = Depends(get_db)):
    rows = db.scalars(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(min(limit, 100))).all()
    return [{"id": x.id, "status": x.status, "trigger": x.trigger,
             "started_at": x.started_at, "finished_at": x.finished_at,
             "models_seen": x.models_seen, "files_seen": x.files_seen,
             "documents_seen": x.documents_seen, "summary": x.summary,
             "errors": x.errors_json} for x in rows]


def _background_ingest(trigger: str) -> None:
    with SessionLocal() as session:
        run_ingestion(session, trigger=trigger)


@app.post("/api/ingest", status_code=202)
def ingest(background_tasks: BackgroundTasks, authorization: str | None = Header(default=None)):
    authorize(authorization)
    background_tasks.add_task(_background_ingest, "api")
    return {"status": "queued", "message": "Ingestion accepted; poll /api/runs for progress."}


@app.post("/api/experiments", status_code=201)
def create_experiment(payload: ExperimentInput, authorization: str | None = Header(default=None),
                      db: Session = Depends(get_db)):
    authorize(authorization)
    if payload.model_id is not None and db.get(ModelRecord, payload.model_id) is None:
        raise HTTPException(404, "Model not found")
    record = Experiment(model_id=payload.model_id, experiment_key=payload.experiment_key,
                        experiment_type=payload.experiment_type, hypothesis=payload.hypothesis,
                        protocol_json=json.dumps(payload.protocol), environment_json=json.dumps(payload.environment),
                        status=payload.status)
    db.add(record)
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(409, f"Experiment could not be created: {type(exc).__name__}")
    db.refresh(record)
    return {"id": record.id, "experiment_key": record.experiment_key, "status": record.status}


@app.post("/api/benchmarks", status_code=201)
def create_benchmark(payload: BenchmarkInput, authorization: str | None = Header(default=None),
                     db: Session = Depends(get_db)):
    authorize(authorization)
    if db.get(ModelRecord, payload.model_id) is None:
        raise HTTPException(404, "Model not found")
    if payload.experiment_id is not None and db.get(Experiment, payload.experiment_id) is None:
        raise HTTPException(404, "Experiment not found")
    record = BenchmarkResult(model_id=payload.model_id, experiment_id=payload.experiment_id,
                             benchmark_name=payload.benchmark_name, task=payload.task, split=payload.split,
                             metric=payload.metric, value=payload.value, unit=payload.unit,
                             sample_count=payload.sample_count, configuration_json=json.dumps(payload.configuration),
                             source_url=payload.source_url)
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"id": record.id, "benchmark": record.benchmark_name, "metric": record.metric, "value": record.value}


@app.post("/api/findings", status_code=201)
def create_finding(payload: FindingInput, authorization: str | None = Header(default=None),
                   db: Session = Depends(get_db)):
    authorize(authorization)
    allowed = {"verified", "officially_documented", "experimentally_observed", "inferred", "unknown"}
    if payload.evidence_class not in allowed:
        raise HTTPException(422, f"evidence_class must be one of {sorted(allowed)}")
    record = EvidenceFinding(claim_key=payload.claim_key, claim=payload.claim,
                             evidence_class=payload.evidence_class, evidence_url=payload.evidence_url,
                             excerpt=payload.excerpt, rationale=payload.rationale)
    db.add(record)
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(409, f"Finding already exists or could not be saved: {type(exc).__name__}")
    db.refresh(record)
    return {"id": record.id, "claim_key": record.claim_key, "evidence_class": record.evidence_class}


@app.get("/api/research/overview")
def research_overview(db: Session = Depends(get_db)):
    latest = db.scalar(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1))
    return {
        "project": "Gemma Research Atlas",
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "evidence_policy": ["verified", "officially_documented", "experimentally_observed", "inferred", "unknown"],
        "scope": "Public Gemma model metadata, configurations, tensor headers, source documents, implementation references and research experiments. Does not imply access to private training data or full remote weight payloads.",
        "counts": {
            "models": db.scalar(select(func.count()).select_from(ModelRecord)) or 0,
            "sources": db.scalar(select(func.count()).select_from(Source)) or 0,
            "documents": db.scalar(select(func.count()).select_from(ResearchDocument)) or 0,
            "architectures": db.scalar(select(func.count()).select_from(ArchitectureProfile)) or 0,
            "model_files": db.scalar(select(func.count()).select_from(ModelFile)) or 0,
            "tensors": db.scalar(select(func.count()).select_from(TensorRecord)) or 0,
            "findings": db.scalar(select(func.count()).select_from(EvidenceFinding)) or 0,
            "experiments": db.scalar(select(func.count()).select_from(Experiment)) or 0,
            "benchmarks": db.scalar(select(func.count()).select_from(BenchmarkResult)) or 0,
            "ingestion_runs": db.scalar(select(func.count()).select_from(IngestionRun)) or 0,
        },
        "storage": {"database_bytes": database_bytes(db), "budget_bytes": settings.storage_budget_bytes},
        "latest_ingestion": {"id": latest.id, "status": latest.status, "started_at": latest.started_at,
                             "finished_at": latest.finished_at, "bytes_added": latest.bytes_added} if latest else None,
        "links": {name: f"/api/{name}" for name in ["stats", "quality", "models", "architectures", "tensors", "documents", "sources", "findings", "experiments", "benchmarks", "runs"]},
        "limits": {"default_list_limit": 100, "max_tensors_per_request": 5000, "export_is_curated_not_a_database_backup": True},
    }


@app.get("/api/research/export")
def research_export(db: Session = Depends(get_db)):
    # Curated read-only export; full document text and model-file contents remain available via detail endpoints.
    return {
        "schema_version": "1.0",
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "overview": research_overview(db),
        "models": models(500, 0, db),
        "architectures": architectures(500, db),
        "documents": documents(500, 0, None, db),
        "sources": sources(500, None, db),
        "findings": findings(500, None, db),
        "experiments": experiments(500, db),
        "benchmarks": benchmarks(1000, None, db),
        "runs": runs(100, db),
        "tensors": tensors(None, 5000, 0, db),
        "export_notes": [
            "This is a bounded research export, not a byte-for-byte PostgreSQL backup.",
            "Full document text is available through /api/documents/{id}.",
            "Tensor inventory is capped at 5,000 rows per export; use model_pk filters and /api/tensors for scoped retrieval.",
            "All claims must retain their evidence class and source URL.",
        ],
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return HTMLResponse(f"""<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{settings.app_name}</title><style>
    body{{font:15px system-ui;background:#0b1020;color:#e8edf7;margin:0}}main{{max-width:1050px;margin:40px auto;padding:0 20px}}h1{{font-size:30px}}.muted{{color:#9caac2}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}.card{{background:#151d31;border:1px solid #27344f;border-radius:14px;padding:18px}}.num{{font-size:27px;font-weight:700}}a{{color:#8bb8ff}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}button{{background:#dce8ff;border:0;border-radius:9px;padding:10px 14px;font-weight:700;cursor:pointer}}
    </style></head><body><main><p class='muted'>INDEPENDENT MODEL RESEARCH / EVIDENCE REGISTRY</p><h1>Gemma Inspector</h1><p class='muted'>Model catalogue, technical artifacts, source documents and ingestion status.</p><div class='grid'><div class='card'><div class='muted'>Models</div><div id='models' class='num'>—</div></div><div class='card'><div class='muted'>Sources</div><div id='sources' class='num'>—</div></div><div class='card'><div class='muted'>Documents</div><div id='docs' class='num'>—</div></div><div class='card'><div class='muted'>Architecture profiles</div><div id='architectures' class='num'>—</div></div><div class='card'><div class='muted'>Storage used</div><div id='storage' class='num'>—</div></div></div><section class='card' style='margin-top:16px'><h2>Research experiments</h2><pre id='experiments'>Loading…</pre></section><section class='card' style='margin-top:16px'><h2>Latest ingestion runs</h2><pre id='runs'>Loading…</pre></section><p class='muted'>API: <a href='/docs'>OpenAPI documentation</a> · <a href='/api/models'>Model catalogue</a> · <a href='/api/documents'>Research documents</a></p></main><script>async function load(){{const s=await fetch('/api/stats').then(r=>r.json());document.getElementById('models').textContent=s.models;document.getElementById('sources').textContent=s.sources;document.getElementById('docs').textContent=s.documents;document.getElementById('architectures').textContent=s.architectures;document.getElementById('storage').textContent=(s.database_bytes/1048576).toFixed(1)+' MB / '+(s.storage_budget_bytes/1048576).toFixed(0)+' MB';const r=await fetch('/api/runs').then(r=>r.json());document.getElementById('runs').textContent=JSON.stringify(r.slice(0,8),null,2);const e=await fetch('/api/experiments').then(r=>r.json());document.getElementById('experiments').textContent=JSON.stringify(e,null,2)}}load();setInterval(load,60000)</script></body></html>""")
