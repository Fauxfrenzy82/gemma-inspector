from datetime import datetime, timezone
from sqlalchemy.orm import Session
import json
from sqlalchemy import select
from app.models import IngestionRun, Experiment, ModelRecord
from app.collectors.huggingface import HuggingFaceCollector
from app.collectors.webdocs import WebDocsCollector
from app.collectors.arxiv import ArxivCollector
from app.collectors.github import GitHubCollector
from app.services.storage import database_bytes


def ensure_research_backlog(db: Session) -> None:
    """Persist explicit, honest experiment plans; never fabricate completed results."""
    model = db.scalar(select(ModelRecord).where(ModelRecord.model_id == "google/gemma-4-26B-A4B-it"))
    plans = [
        ("gemma4-26b-a4b-forward-graph-v1", "static_graph_reconstruction",
         "Can every checkpoint tensor group be mapped to an implementation operator and dependency edge?",
         ["Map tensor names to module parameters", "Trace forward-call dependencies", "Record unresolved edges"],
         "CPU-only source and checkpoint metadata analysis; no weight payload download."),
        ("gemma4-26b-a4b-moe-routing-v1", "moe_routing_reconstruction",
         "Can router scoring, top-k selection, normalization and expert dispatch be reconstructed from source and config?",
         ["Locate router implementation", "Map 128 expert parameter groups", "Verify top-k and combine semantics"],
         "CPU-only source analysis; dynamic activation capture remains a later phase."),
        ("gemma4-multimodal-pathways-v1", "multimodal_pathway_reconstruction",
         "Can vision and audio input paths be traced through modality encoders and projection interfaces?",
         ["Inventory processor artifacts", "Map modality encoder tensors", "Trace projection and fusion operations"],
         "Static artifact and implementation analysis; GPU not required."),
        ("gemma4-variant-differential-v1", "architecture_differential",
         "Which architecture and tensor-level changes distinguish the five principal Gemma 4 variants?",
         ["Normalize all five configs", "Compare layer schedules and dimensions", "Compare tensor-name families"],
         "CPU-only database and source analysis."),
        ("gemma-checkpoint-integrity-v1", "checkpoint_integrity",
         "Do every accessible checkpoint header, shard index, tensor offset and parameter count agree?",
         ["Retry failed header inspections", "Validate offsets and shapes", "Cross-check shard index mappings"],
         "Range requests only; do not download weight payloads."),
    ]
    for key, kind, hypothesis, steps, environment in plans:
        existing = db.scalar(select(Experiment).where(Experiment.experiment_key == key))
        if existing is None:
            db.add(Experiment(model_id=model.id if model else None, experiment_key=key,
                experiment_type=kind, hypothesis=hypothesis,
                protocol_json=json.dumps({"steps": steps, "acceptance": "Every conclusion must link to source artifacts and preserve unknowns."}),
                environment_json=json.dumps({"execution": "static-analysis", "gpu_required": False,
                                              "weights_downloaded": False, "notes": environment}),
                status="planned"))
    db.commit()


def run_ingestion(db: Session, trigger: str = "manual") -> IngestionRun:
    bytes_before = database_bytes(db)
    ensure_research_backlog(db)
    run = IngestionRun(trigger=trigger, status="running")
    run.errors = []  # transient collector accumulator; persisted as JSON below
    db.add(run)
    db.commit()
    db.refresh(run)
    for collector in (WebDocsCollector(), HuggingFaceCollector(), GitHubCollector(), ArxivCollector()):
        try:
            collector.ingest(db, run)
        except Exception as exc:
            run.errors.append(f"{collector.__class__.__name__}: {type(exc).__name__}: {exc}")
    run.finished_at = datetime.now(timezone.utc)
    run.status = "completed_with_errors" if run.errors else "completed"
    run.errors_json = __import__("json").dumps(run.errors, ensure_ascii=False)
    bytes_after = database_bytes(db)
    run.bytes_added = max(0, bytes_after - bytes_before)
    run.summary = (f"models={run.models_seen}; files={run.files_seen}; documents={run.documents_seen}; "
                   f"bytes_added={run.bytes_added}; database_bytes={bytes_after}")
    db.commit()
    db.refresh(run)
    return run
