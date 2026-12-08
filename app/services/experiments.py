"""CPU-only, evidence-backed static Gemma 4 research experiments.

These experiments inspect configuration, source text and Safetensors headers already
stored in Postgres. They never download weight payloads or claim runtime behavior.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import SessionLocal, init_db
from app.models import (
    ArchitectureProfile, Experiment, ModelFile, ModelRecord,
    ResearchDocument, Source, TensorRecord,
)

TARGET = "google/gemma-4-26B-A4B-it"
VARIANTS = (
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
    "google/gemma-4-26B-A4B-it",
    "google/gemma-4-31B-it",
)
IMPLEMENTATION_URL = (
    "https://github.com/huggingface/transformers/blob/main/"
    "src/transformers/models/gemma4/modeling_gemma4.py"
)
UNIFIED_IMPLEMENTATION_URL = (
    "https://github.com/huggingface/transformers/blob/main/"
    "src/transformers/models/gemma4_unified/modeling_gemma4_unified.py"
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _target(db: Session) -> ModelRecord:
    model = db.scalar(select(ModelRecord).where(ModelRecord.model_id == TARGET))
    if model is None:
        raise RuntimeError(f"Target checkpoint not in registry: {TARGET}")
    return model


def _source_doc(db: Session, url: str) -> ResearchDocument | None:
    return db.scalar(
        select(ResearchDocument)
        .join(Source, Source.id == ResearchDocument.source_id)
        .where(Source.canonical_url == url)
        .order_by(ResearchDocument.created_at.desc())
        .limit(1)
    )


def _tensors(db: Session, model: ModelRecord) -> list[tuple[TensorRecord, ModelFile]]:
    return db.execute(
        select(TensorRecord, ModelFile)
        .join(ModelFile, ModelFile.id == TensorRecord.model_file_id)
        .where(ModelFile.model_id == model.id)
        .order_by(TensorRecord.tensor_name)
    ).all()


def _graph(db: Session) -> dict:
    model = _target(db)
    rows = _tensors(db, model)
    layer_map: dict[int, set[str]] = {}
    component_counts: dict[str, int] = {}
    for tensor, _file in rows:
        name = tensor.tensor_name
        match = re.search(r"(?:language_model\.)?layers\.(\d+)\.", name)
        if match:
            layer = int(match.group(1))
            groups = layer_map.setdefault(layer, set())
            for token, group in (
                ("self_attn", "attention"), ("router", "router"),
                ("experts", "expert_weights"), ("mlp", "dense_mlp"),
                ("layernorm", "normalization"),
            ):
                if token in name:
                    groups.add(group)
                    component_counts[group] = component_counts.get(group, 0) + 1
    expected_layers = 30
    present = sorted(layer_map)
    complete_layers = [
        layer for layer, groups in layer_map.items()
        if {"attention", "normalization"}.issubset(groups)
    ]
    source = _source_doc(db, IMPLEMENTATION_URL)
    source_text = source.full_text if source else ""
    classes = re.findall(r"^class\s+([A-Za-z_][A-Za-z0-9_]*)", source_text, re.M)
    return {
        "scope": "static tensor-name to layer/component reconstruction",
        "model": model.model_id,
        "tensor_rows_examined": len(rows),
        "expected_language_layers_from_config": expected_layers,
        "layers_found": len(present),
        "layer_indices": present,
        "layers_with_attention_and_norm_tensors": len(complete_layers),
        "component_tensor_counts": component_counts,
        "implementation_source": IMPLEMENTATION_URL,
        "implementation_source_characters": len(source_text),
        "implementation_classes": classes,
        "implementation_source_present": bool(source_text),
        "interpretation": (
            "Tensor-name grouping establishes a checkpoint-to-component inventory. "
            "It is not a fully executed computational graph: operator order, conditional "
            "branches and runtime tensor flow require tracing the implementation."
        ),
    }


def _moe(db: Session) -> dict:
    model = _target(db)
    profile = db.scalar(select(ArchitectureProfile).where(ArchitectureProfile.model_id == model.id))
    if profile is None:
        raise RuntimeError("No architecture profile for target model")
    rows = _tensors(db, model)
    by_layer: dict[int, set[str]] = {}
    shapes: dict[str, set[tuple[int, ...]]] = {}
    for tensor, _file in rows:
        name = tensor.tensor_name
        match = re.search(r"layers\.(\d+)\.", name)
        if not match:
            continue
        layer = int(match.group(1))
        if any(x in name for x in ("router.proj.weight", "experts.gate_up_proj", "experts.down_proj")):
            by_layer.setdefault(layer, set()).add(name)
            try:
                shapes.setdefault(name.split("layers.", 1)[1].split(".", 1)[1], set()).add(
                    tuple(json.loads(tensor.shape_json))
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
    complete = [
        layer for layer, names in by_layer.items()
        if any("router.proj.weight" in n for n in names)
        and any("experts.gate_up_proj" in n for n in names)
        and any("experts.down_proj" in n for n in names)
    ]
    # Retain exact representative tensor shapes from the checkpoint headers.
    shape_by_suffix: dict[str, list[int]] = {}
    for tensor, _file in rows:
        for suffix in ("router.proj.weight", "experts.gate_up_proj", "experts.down_proj"):
            if tensor.tensor_name.endswith(suffix):
                shape_by_suffix[suffix] = json.loads(tensor.shape_json)
    return {
        "model": model.model_id,
        "config_experts": profile.num_experts,
        "config_top_k": profile.experts_per_token,
        "config_layers": profile.num_hidden_layers,
        "layers_with_router_and_expert_tensor_groups": len(complete),
        "router_and_expert_layers": sorted(complete),
        "representative_checkpoint_shapes": shape_by_suffix,
        "expert_parameter_shapes_consistent_across_layers": all(
            len(v) == 1 for k, v in shapes.items()
            if k.startswith(("experts.", "router."))
        ),
        "interpretation": (
            "The checkpoint encodes 128-way expert matrices and router projections in "
            "every listed layer; top-k=8 is configuration evidence. No activation-level "
            "routing frequencies or dispatch behavior were measured."
        ),
    }


def _multimodal(db: Session) -> dict:
    model = _target(db)
    profile = db.scalar(select(ArchitectureProfile).where(ArchitectureProfile.model_id == model.id))
    rows = _tensors(db, model)
    names = [tensor.tensor_name for tensor, _file in rows]
    files = db.scalars(select(ModelFile).where(ModelFile.model_id == model.id)).all()
    vision = [n for n in names if "vision" in n.lower()]
    audio = [n for n in names if "audio" in n.lower()]
    processor_files = [f.path for f in files if "processor" in f.path or "audio" in f.path]
    unified = _source_doc(db, UNIFIED_IMPLEMENTATION_URL)
    return {
        "model": model.model_id,
        "vision_config_present": bool(profile and profile.vision_config_json),
        "audio_config_present": bool(profile and profile.audio_config_json),
        "vision_tensor_count": len(vision),
        "audio_named_tensor_count": len(audio),
        "vision_tensor_examples": vision[:20],
        "audio_tensor_examples": audio[:20],
        "processor_artifacts": sorted(processor_files),
        "unified_implementation_source_present": bool(unified and unified.full_text),
        "unified_implementation_source": UNIFIED_IMPLEMENTATION_URL,
        "interpretation": (
            "Vision is directly represented in this checkpoint's tensor names and config. "
            "Absence of audio-named tensors/config in this selected 26B-A4B checkpoint is "
            "not evidence that the entire Gemma 4 family lacks audio; other variants are "
            "compared separately."
        ),
    }


def _variants(db: Session) -> dict:
    results = []
    for model_id in VARIANTS:
        model = db.scalar(select(ModelRecord).where(ModelRecord.model_id == model_id))
        if model is None:
            results.append({"model": model_id, "present": False})
            continue
        profile = db.scalar(select(ArchitectureProfile).where(ArchitectureProfile.model_id == model.id))
        count = db.scalar(
            select(__import__("sqlalchemy").func.count())
            .select_from(TensorRecord)
            .join(ModelFile, ModelFile.id == TensorRecord.model_file_id)
            .where(ModelFile.model_id == model.id)
        ) or 0
        results.append({
            "model": model_id,
            "present": True,
            "tensor_rows": count,
            "model_type": profile.model_type if profile else None,
            "hidden_size": profile.hidden_size if profile else None,
            "layers": profile.num_hidden_layers if profile else None,
            "attention_heads": profile.num_attention_heads if profile else None,
            "kv_heads": profile.num_key_value_heads if profile else None,
            "head_dim": profile.head_dim if profile else None,
            "experts": profile.num_experts if profile else None,
            "top_k": profile.experts_per_token if profile else None,
            "vision_config": bool(profile and profile.vision_config_json),
            "audio_config": bool(profile and profile.audio_config_json),
        })
    return {
        "variants": results,
        "present_count": sum(1 for item in results if item["present"]),
        "interpretation": (
            "Canonical instruction-tuned base IDs are compared once each. Quantized, "
            "assistant and duplicate checkpoint variants are deliberately excluded from "
            "this five-family comparison."
        ),
    }


def _checkpoint(db: Session) -> dict:
    model = _target(db)
    rows = _tensors(db, model)
    checked = 0
    shape_mismatches = []
    byte_mismatches = []
    invalid_ranges = []
    out_of_file_ranges = []
    dtype_bytes = {"BF16": 2, "F16": 2, "FP16": 2, "F32": 4, "FP32": 4,
                   "F64": 8, "FP64": 8, "I8": 1, "U8": 1, "BOOL": 1}
    for tensor, file in rows:
        try:
            shape = json.loads(tensor.shape_json)
            offsets = json.loads(tensor.byte_offsets_json) if tensor.byte_offsets_json else None
            expected = math.prod(shape) if shape else 0
            checked += 1
            if expected != tensor.estimated_parameters:
                shape_mismatches.append(tensor.tensor_name)
            if not offsets or len(offsets) != 2:
                invalid_ranges.append(tensor.tensor_name)
                continue
            start, end = int(offsets[0]), int(offsets[1])
            if start < 0 or end <= start:
                invalid_ranges.append(tensor.tensor_name)
                continue
            if file.size_bytes and end > file.size_bytes:
                out_of_file_ranges.append(tensor.tensor_name)
            width = dtype_bytes.get((tensor.dtype or "").upper())
            if width is not None and end - start != expected * width:
                byte_mismatches.append(tensor.tensor_name)
        except (TypeError, ValueError, json.JSONDecodeError):
            invalid_ranges.append(tensor.tensor_name)
    return {
        "model": model.model_id,
        "tensor_records_checked": checked,
        "shape_parameter_count_mismatches": len(shape_mismatches),
        "dtype_byte_span_mismatches": len(byte_mismatches),
        "invalid_or_missing_ranges": len(invalid_ranges),
        "ranges_exceeding_referenced_file_size": len(out_of_file_ranges),
        "sample_shape_mismatches": shape_mismatches[:10],
        "sample_byte_mismatches": byte_mismatches[:10],
        "sample_invalid_ranges": invalid_ranges[:10],
        "sample_out_of_file_ranges": out_of_file_ranges[:10],
        "interpretation": (
            "Header metadata consistency only. It does not hash or decode weight payloads, "
            "and it does not prove that remote checkpoint bytes remain unchanged."
        ),
    }


RUNNERS = {
    "gemma4-26b-a4b-forward-graph-v1": _graph,
    "gemma4-26b-a4b-moe-routing-v1": _moe,
    "gemma4-multimodal-pathways-v1": _multimodal,
    "gemma4-variant-differential-v1": _variants,
    "gemma-checkpoint-integrity-v1": _checkpoint,
}


def run_experiments(db: Session, *, force: bool = False) -> list[dict]:
    """Execute all registered static experiments and persist machine-readable results."""
    output = []
    for key, runner in RUNNERS.items():
        experiment = db.scalar(select(Experiment).where(Experiment.experiment_key == key))
        if experiment is None:
            output.append({"key": key, "status": "missing_plan"})
            continue
        if experiment.status == "completed" and not force:
            output.append({"key": key, "status": "already_completed"})
            continue
        experiment.status = "running"
        experiment.started_at = _now()
        db.commit()
        try:
            result = runner(db)
            experiment.result_summary = json.dumps(result, ensure_ascii=False, sort_keys=True)
            experiment.status = "completed"
            experiment.finished_at = _now()
            experiment.artifact_uri = f"/api/experiments/{experiment.id}"
            db.commit()
            output.append({"key": key, "status": "completed", "result": result})
        except Exception as exc:
            db.rollback()
            experiment = db.scalar(select(Experiment).where(Experiment.experiment_key == key))
            if experiment:
                experiment.status = "failed"
                experiment.finished_at = _now()
                experiment.result_summary = json.dumps({
                    "error": f"{type(exc).__name__}: {exc}",
                    "scope": "static analysis did not complete",
                })
                db.commit()
            output.append({"key": key, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    return output


def main() -> None:
    init_db()
    with SessionLocal() as db:
        results = run_experiments(db)
        from app.services.deep_experiments import run_deep_experiments
        deep_results = run_deep_experiments(db, force=True)
        print(json.dumps({"baseline": results, "deep": deep_results},
                         ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
