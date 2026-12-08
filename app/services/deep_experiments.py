"""Deeper Gemma 4 research suite: source AST, index reconciliation, config/tensor
cross-checks, protocol analysis and deterministic numerical kernel experiments.

All numerical tests are explicitly synthetic. They validate mathematical invariants,
not the behavior of loaded Gemma weights.
"""
from __future__ import annotations

import ast
import json
import math
import re
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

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
BASE = "https://github.com/huggingface/transformers/blob/main/"
MODEL_SOURCE = BASE + "src/transformers/models/gemma4/modeling_gemma4.py"
CONFIG_SOURCE = BASE + "src/transformers/models/gemma4/configuration_gemma4.py"
UNIFIED_SOURCE = BASE + "src/transformers/models/gemma4_unified/modeling_gemma4_unified.py"
UNIFIED_PROCESSOR = BASE + "src/transformers/models/gemma4_unified/processing_gemma4_unified.py"
TEST_SOURCE = BASE + "tests/models/gemma4/test_modeling_gemma4.py"


def now():
    return datetime.now(timezone.utc)


def model(db, model_id=TARGET):
    return db.scalar(select(ModelRecord).where(ModelRecord.model_id == model_id))


def docs(db, url):
    return db.scalar(
        select(ResearchDocument).join(Source, Source.id == ResearchDocument.source_id)
        .where(Source.canonical_url == url)
        .order_by(ResearchDocument.created_at.desc()).limit(1)
    )


def files(db, record):
    return db.scalars(select(ModelFile).where(ModelFile.model_id == record.id)).all()


def tensors(db, record):
    return db.execute(
        select(TensorRecord, ModelFile)
        .join(ModelFile, ModelFile.id == TensorRecord.model_file_id)
        .where(ModelFile.model_id == record.id)
        .order_by(TensorRecord.tensor_name)
    ).all()


def json_file(db, record, path):
    row = db.scalar(select(ModelFile).where(
        ModelFile.model_id == record.id, ModelFile.path == path
    ))
    if not row or not row.content_text:
        return None
    try:
        return json.loads(row.content_text)
    except (ValueError, TypeError):
        return None


def source_ast(db, url):
    item = docs(db, url)
    if not item or not item.full_text:
        raise RuntimeError("Required implementation source missing: " + url)
    return item.full_text, ast.parse(item.full_text)


def _ast_structure(db):
    text, tree = source_ast(db, MODEL_SOURCE)
    classes, functions, methods, edges, imports = [], [], [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
        elif isinstance(node, ast.ClassDef):
            classes.append({"name": node.name, "line": node.lineno,
                            "bases": [ast.unparse(x) for x in node.bases]})
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append({"class": node.name, "method": child.name,
                                    "line": child.lineno,
                                    "args": [a.arg for a in child.args.args]})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({"name": node.name, "line": node.lineno})
    class_methods = {x["method"] for x in methods}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                edges.append(node.func.attr)
    from collections import Counter
    return {
        "source_url": MODEL_SOURCE, "source_characters": len(text),
        "classes": classes, "top_level_functions": functions,
        "method_count": len(methods), "methods": methods,
        "self_call_frequency": dict(Counter(edges)),
        "unresolved_self_calls": sorted(set(edges) - class_methods),
        "imports": sorted(set(imports)),
        "ast_parse": "success",
        "scope": "static Python syntax and intra-object call references; not runtime call tracing"
    }


def _source_test_map(db):
    model_text, model_tree = source_ast(db, MODEL_SOURCE)
    test_text, test_tree = source_ast(db, TEST_SOURCE)
    model_classes = [n.name for n in ast.walk(model_tree) if isinstance(n, ast.ClassDef)]
    test_classes = [n.name for n in ast.walk(test_tree) if isinstance(n, ast.ClassDef)]
    test_methods = [n.name for n in ast.walk(test_tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name.startswith("test_")]
    assertions = sum(
        1 for n in ast.walk(test_tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr.startswith("assert")
    ) + sum(1 for n in ast.walk(test_tree) if isinstance(n, ast.Assert))
    fixtures = sorted({n.id for n in ast.walk(test_tree)
                       if isinstance(n, ast.Name) and n.id in
                       {"config", "input_ids", "pixel_values", "attention_mask",
                        "model", "processor", "image", "video", "audio"}})
    source_names = set(model_classes)
    tested_names = {name for name in test_methods}
    return {
        "implementation_classes": model_classes,
        "test_classes": test_classes,
        "test_method_count": len(test_methods),
        "test_method_names": test_methods,
        "assert_statement_count": assertions,
        "recognized_test_fixture_symbols": fixtures,
        "source_and_test_bytes": len(model_text.encode()) + len(test_text.encode()),
        "note": "This is test-suite inventory, not a pass/fail result from executing upstream tests."
    }


def _index_reconciliation(db):
    record = model(db)
    index = json_file(db, record, "model.safetensors.index.json")
    if not index or not isinstance(index.get("weight_map"), dict):
        raise RuntimeError("Safetensors index metadata unavailable")
    weight_map = index["weight_map"]
    inventory = {t.tensor_name: f.path for t, f in tensors(db, record)}
    missing = sorted(set(weight_map) - set(inventory))
    extra = sorted(set(inventory) - set(weight_map))
    wrong_shard = sorted(
        name for name in set(weight_map) & set(inventory)
        if weight_map[name] != inventory[name]
    )
    shard_counts = {}
    for shard in weight_map.values():
        shard_counts[shard] = shard_counts.get(shard, 0) + 1
    return {
        "model": record.model_id,
        "index_tensor_names": len(weight_map),
        "inventory_tensor_names": len(inventory),
        "missing_from_inventory": len(missing),
        "extra_in_inventory": len(extra),
        "wrong_shard_assignments": len(wrong_shard),
        "index_shard_tensor_counts": shard_counts,
        "declared_total_parameters": index.get("metadata", {}).get("total_parameters"),
        "declared_total_size_bytes": index.get("metadata", {}).get("total_size"),
        "examples_missing": missing[:20], "examples_extra": extra[:20],
        "examples_wrong_shard": wrong_shard[:20],
        "interpretation": "Compares indexed tensor names and shard assignment to captured headers; no payload hashes."
    }


def _attention_geometry(db):
    record = model(db)
    profile = db.scalar(select(ArchitectureProfile).where(ArchitectureProfile.model_id == record.id))
    rows = tensors(db, record)
    by_layer = {}
    categories = {}
    for t, _f in rows:
        match = re.search(r"layers\.(\d+)\.", t.tensor_name)
        if not match:
            continue
        layer = int(match.group(1))
        name = t.tensor_name.lower()
        group = next((g for token, g in (
            ("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value"),
            ("o_proj", "output"), ("q_norm", "query_norm"), ("k_norm", "key_norm")
        ) if token in name), None)
        if group:
            by_layer.setdefault(layer, {})[group] = json.loads(t.shape_json)
            categories[group] = categories.get(group, 0) + 1
    expected = profile.num_hidden_layers if profile else None
    return {
        "config_layers": expected,
        "layers_with_attention_projection_metadata": len(by_layer),
        "layer_indices": sorted(by_layer),
        "projection_tensor_counts": categories,
        "representative_layers": {str(k): by_layer[k] for k in sorted(by_layer)[:3]},
        "config_geometry": {
            "hidden_size": profile.hidden_size, "attention_heads": profile.num_attention_heads,
            "kv_heads": profile.num_key_value_heads, "head_dim": profile.head_dim
        } if profile else None,
        "interpretation": "Shape-based geometry inventory; grouped-query and attention semantics require source-level interpretation."
    }


def _moe_parameter_accounting(db):
    record = model(db)
    profile = db.scalar(select(ArchitectureProfile).where(ArchitectureProfile.model_id == record.id))
    found = {}
    layer_count = {}
    for t, _f in tensors(db, record):
        if any(token in t.tensor_name for token in
               ("experts.gate_up_proj", "experts.down_proj", "router.proj.weight")):
            shape = json.loads(t.shape_json)
            if len(shape) >= 2:
                found[t.tensor_name] = shape
                match = re.search(r"layers\.(\d+)\.", t.tensor_name)
                if match:
                    category = ("router" if t.tensor_name.endswith("router.proj.weight")
                                else "gate_up_proj" if t.tensor_name.endswith("experts.gate_up_proj")
                                else "down_proj" if t.tensor_name.endswith("experts.down_proj")
                                else None)
                    if category:
                        layer_count.setdefault(int(match.group(1)), set()).add(category)
    complete = [i for i, names in layer_count.items()
                if {"gate_up_proj", "down_proj", "router"}.issubset(names)]
    def product(xs):
        out = 1
        for x in xs: out *= int(x)
        return out
    representative = {}
    exact_suffixes = {
        "gate_up_proj": "experts.gate_up_proj",
        "down_proj": "experts.down_proj",
        "router_proj": "router.proj.weight",
    }
    for label, suffix in exact_suffixes.items():
        candidates = [(t, f) for t, f in tensors(db, record)
                      if t.tensor_name.endswith(suffix)]
        if candidates:
            representative[label] = json.loads(candidates[0][0].shape_json)
    return {
        "config_experts": profile.num_experts if profile else None,
        "config_top_k": profile.experts_per_token if profile else None,
        "config_layers": profile.num_hidden_layers if profile else None,
        "layers_with_all_three_moe_tensor_families": len(complete),
        "representative_shapes": representative,
        "representative_tensor_elements": {k: product(v) for k, v in representative.items()},
        "expert_matrix_elements_all_experts_per_layer": sum(
            product(representative[k]) for k in ("gate_up_proj", "down_proj")
            if k in representative
        ),
        "expert_matrix_elements_per_expert_per_layer": (
            sum(product(representative[k]) for k in ("gate_up_proj", "down_proj")
                if k in representative) // profile.num_experts
            if profile and profile.num_experts else None
        ),
        "warning": "Element counts are shape arithmetic, not active-parameter counts or observed router usage."
    }


def _modality_protocol(db):
    record = model(db)
    config = json_file(db, record, "config.json") or {}
    tokenizer = json_file(db, record, "tokenizer_config.json") or {}
    template_row = db.scalar(select(ModelFile).where(
        ModelFile.model_id == record.id, ModelFile.path == "chat_template.jinja"))
    template = template_row.content_text if template_row else ""
    tokens = sorted(set(re.findall(r"<\|[^\n<>]{1,80}\|>|<[^\n<>]{1,80}>", template)))
    unified, tree = source_ast(db, UNIFIED_SOURCE)
    processor, p_tree = source_ast(db, UNIFIED_PROCESSOR)
    classes = sorted(n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
    processor_classes = sorted(n.name for n in ast.walk(p_tree) if isinstance(n, ast.ClassDef))
    token_keys = sorted(k for k in tokenizer if "token" in k.lower())
    modality_tokens = {k: v for k, v in tokenizer.items()
                       if any(x in k.lower() for x in ("image", "audio", "video", "boi", "boa"))}
    return {
        "config_modalities": {
            "vision_config_present": bool(config.get("vision_config")),
            "audio_config_present": bool(config.get("audio_config")),
            "image_token_id": config.get("image_token_id"),
            "audio_token_id": config.get("audio_token_id"),
            "video_token_id": config.get("video_token_id"),
        },
        "tokenizer_modality_tokens": modality_tokens,
        "chat_template_special_markers": tokens,
        "tokenizer_token_metadata_keys": token_keys,
        "unified_model_classes": classes,
        "processor_classes": processor_classes,
        "template_characters": len(template),
        "source_characters": len(unified) + len(processor),
        "interpretation": "Protocol and implementation inventory; does not prove successful end-to-end modality inference."
    }


def _variant_matrix(db):
    rows = []
    for model_id in VARIANTS:
        record = model(db, model_id)
        if not record:
            rows.append({"model": model_id, "present": False})
            continue
        cfg = json_file(db, record, "config.json") or {}
        text = cfg.get("text_config") or cfg
        vision, audio = cfg.get("vision_config"), cfg.get("audio_config")
        rows.append({
            "model": model_id, "present": True,
            "model_type": cfg.get("model_type"),
            "architectures": cfg.get("architectures"),
            "hidden_size": text.get("hidden_size"),
            "layers": text.get("num_hidden_layers"),
            "attention_heads": text.get("num_attention_heads"),
            "kv_heads": text.get("num_key_value_heads"),
            "experts": text.get("num_experts"),
            "top_k": text.get("experts_per_token"),
            "vision": bool(vision), "audio": bool(audio),
            "config_keys": sorted(cfg.keys())
        })
    return {"variant_matrix": rows, "present_variants": sum(x["present"] for x in rows)}



def _layer_schedule(db):
    record = model(db)
    config = json_file(db, record, "config.json") or {}
    text = config.get("text_config") or config
    layer_types = text.get("layer_types") or []
    from collections import Counter
    counts = Counter(layer_types)
    full = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
    sliding = [i for i, kind in enumerate(layer_types) if kind == "sliding_attention"]
    record_tensors = tensors(db, record)
    value_projection_layers = sorted({
        int(match.group(1)) for tensor, _file in record_tensors
        if tensor.tensor_name.endswith("v_proj.weight")
        for match in [re.search(r"layers\.(\d+)\.", tensor.tensor_name)]
        if match
    })
    missing_value_projection_layers = sorted(set(range(len(layer_types))) - set(value_projection_layers))
    implementation_doc = docs(db, MODEL_SOURCE)
    implementation_text = implementation_doc.full_text if implementation_doc else ""
    alternative_attention_source_present = (
        "config.attention_k_eq_v and not self.is_sliding" in implementation_text
        and "if not self.use_alternative_attention" in implementation_text
    )
    return {
        "configured_layers": text.get("num_hidden_layers"),
        "layer_type_entries": len(layer_types),
        "layer_type_counts": dict(counts),
        "full_attention_layer_indices": full,
        "sliding_attention_layer_indices": sliding,
        "full_attention_periodicity": (
            [full[i+1]-full[i] for i in range(len(full)-1)] if len(full)>1 else []
        ),
        "sliding_window": text.get("sliding_window"),
        "global_head_dim": text.get("global_head_dim"),
        "local_head_dim": text.get("head_dim"),
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "num_global_key_value_heads": text.get("num_global_key_value_heads"),
        "attention_k_eq_v": text.get("attention_k_eq_v"),
        "value_projection_layers": value_projection_layers,
        "missing_value_projection_layers": missing_value_projection_layers,
        "missing_value_projections_match_full_attention_layers": missing_value_projection_layers == full,
        "alternative_attention_semantics_found_in_implementation": alternative_attention_source_present,
        "rope_parameters": text.get("rope_parameters"),
        "config_layer_count_matches_schedule": len(layer_types) == text.get("num_hidden_layers"),
        "interpretation": "Layer schedule and rotary/head geometry are read from the stored model config, not inferred from runtime traces."
    }


def _numerical_invariants(_db):
    # Synthetic vectors/matrices only; no Gemma checkpoint weights are loaded.
    def softmax(xs):
        m = max(xs)
        ex = [math.exp(x - m) for x in xs]
        z = sum(ex)
        return [x / z for x in ex]
    def rmsnorm(xs, eps=1e-6):
        scale = math.sqrt(sum(x*x for x in xs) / len(xs) + eps)
        return [x / scale for x in xs]
    def rotate(x, y, theta):
        return (x*math.cos(theta)-y*math.sin(theta),
                x*math.sin(theta)+y*math.cos(theta))
    logits = [0.2, -1.3, 2.4, 0.7, 1.1]
    probs = softmax(logits)
    top_k = 2
    selected = sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:top_k]
    selected_mass = sum(probs[i] for i in selected)
    renorm = [probs[i]/selected_mass for i in selected]
    vectors = [[1.0, -2.0, 3.5], [0.01, 0.02, 0.03], [-4.0, 0.0, 2.0]]
    normed = [rmsnorm(v) for v in vectors]
    x, y, theta = 0.7, -1.2, 1.234
    xr, yr = rotate(x, y, theta)
    original_norm = x*x+y*y
    rotated_norm = xr*xr+yr*yr
    causal_rows = [[0.3, 0.8], [0.2, -0.1, 0.7]]
    causal = [softmax(row) for row in causal_rows]
    return {
        "scope": "synthetic deterministic mathematical kernel checks",
        "moe_softmax_sum": sum(probs),
        "moe_top_k": top_k, "moe_selected_indices": selected,
        "moe_selected_probability_mass": selected_mass,
        "moe_renormalized_top_k_sum": sum(renorm),
        "rmsnorm_output_rms": [math.sqrt(sum(x*x for x in row)/len(row)) for row in normed],
        "rope_rotation_norm_absolute_error": abs(original_norm-rotated_norm),
        "causal_attention_row_sums": [sum(row) for row in causal],
        "all_invariants_pass": (
            abs(sum(probs)-1.0) < 1e-12 and len(selected)==top_k
            and abs(sum(renorm)-1.0) < 1e-12
            and abs(original_norm-rotated_norm) < 1e-12
            and all(abs(sum(row)-1.0)<1e-12 for row in causal)
        ),
        "warning": "These are reference-math invariants, not measurements of Gemma's loaded forward pass."
    }


RUNNERS = {
    "gemma4-source-ast-call-structure-v1": _ast_structure,
    "gemma4-upstream-test-coverage-inventory-v1": _source_test_map,
    "gemma4-safetensors-index-reconciliation-v1": _index_reconciliation,
    "gemma4-attention-geometry-v1": _attention_geometry,
    "gemma4-moe-parameter-accounting-v1": _moe_parameter_accounting,
    "gemma4-multimodal-token-protocol-v1": _modality_protocol,
    "gemma4-five-variant-config-matrix-v1": _variant_matrix,
    "gemma4-layer-schedule-pattern-v1": _layer_schedule,
    "gemma4-numerical-kernel-invariants-v1": _numerical_invariants,
}


def seed_deep_experiments(db: Session):
    target = model(db)
    plans = {
        "gemma4-source-ast-call-structure-v1": ("source_ast", "Parse the full implementation and recover class/method structure and intra-object call references."),
        "gemma4-upstream-test-coverage-inventory-v1": ("test_inventory", "Inventory upstream tests and assertions to identify tested and untested implementation surfaces."),
        "gemma4-safetensors-index-reconciliation-v1": ("index_reconciliation", "Do index tensor names and shard assignments exactly match the stored checkpoint headers?"),
        "gemma4-attention-geometry-v1": ("attention_geometry", "Can attention projection geometry be reconciled layer-by-layer with the architecture profile?"),
        "gemma4-moe-parameter-accounting-v1": ("moe_parameter_accounting", "What is the exact expert matrix element count implied by checkpoint shapes and configuration?"),
        "gemma4-multimodal-token-protocol-v1": ("multimodal_protocol", "How do model config, tokenizer special tokens, chat template and unified processors fit together?"),
        "gemma4-five-variant-config-matrix-v1": ("variant_matrix", "What configuration differences exist across the five principal Gemma 4 variants?"),
        "gemma4-layer-schedule-pattern-v1": ("layer_schedule", "What exact full/sliding attention schedule and rotary geometry are encoded in the Gemma 4 26B-A4B configuration?"),
        "gemma4-numerical-kernel-invariants-v1": ("numerical_invariants", "Do reference softmax, top-k, RMSNorm and rotary-position kernels satisfy their mathematical invariants?"),
    }
    for key, (kind, hypothesis) in plans.items():
        existing = db.scalar(select(Experiment).where(Experiment.experiment_key == key))
        if existing is None:
            db.add(Experiment(
                model_id=target.id if target else None,
                experiment_key=key, experiment_type=kind,
                hypothesis=hypothesis,
                protocol_json=json.dumps({"execution": "CPU-only static analysis or synthetic math",
                    "acceptance": "Persist full structured results; separate model evidence from synthetic checks."}),
                environment_json=json.dumps({"gpu_required": False, "weight_payloads_downloaded": False}),
                status="planned"
            ))
    db.commit()


def run_deep_experiments(db: Session, force=False):
    seed_deep_experiments(db)
    output = []
    for key, runner in RUNNERS.items():
        record = db.scalar(select(Experiment).where(Experiment.experiment_key == key))
        if record.status == "completed" and not force:
            output.append({"key": key, "status": "already_completed"})
            continue
        record.status = "running"
        record.started_at = now()
        db.commit()
        try:
            result = runner(db)
            record.result_summary = json.dumps(result, ensure_ascii=False, sort_keys=True)
            record.status = "completed"
            record.finished_at = now()
            record.artifact_uri = f"/api/experiments/{record.id}"
            db.commit()
            output.append({"key": key, "status": "completed", "result": result})
        except Exception as exc:
            db.rollback()
            record = db.scalar(select(Experiment).where(Experiment.experiment_key == key))
            record.status = "failed"
            record.finished_at = now()
            record.result_summary = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            db.commit()
            output.append({"key": key, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    return output
