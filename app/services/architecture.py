from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ArchitectureProfile, ModelFile, ModelRecord


def _first(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _integer(*values: Any) -> int | None:
    value = _first(*values)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _float(*values: Any) -> float | None:
    value = _first(*values)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def upsert_architecture_profile(
    db: Session,
    model: ModelRecord,
    source_file: ModelFile,
    config: dict[str, Any],
) -> ArchitectureProfile:
    # Gemma multimodal configurations may place the language backbone under
    # text_config while keeping vision/audio encoders in sibling objects.
    text = config.get("text_config") or config.get("language_config") or config
    vision = config.get("vision_config") or config.get("image_config")
    audio = config.get("audio_config") or config.get("audio_encoder_config")

    existing = db.scalar(
        select(ArchitectureProfile).where(ArchitectureProfile.model_id == model.id)
    )
    if existing is None:
        existing = ArchitectureProfile(model_id=model.id)
        db.add(existing)

    existing.source_file_id = source_file.id
    existing.model_type = _first(text.get("model_type"), config.get("model_type"))
    existing.architectures_json = json.dumps(config.get("architectures") or [], ensure_ascii=False)
    existing.config_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
    existing.hidden_size = _integer(text.get("hidden_size"), text.get("d_model"), config.get("hidden_size"))
    existing.num_hidden_layers = _integer(text.get("num_hidden_layers"), text.get("num_layers"), text.get("n_layers"))
    existing.intermediate_size = _integer(text.get("intermediate_size"), text.get("moe_intermediate_size"), text.get("ffn_dim"), config.get("intermediate_size"), config.get("moe_intermediate_size"))
    existing.num_attention_heads = _integer(text.get("num_attention_heads"), text.get("num_heads"), text.get("n_heads"))
    existing.num_key_value_heads = _integer(text.get("num_key_value_heads"), text.get("num_kv_heads"))
    existing.head_dim = _integer(text.get("head_dim"), text.get("attention_head_dim"), text.get("global_head_dim"), config.get("head_dim"))
    existing.vocab_size = _integer(text.get("vocab_size"), config.get("vocab_size"))
    existing.max_position_embeddings = _integer(
        text.get("max_position_embeddings"), text.get("max_sequence_length"),
        text.get("model_max_length"), config.get("max_position_embeddings")
    )
    existing.sliding_window = _integer(text.get("sliding_window"), config.get("sliding_window"))
    existing.rope_theta = _float(text.get("rope_theta"), config.get("rope_theta"))
    existing.hidden_activation = _first(text.get("hidden_act"), text.get("hidden_activation"), text.get("activation_function"))
    existing.norm_epsilon = _float(text.get("rms_norm_eps"), text.get("layer_norm_eps"), text.get("norm_eps"))
    existing.num_experts = _integer(
        text.get("num_local_experts"), text.get("num_experts"),
        text.get("n_routed_experts"), config.get("num_local_experts"),
        config.get("num_experts"), text.get("router_num_experts")
    )
    existing.experts_per_token = _integer(
        text.get("num_experts_per_tok"), text.get("experts_per_token"),
        text.get("num_experts_per_token"), text.get("top_k_experts"),
        text.get("top_k"), text.get("router_top_k"), config.get("num_experts_per_tok"),
        config.get("top_k_experts"), config.get("experts_per_token")
    )
    tie = _first(text.get("tie_word_embeddings"), config.get("tie_word_embeddings"))
    existing.tie_word_embeddings = tie if isinstance(tie, bool) else None
    existing.vision_config_json = json.dumps(vision, ensure_ascii=False, sort_keys=True) if isinstance(vision, dict) else None
    existing.audio_config_json = json.dumps(audio, ensure_ascii=False, sort_keys=True) if isinstance(audio, dict) else None
    existing.estimated_total_parameters = _integer(
        config.get("num_parameters"), config.get("total_parameters"), text.get("num_parameters")
    )
    existing.estimated_active_parameters = _integer(
        config.get("active_parameters"), config.get("num_active_parameters"),
        text.get("active_parameters"), text.get("num_active_parameters")
    )
    db.flush()
    return existing
