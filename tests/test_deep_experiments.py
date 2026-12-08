from app.services.deep_experiments import _numerical_invariants


def test_synthetic_numerical_kernels_preserve_invariants():
    result = _numerical_invariants(None)
    assert result["all_invariants_pass"] is True
    assert abs(result["moe_softmax_sum"] - 1.0) < 1e-12
    assert abs(result["moe_renormalized_top_k_sum"] - 1.0) < 1e-12
    assert result["rope_rotation_norm_absolute_error"] < 1e-12
    assert all(abs(x - 1.0) < 1e-12 for x in result["causal_attention_row_sums"])

import json

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db import Base
from app.models import ArchitectureProfile, ModelFile, ModelRecord, TensorRecord
from app.services.deep_experiments import _moe_parameter_accounting, _index_reconciliation


def _fixture_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = Session(engine)
    model = ModelRecord(
        model_id="google/gemma-4-26B-A4B-it",
        family="Gemma", generation="Gemma 4", variant="26B-A4B",
        source_url="https://huggingface.co/google/gemma-4-26B-A4B-it",
    )
    db.add(model)
    db.flush()
    db.add(ArchitectureProfile(
        model_id=model.id, model_type="gemma4_text", config_json="{}",
        architectures_json="[]", hidden_size=2816, num_hidden_layers=30,
        num_experts=128, experts_per_token=8,
    ))
    shard = ModelFile(
        model_id=model.id, path="model-00001-of-00002.safetensors",
        file_type="safetensors_weights_reference", size_bytes=100,
        source_url="https://huggingface.co/google/gemma-4-26B-A4B-it",
    )
    index = ModelFile(
        model_id=model.id, path="model.safetensors.index.json",
        file_type="index_metadata", size_bytes=1000,
        source_url="https://huggingface.co/google/gemma-4-26B-A4B-it",
        content_text=json.dumps({"metadata":{"total_parameters":1},
                                 "weight_map":{
            "model.language_model.layers.0.router.proj.weight":"model-00001-of-00002.safetensors",
            "model.language_model.layers.0.experts.gate_up_proj":"model-00001-of-00002.safetensors",
            "model.language_model.layers.0.experts.down_proj":"model-00001-of-00002.safetensors"
        }}),
    )
    db.add_all([shard,index])
    db.flush()
    for name, shape in (
        ("model.language_model.layers.0.router.proj.weight", [2816, 2112]),
        ("model.language_model.layers.0.experts.gate_up_proj", [128, 1408, 2816]),
        ("model.language_model.layers.0.experts.down_proj", [128, 2816, 704]),
    ):
        db.add(TensorRecord(model_file_id=shard.id, tensor_name=name,
                            dtype="BF16", shape_json=json.dumps(shape),
                            estimated_parameters=1, byte_offsets_json="[0,2]"))
    db.commit()
    return db


def test_moe_accounting_does_not_double_count_expert_axis():
    db = _fixture_db()
    try:
        result = _moe_parameter_accounting(db)
        assert result["layers_with_all_three_moe_tensor_families"] == 1
        assert result["expert_matrix_elements_all_experts_per_layer"] == 761266176
        assert result["expert_matrix_elements_per_expert_per_layer"] == 5947392
    finally:
        db.close()


def test_safetensors_index_matches_inventory_and_shards():
    db = _fixture_db()
    try:
        result = _index_reconciliation(db)
        assert result["index_tensor_names"] == 3
        assert result["inventory_tensor_names"] == 3
        assert result["missing_from_inventory"] == 0
        assert result["extra_in_inventory"] == 0
        assert result["wrong_shard_assignments"] == 0
    finally:
        db.close()
