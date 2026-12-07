from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db import Base
from app.models import ModelFile, ModelRecord
from app.services.architecture import upsert_architecture_profile


def test_extracts_dense_transformer_architecture():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        model = ModelRecord(model_id="google/gemma-test", source_url="https://huggingface.co/google/gemma-test")
        db.add(model)
        db.flush()
        config_file = ModelFile(
            model_id=model.id,
            path="config.json",
            file_type="configuration",
            size_bytes=100,
            content_text="{}",
            source_url="https://huggingface.co/google/gemma-test/blob/main/config.json",
        )
        db.add(config_file)
        db.flush()

        profile = upsert_architecture_profile(
            db,
            model,
            config_file,
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 32,
                    "intermediate_size": 8192,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "vocab_size": 262144,
                    "max_position_embeddings": 262144,
                    "rope_theta": 1000000,
                    "hidden_act": "gelu_pytorch_tanh",
                    "rms_norm_eps": 1e-6,
                    "tie_word_embeddings": False,
                },
                "vision_config": {"image_size": 896},
            },
        )
        db.commit()

        assert profile.model_type == "gemma4"
        assert profile.hidden_size == 2048
        assert profile.num_hidden_layers == 32
        assert profile.num_attention_heads == 16
        assert profile.num_key_value_heads == 4
        assert profile.head_dim == 128
        assert profile.max_position_embeddings == 262144
        assert profile.rope_theta == 1000000
        assert profile.tie_word_embeddings is False
        assert '"image_size": 896' in profile.vision_config_json


def test_extracts_gemma4_top_k_experts_and_nested_moe_fields():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        model = ModelRecord(model_id="google/gemma4-topk-test", source_url="https://huggingface.co/google/gemma4-topk-test")
        db.add(model)
        db.flush()
        config_file = ModelFile(model_id=model.id, path="config.json", file_type="configuration", source_url="https://huggingface.co/google/gemma4-topk-test/blob/main/config.json")
        db.add(config_file)
        db.flush()
        profile = upsert_architecture_profile(db, model, config_file, {"model_type":"gemma4", "text_config":{"num_local_experts":128,"top_k_experts":8,"moe_intermediate_size":704,"global_head_dim":256}})
        assert profile.num_experts == 128
        assert profile.experts_per_token == 8
        assert profile.intermediate_size == 704
        assert profile.head_dim == 256


def test_extracts_mixture_of_experts_fields():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        model = ModelRecord(model_id="google/gemma-moe-test", source_url="https://huggingface.co/google/gemma-moe-test")
        db.add(model)
        db.flush()
        config_file = ModelFile(
            model_id=model.id,
            path="config.json",
            file_type="configuration",
            source_url="https://huggingface.co/google/gemma-moe-test/blob/main/config.json",
        )
        db.add(config_file)
        db.flush()
        profile = upsert_architecture_profile(
            db, model, config_file,
            {"model_type": "gemma4_moe", "num_local_experts": 8, "num_experts_per_tok": 2},
        )
        assert profile.num_experts == 8
        assert profile.experts_per_token == 2
