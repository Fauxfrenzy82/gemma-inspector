import json

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db import Base
from app.models import ArchitectureProfile, Experiment, ModelFile, ModelRecord, TensorRecord
from app.services.experiments import RUNNERS, run_experiments


def test_registered_static_experiments_execute_and_persist_results():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        model = ModelRecord(
            model_id="google/gemma-4-26B-A4B-it",
            family="Gemma",
            generation="Gemma 4",
            variant="26B-A4B",
            source_url="https://huggingface.co/google/gemma-4-26B-A4B-it",
        )
        db.add(model)
        db.flush()
        db.add(ArchitectureProfile(
            model_id=model.id,
            model_type="gemma4_text",
            config_json="{}",
            architectures_json="[]",
            hidden_size=2816,
            num_hidden_layers=30,
            num_experts=128,
            experts_per_token=8,
            vision_config_json="{}",
        ))
        file = ModelFile(
            model_id=model.id,
            path="model-00001-of-00002.safetensors",
            file_type="safetensors_weights_reference",
            size_bytes=12,
            source_url="https://huggingface.co/google/gemma-4-26B-A4B-it",
        )
        db.add(file)
        db.flush()
        db.add(TensorRecord(
            model_file_id=file.id,
            tensor_name="model.language_model.layers.0.self_attn.q_proj.weight",
            dtype="BF16",
            shape_json="[2, 3]",
            estimated_parameters=6,
            byte_offsets_json="[0, 12]",
        ))
        for key, runner in RUNNERS.items():
            db.add(Experiment(
                model_id=model.id,
                experiment_key=key,
                experiment_type=key,
                status="planned",
            ))
        db.commit()

        results = run_experiments(db)
        assert len(results) == 5
        assert all(item["status"] == "completed" for item in results)

        records = db.scalars(select(Experiment)).all()
        assert all(item.status == "completed" for item in records)
        assert all(item.started_at and item.finished_at for item in records)
        assert all(item.result_summary for item in records)

        checkpoint = next(x for x in records if x.experiment_key == "gemma-checkpoint-integrity-v1")
        payload = json.loads(checkpoint.result_summary)
        assert payload["tensor_records_checked"] == 1
        assert payload["shape_parameter_count_mismatches"] == 0
        assert payload["dtype_byte_span_mismatches"] == 0
        assert payload["invalid_or_missing_ranges"] == 0
