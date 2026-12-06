from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, BigInteger
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ModelRecord(Base):
    __tablename__ = "models"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[str] = mapped_column(String(300), unique=True, index=True)
    family: Mapped[str] = mapped_column(String(80), default="Gemma", index=True)
    generation: Mapped[str | None] = mapped_column(String(40), nullable=True)
    revision: Mapped[str | None] = mapped_column(String(80), nullable=True)
    variant: Mapped[str | None] = mapped_column(String(120), nullable=True)
    pipeline_tag: Mapped[str | None] = mapped_column(String(120), nullable=True)
    library_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    license: Mapped[str | None] = mapped_column(String(100), nullable=True)
    downloads: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    likes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_modified: Mapped[str | None] = mapped_column(String(80), nullable=True)
    source_url: Mapped[str] = mapped_column(Text)
    raw_metadata: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    files: Mapped[list["ModelFile"]] = relationship(back_populates="model", cascade="all, delete-orphan")


class Source(Base):
    __tablename__ = "sources"
    id: Mapped[int] = mapped_column(primary_key=True)
    canonical_url: Mapped[str] = mapped_column(Text, unique=True)
    source_type: Mapped[str] = mapped_column(String(60), index=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    publisher: Mapped[str | None] = mapped_column(String(200), nullable=True)
    license: Mapped[str | None] = mapped_column(String(100), nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    content_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    etag: Mapped[str | None] = mapped_column(String(300), nullable=True)
    last_modified: Mapped[str | None] = mapped_column(String(120), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class ResearchDocument(Base):
    __tablename__ = "research_documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[str | None] = mapped_column(String(80), nullable=True)
    document_kind: Mapped[str] = mapped_column(String(60), index=True)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    full_text: Mapped[str] = mapped_column(Text, default="")
    text_sha256: Mapped[str] = mapped_column(String(64), index=True)
    text_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    source: Mapped[Source] = relationship()
    __table_args__ = (UniqueConstraint("source_id", "text_sha256", name="uq_document_source_hash"),)


class ModelFile(Base):
    __tablename__ = "model_files"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    path: Mapped[str] = mapped_column(Text)
    file_type: Mapped[str] = mapped_column(String(60), index=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    source_url: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    model: Mapped[ModelRecord] = relationship(back_populates="files")
    __table_args__ = (UniqueConstraint("model_id", "path", name="uq_model_file_path"),)


class ArchitectureProfile(Base):
    __tablename__ = "architecture_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), unique=True, index=True)
    source_file_id: Mapped[int | None] = mapped_column(ForeignKey("model_files.id", ondelete="SET NULL"), nullable=True)
    model_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    architectures_json: Mapped[str] = mapped_column(Text, default="[]")
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    hidden_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_hidden_layers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    intermediate_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_attention_heads: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_key_value_heads: Mapped[int | None] = mapped_column(Integer, nullable=True)
    head_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    vocab_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_position_embeddings: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sliding_window: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rope_theta: Mapped[float | None] = mapped_column(Float, nullable=True)
    hidden_activation: Mapped[str | None] = mapped_column(String(80), nullable=True)
    norm_epsilon: Mapped[float | None] = mapped_column(Float, nullable=True)
    num_experts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    experts_per_token: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tie_word_embeddings: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    vision_config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    audio_config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    estimated_total_parameters: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    estimated_active_parameters: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    parsed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TensorRecord(Base):
    __tablename__ = "tensor_inventory"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_file_id: Mapped[int] = mapped_column(ForeignKey("model_files.id", ondelete="CASCADE"), index=True)
    tensor_name: Mapped[str] = mapped_column(Text)
    dtype: Mapped[str | None] = mapped_column(String(40), nullable=True)
    shape_json: Mapped[str] = mapped_column(Text, default="[]")
    estimated_parameters: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    byte_offsets_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    __table_args__ = (UniqueConstraint("model_file_id", "tensor_name", name="uq_tensor_name"),)


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="running", index=True)
    trigger: Mapped[str] = mapped_column(String(60), default="manual")
    models_seen: Mapped[int] = mapped_column(Integer, default=0)
    files_seen: Mapped[int] = mapped_column(Integer, default=0)
    documents_seen: Mapped[int] = mapped_column(Integer, default=0)
    bytes_added: Mapped[int] = mapped_column(BigInteger, default=0)
    errors_json: Mapped[str] = mapped_column(Text, default="[]")
    summary: Mapped[str] = mapped_column(Text, default="")


class EvidenceFinding(Base):
    __tablename__ = "evidence_findings"
    id: Mapped[int] = mapped_column(primary_key=True)
    claim_key: Mapped[str] = mapped_column(String(300), index=True)
    claim: Mapped[str] = mapped_column(Text)
    evidence_class: Mapped[str] = mapped_column(String(40), index=True)
    evidence_url: Mapped[str] = mapped_column(Text)
    excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    __table_args__ = (Index("ix_evidence_claim_source", "claim_key", "evidence_url", unique=True),)


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int | None] = mapped_column(ForeignKey("models.id", ondelete="SET NULL"), nullable=True, index=True)
    experiment_key: Mapped[str] = mapped_column(String(240), unique=True, index=True)
    experiment_type: Mapped[str] = mapped_column(String(80), index=True)
    hypothesis: Mapped[str | None] = mapped_column(Text, nullable=True)
    protocol_json: Mapped[str] = mapped_column(Text, default="{}")
    environment_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(30), default="planned", index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BenchmarkResult(Base):
    __tablename__ = "benchmark_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    experiment_id: Mapped[int | None] = mapped_column(ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True, index=True)
    benchmark_name: Mapped[str] = mapped_column(String(200), index=True)
    task: Mapped[str | None] = mapped_column(String(200), nullable=True)
    split: Mapped[str | None] = mapped_column(String(100), nullable=True)
    metric: Mapped[str] = mapped_column(String(100))
    value: Mapped[float] = mapped_column()
    unit: Mapped[str | None] = mapped_column(String(60), nullable=True)
    sample_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    configuration_json: Mapped[str] = mapped_column(Text, default="{}")
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
