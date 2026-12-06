# System architecture

- **FastAPI web service:** dashboard, health check and read-only research APIs.
- **Neon Postgres:** normalized catalogue, artifact metadata, extracted text, tensor inventory and run history.
- **GitHub Actions:** daily ingestion job and 10-minute Render heartbeat.
- **Collectors:** Google Gemma documentation, Hugging Face Hub, relevant GitHub source files and arXiv papers.
- **Checkpoint inspector:** local utility to inspect downloaded checkpoint configs and Safetensors headers without loading tensor payloads.

The collectors are idempotent by canonical URL, artifact path and SHA-256 content hash. Full model weight shards are recorded by reference and size; they are not downloaded into the database.
