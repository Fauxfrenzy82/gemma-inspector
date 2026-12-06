# Gemma Inspector

Evidence-first technical research and reverse-engineering platform for Google's Gemma model family.

The application source is distributed as a compressed source bundle in `source-bundle/`. The Docker build extracts it into the application image. The bundle includes the FastAPI API, collectors, Safetensors header inspector, PostgreSQL schema, tests, docs and GitHub Actions workflows.

## Scope
- Discover public Gemma model repositories and metadata.
- Archive official docs, papers and selected source code.
- Inspect Safetensors headers using byte-range requests without downloading model weights.
- Record tensor names, shapes, dtypes and parameter counts.
- Preserve evidence provenance and classify claims.
- Enforce a database storage budget.

## Build
The root Dockerfile extracts the source bundle, installs Python dependencies and runs the API.

## Data policy
Model weights are not copied into the research database. Store text, metadata, source references and tensor inventories. The default ingestion ceiling is 900 MiB, beneath the Neon project's 1 GiB logical-size limit.

## Operations
- `/health`: health and database usage
- `/api/stats`: collection and storage statistics
- `/api/models`: discovered models
- `/api/ingest`: authenticated ingestion trigger
- GitHub Actions: CI, scheduled ingestion and optional 10-minute Render heartbeat

See the bundled `docs/` directory for research methodology and data retention policy.
