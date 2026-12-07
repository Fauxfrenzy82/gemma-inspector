# Recovery and ingestion runbook

## Safety guarantees
- Existing catalogue rows and tensor records are updated in place; this recovery does not delete research data.
- Weight payloads are never downloaded by the header collector. Only bounded HTTP range reads are used.
- Every checkpoint inspection is pinned to the immutable Hugging Face model revision.
- Gated optional tokenizer artifacts are recorded as inaccessible references and do not roll back otherwise valid model ingestion.
- Header failures remain visible in ingestion run errors and are retried on subsequent runs.

## Recovery behavior
- Model discovery ceiling: 1,500 per run.
- GitHub source-code ceiling: 500 relevant files per repository per run. Uncatalogued and previously empty documents are prioritized, so deferred paths advance over subsequent runs.
- Truncated GitHub recursive trees are walked by directory to avoid silently losing paths.
- arXiv collection pages through up to 1,000 candidates per run, stopping after 50 newly recovered papers.
- GitHub API access supports GITHUB_TOKEN or GH_TOKEN; on rate limiting, remaining repositories are deferred instead of repeatedly requesting a depleted quota.
- Architecture normalization recognizes Gemma MoE top-k fields, MoE intermediate dimensions and global head dimensions.
- Empty source-code documents are replaced in place when their source can be fetched successfully.
- Ingestion bytes_added measures the observed PostgreSQL database-size increase during the run.

## Operational endpoints
- GET /health: process liveness.
- GET /ready: database connectivity and storage measurement.
- GET /api/stats: high-level catalogue totals.
- GET /api/quality: missing sizes, pending headers, incomplete documents, normalization gaps, evidence and experiment counts.
- GET /api/runs: ingestion history and error details.
- POST /api/ingest: authenticated full collector run.

## Evidence discipline
Checkpoint configuration and Safetensors-header findings are recorded as verified artifact observations. They do not claim to establish runtime behavior. Experiment records created by the pipeline are explicitly marked planned; benchmark results are not fabricated and remain empty until measurements are actually performed.

## Known external limits
Some Google Hugging Face repositories require accepted access terms or authentication. Their inaccessible optional artifacts are marked with HTTP status and availability metadata. This is an access restriction, not a collector crash. The pipeline must continue to collect every other publicly available artifact.

One-off recovery refreshes can be requested with INGEST_FORCE_ONCE=true and INGEST_FORCE_AFTER=<UTC ISO timestamp>; the timestamp scopes the force marker so a completed forced run is not repeated on every restart.
GitHub tree-confirmed zero-byte files are catalogued as intentional empty artifacts, not extraction failures.
