# Gemma Inspector

Evidence-first technical research and reverse-engineering platform for Google's Gemma model family.

**Repository:** https://github.com/Fauxfrenzy82/gemma-inspector  
**Live application:** https://gemma-inspector.onrender.com  
**Database:** dedicated Neon PostgreSQL project, separate from other applications.

## What it collects
- Public Google Gemma model repositories from Hugging Face.
- Model cards, configuration, tokenizer/processor/chat-template files and Safetensors index metadata.
- Safetensors tensor headers using HTTP byte-range requests: tensor names, shapes, dtypes, parameter counts and data offsets without downloading model weights.
- Official Google / Google DeepMind documentation.
- Relevant arXiv papers, including extracted PDF text.
- Selected Gemma-related implementation source files from GitHub.
- Experimental records, benchmark results and evidence-classified findings.

## Runtime
- FastAPI application and JSON API.
- PostgreSQL via Neon.
- Persistent scheduler checks every five minutes and runs an initial ingestion on an empty database, then refreshes every 24 hours. Failed runs are retried after six hours; stale runs are recovered after six hours.
- GitHub Actions runs a 10-minute heartbeat against /health to keep the free Render web service awake.
- GitHub Actions CI reconstructs the compressed source bundle and runs compilation plus tests.

## Main endpoints
- / — research dashboard
- /health — service and database health
- /api/stats — collection and storage statistics
- /api/models — discovered models
- /api/models/{id} — model metadata and artifacts
- /api/tensors — tensor inventory
- /api/documents — research documents
- /api/sources — source provenance
- /api/findings — evidence-classified claims
- /api/experiments — experiment registry
- /api/benchmarks — benchmark records
- /docs — interactive API documentation

## Storage policy
The Neon project has a **1 GiB logical-size limit**. Application ingestion is capped at **900 MiB**, preserving headroom for indexes and database overhead. Text, model metadata, configurations, source snapshots and tensor inventories are stored. Full multi-gigabyte model weight payloads are not copied into the database; the original model files remain referenced at their source repositories.

## Research integrity
Evidence is classified as verified, officially documented, experimentally observed, inferred, or unknown. The project does not claim access to Google's undisclosed training datasets or private infrastructure.

## Source packaging
The full Python source, tests, SQL schema and research documentation are stored in source-bundle/ as a compressed XZ archive split into ordered Base64 segments. The root Dockerfile reconstructs and installs the source during image build.
