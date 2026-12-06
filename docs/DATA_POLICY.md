# Data and storage policy

## Default storage ceiling

The deployment default is 900 MiB (`STORAGE_BUDGET_BYTES=943718400`). This is deliberately below a 1 GiB database/branch ceiling to leave room for indexes, WAL, metadata and operational overhead. The current Neon project inspected during setup reports a 1 GiB branch logical-size limit; this is account/project-specific and must be rechecked on the target project before deployment.

## What is stored

- Complete model metadata returned by the Hugging Face Hub API.
- Small model artifacts: model cards, JSON configs, tokenizer/configuration files, chat templates and safetensors index JSON.
- References and sizes for full weight shards; full model weights are never downloaded by this collector.
- Public Google/Gemma documentation as extracted text.
- Public research-paper metadata, abstracts and extracted PDF text.
- Selected relevant public source files from Google/Gemma and Hugging Face repositories.
- Retrieval timestamps, hashes, source URLs and ingestion logs.

## What is not stored

- Full multi-gigabyte `.safetensors`, `.gguf`, `.pt` or `.bin` weight files.
- Unbounded repository clones, datasets, model outputs or raw media.
- Credentials, access tokens or private repository content.

## Budget behavior

Before inserting a new text artifact, the collector checks current database size and refuses writes that would cross the configured ceiling. PostgreSQL's own database size is authoritative at runtime; the budget is a guardrail, not a replacement for provider monitoring. Keep a 10%+ reserve for indexes and operational growth.
