# Reverse-engineering methodology

## Evidence classes

- `verified`: directly confirmed from executable code, model configuration, serialized tensor metadata, or a reproducible experiment.
- `officially_documented`: asserted in official documentation or a paper but not independently reproduced.
- `experimentally_observed`: measured by this project using a recorded setup and procedure.
- `inferred`: a reasoned architectural conclusion from public artifacts; not directly confirmed.
- `unknown`: public evidence is insufficient.

## Per-checkpoint audit

1. Record canonical repository ID, revision/commit, license, publication date and source URL.
2. Preserve config, tokenizer, processor, generation configuration, model card and chat template.
3. Record every weight shard name and byte size without downloading tensor payloads.
4. Read Safetensors headers using HTTP byte-range requests or the local `tools/inspect_checkpoint.py` utility.
5. Inventory tensor names, shapes, dtypes, offsets and parameter counts.
6. Map tensor groups to model components using the matching implementation source.
7. Reconstruct the forward pass and record attention, normalization, MLP/MoE, positional encoding and modality pathways.
8. Run controlled tests only when suitable compute is available; log hardware, runtime, precision, quantization, prompt, seed and output.
9. Separate source facts, official claims, measurements and inferences in every report.

## Safety and integrity

Only inspect public model artifacts and source code, or material the project owner is authorized to access. Do not attempt to extract credentials, bypass access controls, or claim access to proprietary training data or private services.
