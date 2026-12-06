#!/usr/bin/env python3
"""Inspect Gemma/HF checkpoint metadata without loading tensor payloads."""
from __future__ import annotations
import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

MAX_HEADER = 32 * 1024 * 1024


def read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors prefix")
        length = struct.unpack("<Q", prefix)[0]
        if length < 2 or length > MAX_HEADER:
            raise ValueError(f"{path}: unsafe/unexpected header length {length}")
        raw = f.read(length)
        if len(raw) != length:
            raise ValueError(f"{path}: truncated safetensors header")
    return json.loads(raw.decode("utf-8"))


def inspect(directory: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"directory": str(directory), "config": {}, "tokenizer": {},
                              "weight_files": [], "tensor_count": 0, "parameter_count": 0,
                              "notes": ["Tensor payloads were not loaded or decoded."]}
    config_path = directory / "config.json"
    if config_path.exists():
        report["config"] = json.loads(config_path.read_text(encoding="utf-8"))
    for name in ("tokenizer_config.json", "processor_config.json", "generation_config.json"):
        path = directory / name
        if path.exists():
            try: report["tokenizer"][name] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError: report["tokenizer"][name] = {"parse_error": True}
    index_path = directory / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        report["weight_map_entries"] = len(index.get("weight_map", {}))
        report["weight_shards"] = sorted(set(index.get("weight_map", {}).values()))
        report["metadata"] = index.get("metadata", {})
    for path in sorted(directory.glob("*.safetensors")):
        item: dict[str, Any] = {"file": path.name, "file_bytes": path.stat().st_size}
        try:
            header = read_safetensors_header(path)
            tensors = []
            for name, spec in header.items():
                if name == "__metadata__" or not isinstance(spec, dict):
                    continue
                shape = spec.get("shape", [])
                count = math.prod(shape) if shape else 0
                tensors.append({"name": name, "dtype": spec.get("dtype"), "shape": shape,
                                "parameters": count, "data_offsets": spec.get("data_offsets")})
            item["tensor_count"] = len(tensors)
            item["parameter_count"] = sum(x["parameters"] for x in tensors)
            item["header_metadata"] = header.get("__metadata__", {})
            item["tensors"] = tensors
            report["tensor_count"] += item["tensor_count"]
            report["parameter_count"] += item["parameter_count"]
        except Exception as exc:
            item["inspection_error"] = f"{type(exc).__name__}: {exc}"
        report["weight_files"].append(item)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoint-inspection.json"))
    args = parser.parse_args()
    result = inspect(args.directory)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output}; tensors={result['tensor_count']:,}; params_in_headers={result['parameter_count']:,}")


if __name__ == "__main__":
    main()
