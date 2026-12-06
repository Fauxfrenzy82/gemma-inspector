import json
import struct
from pathlib import Path
from tools.inspect_checkpoint import inspect, read_safetensors_header


def test_checkpoint_inspector_reads_header_only(tmp_path: Path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "num_hidden_layers": 2}))
    header = {"layer.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
              "__metadata__": {"format": "pt"}}
    encoded = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 12)
    report = inspect(tmp_path)
    assert report["config"]["model_type"] == "gemma4"
    assert report["tensor_count"] == 1
    assert report["parameter_count"] == 6
    assert report["weight_files"][0]["tensors"][0]["dtype"] == "BF16"
