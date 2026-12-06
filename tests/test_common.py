from app.collectors.common import classify_model, html_to_text, sha256_text


def test_classify_gemma4_a4b():
    assert classify_model("google/gemma-4-26B-A4B")[1:] == ("gemma-4", "26B-A4B")


def test_sha256_stable():
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abcd")


def test_html_to_text_removes_scripts():
    text = html_to_text("<html><script>bad()</script><main><h1>Gemma</h1><p>Model</p></main></html>")
    assert "Gemma" in text and "Model" in text and "bad()" not in text


def test_safetensors_header_format_basics():
    import json, struct
    header = json.dumps({"layer.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}).encode()
    blob = struct.pack("<Q", len(header)) + header
    size = struct.unpack("<Q", blob[:8])[0]
    parsed = json.loads(blob[8:8 + size])
    assert parsed["layer.weight"]["shape"] == [2, 3]
