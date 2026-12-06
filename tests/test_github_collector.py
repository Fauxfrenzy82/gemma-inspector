from app.collectors.github import relevant_path


def test_transformers_only_gemma_paths():
    assert relevant_path("huggingface/transformers", "src/transformers/models/gemma4/modeling_gemma4.py")
    assert not relevant_path("huggingface/transformers", "src/transformers/models/llama/modeling_llama.py")


def test_google_docs_collects_markdown_docs():
    assert relevant_path("google-gemma/docs", "docs/models/gemma-4/index.md")
    assert not relevant_path("google-gemma/docs", "assets/logo.png")
