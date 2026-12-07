import hashlib
import json
import re
from typing import Any
from bs4 import BeautifulSoup


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for node in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        node.decompose()
    text = soup.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text)


def classify_model(model_id: str, tags: list[str] | None = None) -> tuple[str, str | None, str | None]:
    low = model_id.lower()
    specialist_families = (
        ("medgemma", "MedGemma"),
        ("paligemma", "PaliGemma"),
        ("codegemma", "CodeGemma"),
        ("functiongemma", "FunctionGemma"),
        ("embeddinggemma", "EmbeddingGemma"),
        ("shieldgemma", "ShieldGemma"),
        ("datagemma", "DataGemma"),
        ("recurrentgemma", "RecurrentGemma"),
        ("translategemma", "TranslateGemma"),
        ("diffusiongemma", "DiffusionGemma"),
        ("cellgemma", "CellGemma"),
        ("t5gemma", "T5Gemma"),
    )
    family = next((label for key, label in specialist_families if key in low), "Gemma")
    if family == "Gemma":
        match = re.search(r"gemma-(4|3n|3|2|1(?:\.1)?)", low)
        if match:
            generation = f"gemma-{match.group(1)}"
        elif re.search(r"/gemma(?:-|$)", low):
            generation = "gemma-1"
        else:
            generation = None
    else:
        prefix = next(key for key, label in specialist_families if label == family)
        generation = prefix
        if prefix == "paligemma" and re.search(r"paligemma-?2", low):
            generation = "paligemma-2"
        elif prefix == "medgemma":
            version = re.search(r"medgemma-(1\.5|1\.0)", low)
            if version:
                generation = f"medgemma-{version.group(1)}"

    variant = None
    for token in ("26b-a4b", "e2b", "e4b", "31b", "27b", "12b", "9b", "7b", "4b", "2b", "1b", "270m"):
        if token in low:
            variant = token.upper()
            break
    return family, generation, variant
