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
    generation = next((g for g in ("gemma-4", "gemma-3n", "gemma-3", "gemma-2", "gemma") if g in low), None)
    variant = None
    for token in ("e2b", "e4b", "26b-a4b", "31b", "27b", "12b", "9b", "7b", "4b", "2b", "1b", "270m"):
        if token in low:
            variant = token.upper()
            break
    return "Gemma", generation, variant
