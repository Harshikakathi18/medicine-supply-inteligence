"""Small security helpers: safe CSV export and safe text for LLM prompts.

* ``to_safe_csv`` stops spreadsheet formula injection: a text cell that starts with
  ``=``, ``+``, ``-`` or ``@`` could run as a formula when the CSV is opened in Excel.
* ``sanitize_prompt_text`` / ``sanitize_facts`` make sure data fields (such as a medicine
  name from an uploaded file) reach the language model only as short, plain labels and
  numbers, never as instructions.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import pandas as pd

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
MAX_LABEL_LENGTH = 80

# Phrases that look like an attempt to give the model instructions.
_SUSPICIOUS = re.compile(
    r"ignore (all |any |the )?(previous|prior|above)|disregard|system prompt|"
    r"you are now|act as|developer message|reveal .*(key|prompt)|jailbreak",
    re.IGNORECASE,
)
_ALLOWED = re.compile(r"[^A-Za-z0-9 .,()/%+\-_:]")


def neutralise_formula(value: Any) -> Any:
    """Prefix a single quote to text that a spreadsheet could treat as a formula."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def to_safe_csv(df: pd.DataFrame) -> str:
    """Return CSV text with formula-looking text cells neutralised. Does not mutate ``df``."""
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object or pd.api.types.is_string_dtype(safe[col]):
            safe[col] = safe[col].map(neutralise_formula)
    return safe.to_csv(index=False)


def is_suspicious_text(text: str) -> bool:
    """True if the text looks like an instruction aimed at a language model."""
    return bool(_SUSPICIOUS.search(text))


def sanitize_prompt_text(text: Any, max_length: int = MAX_LABEL_LENGTH) -> str:
    """Reduce free text to a short plain label: no line breaks, no markup, no instructions."""
    cleaned = _ALLOWED.sub(" ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if is_suspicious_text(cleaned):
        return "[removed: text looked like an instruction]"
    return cleaned[:max_length]


def sanitize_facts(facts: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``facts`` that is safe to put in a prompt as data.

    Numbers, booleans and dates pass through; strings become short plain labels;
    nested dicts and lists are cleaned recursively; anything else is dropped.
    """
    return {str(k): _clean_value(v) for k, v in facts.items() if _clean_value(v) is not None}


def _clean_value(value: Any) -> Any:
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, dt.date | pd.Timestamp):
        return value.isoformat()[:10]
    if isinstance(value, str):
        return sanitize_prompt_text(value)
    if isinstance(value, dict):
        return sanitize_facts(value)
    if isinstance(value, list | tuple):
        return [c for c in (_clean_value(v) for v in value) if c is not None]
    return None
