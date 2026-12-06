"""Security helpers for CSV formula neutralisation and LLM prompt sanitization."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import pandas as pd

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]*>")
_SUSPICIOUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"forget\s+(?:your|all)\s+instructions?", re.IGNORECASE),
    re.compile(r"(?:system\s+prompt|developer\s+message|you\s+are\s+now|act\s+as\b)", re.IGNORECASE),
)
_FORMULA_PREFIXES = ("=", "+", "-", "@")


def is_suspicious_text(text: str) -> bool:
    """Return True when text contains prompt-injection patterns."""
    return any(pattern.search(text) for pattern in _SUSPICIOUS_PATTERNS)


def neutralise_formula(value: Any) -> Any:
    """Prefix string values starting with spreadsheet formula triggers with a single quote."""
    if value is None or not isinstance(value, str):
        return value
    stripped_leading = value.lstrip("\t\r\n ")
    if value.startswith(_FORMULA_PREFIXES) or stripped_leading.startswith(_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def to_safe_csv(df: pd.DataFrame) -> str:
    """Serialize a DataFrame to CSV after neutralising spreadsheet formula triggers."""
    safe_df = df.copy(deep=True)
    for col in safe_df.columns:
        if safe_df[col].dtype == object or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(neutralise_formula)
    return safe_df.to_csv(index=False)


def sanitize_prompt_text(text: str, max_len: int = 80) -> str:
    """Clean untrusted text for LLM prompts and replace prompt-injection attempts."""
    if is_suspicious_text(text):
        return "[removed suspicious instruction]"
    cleaned = _HTML_TAG_RE.sub("", text)
    cleaned = cleaned.replace("<", "").replace(">", "")
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def sanitize_facts(value: Any, max_str_len: int = 80) -> Any:
    """Recursively sanitize structured facts for LLM prompts while keeping numbers and dates."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, str):
        return sanitize_prompt_text(value, max_len=max_str_len)
    if isinstance(value, dict):
        cleaned_dict: dict[Any, Any] = {}
        for k, v in value.items():
            clean_v = sanitize_facts(v, max_str_len=max_str_len)
            if clean_v is not _UNSUPPORTED:
                cleaned_dict[sanitize_facts(k, max_str_len=max_str_len)] = clean_v
        return cleaned_dict
    if isinstance(value, (list, tuple)):
        cleaned_items: list[Any] = []
        for item in value:
            clean_item = sanitize_facts(item, max_str_len=max_str_len)
            if clean_item is not _UNSUPPORTED:
                cleaned_items.append(clean_item)
        return tuple(cleaned_items) if isinstance(value, tuple) else cleaned_items
    return _UNSUPPORTED


class _UnsupportedSentinel:
    """Internal sentinel for unsupported non-JSON-serializable objects."""


_UNSUPPORTED = _UnsupportedSentinel()
