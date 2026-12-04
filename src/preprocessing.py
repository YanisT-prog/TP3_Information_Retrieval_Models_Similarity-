"""Shared text preprocessing utilities for all retrieval models."""

import re


def preprocess(text: str) -> list[str]:
    """Convert text to lowercase and tokenize into alphanumeric terms ([a-z0-9]+).

    No stemming, lemmatization, or stop-word removal is applied.
    Empty or whitespace-only inputs return an empty list.
    """
    if not text or not text.strip():
        return []
    return re.findall(r"[a-z0-9]+", text.lower())
