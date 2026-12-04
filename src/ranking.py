"""Deterministic ranking utilities."""


def rank_scores(scores: dict[str, float], top_k: int | None = None) -> list[tuple[str, float]]:
    """Sort (doc_id, score) pairs by descending score, then ascending doc_id."""
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:top_k] if top_k is not None else ranked
