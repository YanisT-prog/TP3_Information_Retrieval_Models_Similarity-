"""From-scratch set-based (Jaccard, Dice) and vector-based (Cosine) similarity."""

import math


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute |A ∩ B| / |A ∪ B|. Returns 1.0 if both sets are empty."""
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union)


def dice_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute 2 * |A ∩ B| / (|A| + |B|). Returns 1.0 if both sets are empty."""
    if not set_a and not set_b:
        return 1.0
    return (2.0 * len(set_a & set_b)) / (len(set_a) + len(set_b))


def dot_product(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute dot product of two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same length.")
    return sum(a * b for a, b in zip(vec_a, vec_b))


def vector_norm(vec: list[float]) -> float:
    """Compute L2 norm of a vector."""
    return math.sqrt(sum(x * x for x in vec))


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute (X . Y) / (||X|| * ||Y||). Returns 0.0 if either norm is zero."""
    norm_a = vector_norm(vec_a)
    norm_b = vector_norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product(vec_a, vec_b) / (norm_a * norm_b)
