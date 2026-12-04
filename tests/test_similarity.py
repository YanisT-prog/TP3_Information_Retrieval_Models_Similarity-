import pytest
from src.similarity import (
    jaccard_similarity,
    dice_similarity,
    dot_product,
    vector_norm,
    cosine_similarity,
)


def test_set_similarities_normal_and_empty():
    a = {"machine", "learning", "data"}
    b = {"machine", "retrieval", "data"}
    assert jaccard_similarity(a, b) == pytest.approx(0.5)
    assert dice_similarity(a, b) == pytest.approx(4 / 6)
    assert jaccard_similarity(set(), set()) == 1.0
    assert dice_similarity(set(), set()) == 1.0


def test_cosine_normal_and_zero_vectors():
    assert dot_product([1, 1, 0], [1, 0, 1]) == 1.0
    assert vector_norm([3, 4]) == pytest.approx(5.0)
    assert cosine_similarity([1, 1, 0], [1, 0, 1]) == pytest.approx(0.5)
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0
    assert cosine_similarity([0, 0, 0], [0, 0, 0]) == 0.0
