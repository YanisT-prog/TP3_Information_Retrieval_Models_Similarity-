import pytest
from src.preprocessing import preprocess
from src.bm25 import compute_corpus_statistics, bm25_score, rank_bm25


def test_bm25_k1_b_repeated_and_unseen():
    docs = {
        "D1": preprocess("machine learning"),
        "D2": preprocess("machine learning algorithms analyse data systems"),
    }
    stats = compute_corpus_statistics(docs)
    assert bm25_score(["machine"], docs["D1"], stats, k1=1.5, b=0.0) == pytest.approx(
        bm25_score(["machine"], docs["D2"], stats, k1=1.5, b=0.0)
    )
    assert bm25_score(["machine"], docs["D1"], stats, k1=1.5, b=1.0) > bm25_score(
        ["machine"], docs["D2"], stats, k1=1.5, b=1.0
    )
    assert bm25_score(["machine", "machine"], docs["D1"], stats) == pytest.approx(
        2.0 * bm25_score(["machine"], docs["D1"], stats)
    )
    assert rank_bm25("unseen", docs, stats)[0][1] == 0.0
