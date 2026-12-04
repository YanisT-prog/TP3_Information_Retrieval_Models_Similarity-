from src.preprocessing import preprocess
from src.vector_space_model import TfidfVectorSpaceModel


def test_vsm_ranking_and_empty_or_unseen():
    docs = {
        "D1": preprocess("machine learning algorithms"),
        "D2": preprocess("information retrieval systems"),
        "D3": preprocess("machine learning retrieval"),
    }
    vsm = TfidfVectorSpaceModel(docs)
    assert vsm.score_query("machine learning retrieval")[0][0] == "D3"
    assert all(score == 0.0 for _, score in vsm.score_query("nonexistent"))
    assert all(score == 0.0 for _, score in vsm.score_query(""))
