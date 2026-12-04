from src.preprocessing import preprocess
from src.boolean_model import build_inverted_index, evaluate_boolean_query

SAMPLE = {
    "D1": preprocess("machine learning algorithms analyse data"),
    "D2": preprocess("information retrieval systems search documents"),
    "D3": preprocess("machine learning improves information retrieval"),
}
UNIVERSE = set(SAMPLE.keys())
INDEX = build_inverted_index(SAMPLE)


def test_boolean_parentheses_and_operators():
    res, _ = evaluate_boolean_query("(machine OR information) AND retrieval", INDEX, UNIVERSE)
    assert res == ["D2", "D3"]


def test_boolean_not_and_unseen_term():
    assert evaluate_boolean_query("NOT machine", INDEX, UNIVERSE)[0] == ["D2"]
    assert evaluate_boolean_query("unknown_term AND machine", INDEX, UNIVERSE)[0] == []
