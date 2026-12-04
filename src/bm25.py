"""From-scratch Okapi BM25 retrieval model."""

from collections import Counter
import math
from src.preprocessing import preprocess
from src.ranking import rank_scores


def compute_corpus_statistics(docs_tokens: dict[str, list[str]]) -> dict:
    """Compute N, doc_lengths, avgdl, df, and BM25 IDF."""
    num_docs = len(docs_tokens)
    doc_lengths = {doc_id: len(toks) for doc_id, toks in docs_tokens.items()}
    avgdl = sum(doc_lengths.values()) / num_docs if num_docs > 0 else 0.0
    vocab = sorted({tok for toks in docs_tokens.values() for tok in toks})
    df = {
        term: sum(1 for toks in docs_tokens.values() if term in set(toks))
        for term in vocab
    }
    idf = {
        term: math.log(1.0 + (num_docs - df[term] + 0.5) / (df[term] + 0.5))
        for term in vocab
    }
    return {
        "N": num_docs,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "df": df,
        "idf": idf,
    }


def bm25_score(
    query_tokens: list[str],
    document_tokens: list[str],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute BM25 score; repeated query terms sum their contributions; unseen terms score 0.0."""
    if not query_tokens or not document_tokens or corpus_statistics["avgdl"] == 0.0:
        return 0.0

    tf_doc = Counter(document_tokens)
    dl = len(document_tokens)
    avgdl = corpus_statistics["avgdl"]
    idf_map = corpus_statistics["idf"]

    score = 0.0
    for term in query_tokens:
        if term not in idf_map:
            continue
        f = tf_doc.get(term, 0)
        if f == 0:
            continue
        denom = f + k1 * (1.0 - b + b * (dl / avgdl))
        score += idf_map[term] * ((f * (k1 + 1.0)) / denom)
    return score


def rank_bm25(
    query: str,
    docs_tokens: dict[str, list[str]],
    corpus_statistics: dict,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    q_tokens = preprocess(query)
    scores = {
        doc_id: bm25_score(q_tokens, doc_toks, corpus_statistics, k1=k1, b=b)
        for doc_id, doc_toks in docs_tokens.items()
    }
    return rank_scores(scores)
