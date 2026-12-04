"""From-scratch TF-IDF Vector Space Model."""

from collections import Counter
import math
from src.preprocessing import preprocess
from src.similarity import cosine_similarity
from src.ranking import rank_scores


class TfidfVectorSpaceModel:
    """TF-IDF with raw TF and natural-log IDF = log(N / df(t))."""

    def __init__(self, docs_tokens: dict[str, list[str]]) -> None:
        self.docs_tokens = docs_tokens
        self.num_docs = len(docs_tokens)
        self.vocab = sorted({tok for toks in docs_tokens.values() for tok in toks})
        self.df = {
            term: sum(1 for toks in docs_tokens.values() if term in set(toks))
            for term in self.vocab
        }
        self.idf = {
            term: math.log(self.num_docs / self.df[term])
            for term in self.vocab
        }
        self.doc_vectors = {
            doc_id: self.transform_tokens(toks)
            for doc_id, toks in docs_tokens.items()
        }

    def transform_tokens(self, tokens: list[str]) -> list[float]:
        counts = Counter(tokens)
        return [counts[term] * self.idf[term] for term in self.vocab]

    def score_query(self, query: str) -> list[tuple[str, float]]:
        q_vec = self.transform_tokens(preprocess(query))
        scores = {
            doc_id: cosine_similarity(q_vec, doc_vec)
            for doc_id, doc_vec in self.doc_vectors.items()
        }
        return rank_scores(scores)
