"""From-scratch Boolean retrieval model with inverted index and query parser."""

from collections import defaultdict
from src.preprocessing import preprocess


def build_inverted_index(docs_tokens: dict[str, list[str]]) -> dict[str, set[str]]:
    """Build inverted index mapping each term to the set of matching document IDs."""
    index: dict[str, set[str]] = defaultdict(set)
    for doc_id, tokens in docs_tokens.items():
        for tok in set(tokens):
            index[tok].add(doc_id)
    return dict(index)


def bool_not(doc_set: set[str], universe: set[str]) -> set[str]:
    """Evaluate NOT relative to the full document universe."""
    return universe - doc_set


def bool_and(set_a: set[str], set_b: set[str]) -> set[str]:
    """Evaluate AND via set intersection."""
    return set_a & set_b


def bool_or(set_a: set[str], set_b: set[str]) -> set[str]:
    """Evaluate OR via set union."""
    return set_a | set_b


def _tokenize_boolean_query(query: str) -> list[str]:
    spaced = query.replace("(", " ( ").replace(")", " ) ")
    return [tok for tok in spaced.split() if tok]


def evaluate_boolean_query(
    query: str,
    inverted_index: dict[str, set[str]],
    universe: set[str],
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Evaluate a Boolean query supporting parentheses and precedence NOT > AND > OR."""
    tokens = _tokenize_boolean_query(query)
    if not tokens:
        return [], []

    pos = 0
    steps: list[tuple[str, list[str]]] = []

    def parse_or() -> set[str]:
        nonlocal pos
        left = parse_and()
        while pos < len(tokens) and tokens[pos].upper() == "OR":
            pos += 1
            right = parse_and()
            left = bool_or(left, right)
            steps.append(("OR", sorted(left)))
        return left

    def parse_and() -> set[str]:
        nonlocal pos
        left = parse_not()
        while pos < len(tokens) and tokens[pos].upper() == "AND":
            pos += 1
            right = parse_not()
            left = bool_and(left, right)
            steps.append(("AND", sorted(left)))
        return left

    def parse_not() -> set[str]:
        nonlocal pos
        if pos < len(tokens) and tokens[pos].upper() == "NOT":
            pos += 1
            res = bool_not(parse_not(), universe)
            steps.append(("NOT", sorted(res)))
            return res
        return parse_primary()

    def parse_primary() -> set[str]:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of Boolean query.")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            res = parse_or()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Missing closing parenthesis.")
            pos += 1
            return res
        pos += 1
        norm = preprocess(tok)
        term = norm[0] if norm else tok.lower()
        res = set(inverted_index.get(term, set()))
        steps.append((f"TERM({term})", sorted(res)))
        return res

    result = parse_or()
    if pos != len(tokens):
        raise ValueError(f"Unexpected token: {tokens[pos]}")
    return sorted(result), steps
