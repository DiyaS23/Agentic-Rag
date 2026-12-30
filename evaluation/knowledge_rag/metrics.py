"""Document-level retrieval metrics (decision OD-11, proposed set).

A retriever returns chunks, and one document can supply several. Every metric works on the
**document ranking**: the document IDs of the results in rank order, each document counted once at
the position of its best chunk. ``k`` is a number of documents.

* ``recall_at_k``: share of the expected relevant documents found in the top ``k`` documents.
* ``precision_at_k``: share of the returned top-``k`` documents that are expected relevant. A query
  that returns nothing has precision 0.
* ``reciprocal_rank``: ``1 / rank`` of the first expected relevant document, 0 if none is found.
  Its mean over queries is the MRR.
* ``leaked``: whether any expected-irrelevant document appears in the top ``k``.

Queries without expected relevant documents (irrelevant, insufficient-evidence and empty queries)
have no recall, precision or MRR. They are scored by ``expect_empty`` correctness and by leakage.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def document_ranking(result_doc_ids: Iterable[str]) -> list[str]:
    """Collapse chunk results to documents: first occurrence wins, order is kept."""
    seen: set[str] = set()
    ranking: list[str] = []
    for doc_id in result_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ranking.append(doc_id)
    return ranking


def recall_at_k(ranking: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    """Recall over the top ``k`` documents, or ``None`` when nothing is expected."""
    expected = set(relevant)
    if not expected:
        return None
    return len(expected & set(ranking[:k])) / len(expected)


def precision_at_k(ranking: Sequence[str], relevant: Iterable[str], k: int) -> float | None:
    """Precision over the returned top-``k`` documents, or ``None`` when nothing is expected."""
    expected = set(relevant)
    if not expected:
        return None
    top = ranking[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in expected) / len(top)


def reciprocal_rank(ranking: Sequence[str], relevant: Iterable[str]) -> float | None:
    """``1 / rank`` of the first relevant document, 0.0 if none is returned."""
    expected = set(relevant)
    if not expected:
        return None
    for position, doc_id in enumerate(ranking, start=1):
        if doc_id in expected:
            return 1.0 / position
    return 0.0


def leaked(ranking: Sequence[str], irrelevant: Iterable[str], k: int) -> bool:
    """Whether an expected-irrelevant document is in the top ``k``."""
    return bool(set(irrelevant) & set(ranking[:k]))


def mean(values: Iterable[float | None]) -> float | None:
    """Mean of the values that are not ``None``, or ``None`` when there are none."""
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def rate(flags: Iterable[bool]) -> float | None:
    """Share of ``True`` values, or ``None`` for an empty input."""
    items = list(flags)
    return sum(items) / len(items) if items else None
