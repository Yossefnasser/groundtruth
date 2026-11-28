import math


def ndcg_at_k(
    retrieved_doc_ids: list[str],
    relevance_grades: dict[str, int],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevance_grades or not retrieved_doc_ids:
        return 0.0

    # Calculate DCG
    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        grade = relevance_grades.get(doc_id, 0)
        if grade > 0:
            dcg += (2 ** grade - 1) / math.log2(rank + 1)

    # Calculate IDCG
    idcg = 0.0
    sorted_grades = sorted(relevance_grades.values(), reverse=True)
    for rank, grade in enumerate(sorted_grades[:k], start=1):
        if grade > 0:
            idcg += (2 ** grade - 1) / math.log2(rank + 1)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg