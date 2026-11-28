def mrr(
    retrieved_doc_ids: list[str],
    relevance_grades: dict[str, int],
    threshold: int = 1,
) -> float:
    if not retrieved_doc_ids:
        return 0.0

    relevant_docs = {
        doc_id for doc_id, grade in relevance_grades.items() if grade >= threshold
    }
    if not relevant_docs:
        return 0.0

    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_docs:
            return 1.0 / rank

    return 0.0