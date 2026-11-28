def recall_at_k(
    retrieved_doc_ids: list[str],
    relevance_grades: dict[str, int],
    k: int,
    threshold: int = 1,
) -> float:
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    relevant_docs = {
        doc_id for doc_id, grade in relevance_grades.items() if grade >= threshold
    }
    if not relevant_docs:
        return 0.0

    retrieved_docs_at_k = set(retrieved_doc_ids[:k])
    return len(retrieved_docs_at_k & relevant_docs) / len(relevant_docs)