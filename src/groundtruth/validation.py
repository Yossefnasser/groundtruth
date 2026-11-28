from groundtruth.models import GroundTruthDataset, RetrievalResult, EvalConfig

def validate_and_align(
    dataset: GroundTruthDataset,
    retrieval_results: list[RetrievalResult],
    config: EvalConfig
) -> tuple[dict[str, RetrievalResult], dict[str, list[str]]]:
    
    if not config.k_values or not config.metrics:
        raise ValueError("EvalConfig must specify at least one k value and one metric.")
    
    if any(k <= 0 for k in config.k_values):
        raise ValueError("All k values must be greater than 0.")
    
    if config.relevance_threshold < 1:
        raise ValueError("relevance_threshold must be >= 1.")
    
    if config.metrics and not all(metric in ["mrr", "ndcg", "recall"] for metric in config.metrics):
        raise ValueError("EvalConfig contains unsupported metrics. Supported metrics are: 'mrr', 'ndcg', 'recall'.")
    
    retrieval_results_dict: dict[str, RetrievalResult] = {}
    
    for result in retrieval_results:
        if result.query_id in retrieval_results_dict:
            raise ValueError(f"Duplicate RetrievalResult found for query_id '{result.query_id}'.")
        retrieval_results_dict[result.query_id] = result
    
    warnings: dict[str, list[str]] = {}
    
    # Check for missing query IDs (ground-truth queries not in retrieval results)
    gt_query_ids = set(dataset.queries.keys())
    retrieval_query_ids = set(retrieval_results_dict.keys())
    missing_query_ids = gt_query_ids - retrieval_query_ids
    for query_id in missing_query_ids:
        warnings.setdefault("missing_query_ids", []).append(f"Missing retrieval result for query ID: {query_id}")
    
    # Check for extra query IDs (retrieval results not in ground truth)
    extra_query_ids = retrieval_query_ids - gt_query_ids
    for query_id in extra_query_ids:
        warnings.setdefault("extra_query_ids", []).append(f"Extra retrieval result for query ID: {query_id}")
    
    # Check for queries with no relevant documents (all grades < relevance_threshold)
    for query in dataset.queries.values():
        if all(grade < config.relevance_threshold for grade in query.relevance.values()):
            warnings.setdefault("no_relevant_docs", []).append(
                f"Query ID '{query.query_id}' has no relevant documents (all grades < relevance_threshold={config.relevance_threshold})."
            )
    
    for result in retrieval_results:
        if len(result.retrieved_documents) < max(config.k_values):
            warnings.setdefault("insufficient_retrieved_docs", []).append(
                f"Query ID '{result.query_id}' has fewer retrieved documents ({len(result.retrieved_documents)}) than the maximum k value ({max(config.k_values)})."
            )
    
    return retrieval_results_dict, warnings