from groundtruth.models import GroundTruthDataset, RetrievalResult, EvalConfig, EvalReport
from groundtruth.validation import validate_and_align
from groundtruth.metrics.mrr import reciprocal_rank as mrr
from groundtruth.metrics.ndcg import ndcg_at_k
from groundtruth.metrics.recall import recall_at_k


def evaluate(
    dataset: GroundTruthDataset,
    retrieval_results: list[RetrievalResult],
    config: EvalConfig,
) -> EvalReport:
    retrieval_results_dict, warnings = validate_and_align(
        dataset, retrieval_results, config
    )

    aggregate_metrics: dict[str, float] = {}
    per_query_metrics: dict[str, dict[str, float]] = {}

    for query_id, gt_query in dataset.queries.items():
        if query_id not in retrieval_results_dict:
            continue

        if all(
            grade < config.relevance_threshold
            for grade in gt_query.relevance.values()
        ):
            continue

        retrieved_docs = retrieval_results_dict[query_id].retrieved_documents
        query_metrics: dict[str, float] = {}

        if "mrr" in config.metrics:
            query_metrics["mrr"] = mrr(
                retrieved_docs, gt_query.relevance, config.relevance_threshold
            )

        if "ndcg" in config.metrics:
            for k in config.k_values:
                query_metrics[f"ndcg@{k}"] = ndcg_at_k(
                    retrieved_docs, gt_query.relevance, k
                )

        if "recall" in config.metrics:
            for k in config.k_values:
                query_metrics[f"recall@{k}"] = recall_at_k(
                    retrieved_docs, gt_query.relevance, k, config.relevance_threshold
                )

        per_query_metrics[query_id] = query_metrics

    if per_query_metrics:
        first_query_scores = next(iter(per_query_metrics.values()))
        for metric_key in first_query_scores:
            aggregate_metrics[metric_key] = (
                sum(scores[metric_key] for scores in per_query_metrics.values())
                / len(per_query_metrics)
            )

    return EvalReport(
        dataset_id=dataset.dataset_id,
        aggregate_metrics=aggregate_metrics,
        per_query_metrics=per_query_metrics,
        warnings=warnings,
    )