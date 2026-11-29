import json
from groundtruth.models import EvalReport


def format_json(report: EvalReport, indent: int = 2) -> str:
    """Serialize an EvalReport into a deterministic JSON string."""
    payload = {
        "dataset_id": report.dataset_id,
        "evaluated_queries": len(report.per_query_metrics),
        "aggregate_metrics": report.aggregate_metrics,
        "warnings": report.warnings,
        "per_query_metrics": report.per_query_metrics,
    }
    return json.dumps(payload, indent=indent)


def format_terminal(
    report: EvalReport,
    primary_metric: str | None = None,
    worst_n: int = 3,
) -> str:
    """Format an EvalReport into a human-readable diagnostic terminal summary."""
    lines: list[str] = []
    border = "=" * 56

    lines.append(border)
    lines.append(f"GROUNDTRUTH EVALUATION REPORT — Dataset: {report.dataset_id}")
    lines.append(f"Evaluated Queries: {len(report.per_query_metrics)}")
    lines.append(border)

    # 1. Aggregate Metrics
    lines.append("\n[Aggregate Metrics]")
    if not report.aggregate_metrics:
        lines.append("  No queries evaluated.")
    else:
        for metric, score in report.aggregate_metrics.items():
            lines.append(f"  {metric:<16} {score:.4f}")

    # 2. Validation & Diagnostic Warnings
    lines.append("\n[Validation Warnings]")
    if not report.warnings:
        lines.append("  None — dataset and retrieval outputs aligned cleanly.")
    else:
        for category, messages in report.warnings.items():
            lines.append(f"  * {category} ({len(messages)}):")
            for msg in messages:
                lines.append(f"      - {msg}")

    # 3. Lowest-Scoring Queries (Diagnostic Slice)
    if report.per_query_metrics and worst_n > 0:
        sort_key = (
            primary_metric
            if primary_metric in next(iter(report.per_query_metrics.values()))
            else next(iter(next(iter(report.per_query_metrics.values())).keys()))
        )
        ranked = sorted(
            report.per_query_metrics.items(),
            key=lambda item: item[1][sort_key],
        )[:worst_n]

        lines.append(f"\n[Lowest {len(ranked)} Queries by {sort_key}]")
        for qid, scores in ranked:
            score_str = " | ".join(f"{k}: {v:.4f}" for k, v in scores.items())
            lines.append(f"  {qid:<12} -> {score_str}")

    lines.append("\n" + border)
    return "\n".join(lines)