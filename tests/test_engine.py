import pytest # type: ignore
from groundtruth.models import (
    EvalConfig,
    GroundTruthDataset,
    GroundTruthQuery,
    RetrievalResult,
)
from groundtruth.evaluation.engine import evaluate


def test_evaluate_happy_path_and_warnings():
    dataset = GroundTruthDataset(
        dataset_id="test_suite",
        version="1.0",
        queries={
            "q1": GroundTruthQuery(
                query_id="q1",
                query="Query 1",
                relevance={"d1": 3, "d2": 2},
            ),
            "q2": GroundTruthQuery(
                query_id="q2",
                query="Query 2",
                relevance={"d3": 3},
            ),
            "q_missing": GroundTruthQuery(
                query_id="q_missing",
                query="Missing from retriever",
                relevance={"d4": 3},
            ),
            "q_no_rel": GroundTruthQuery(
                query_id="q_no_rel",
                query="No docs meet threshold",
                relevance={"d5": 1},
            ),
        },
    )

    results = [
        RetrievalResult(query_id="q1", retrieved_documents=["d1", "d9", "d2"]),
        # Fewer than k=3 docs -> triggers warning, still scores normally
        RetrievalResult(query_id="q2", retrieved_documents=["d9", "d3"]),
        RetrievalResult(query_id="q_no_rel", retrieved_documents=["d5", "d9", "d8"]),
        RetrievalResult(query_id="q_extra", retrieved_documents=["d1", "d2", "d3"]),
    ]

    config = EvalConfig(k_values=[3], metrics=["recall", "mrr", "ndcg"], relevance_threshold=2)
    report = evaluate(dataset, results, config)

    # Only q1 and q2 should be evaluated (q_missing and q_no_rel excluded from macro avg)
    assert set(report.per_query_metrics.keys()) == {"q1", "q2"}
    assert report.aggregate_metrics["recall@3"] == pytest.approx(1.0)
    assert report.aggregate_metrics["mrr"] == pytest.approx(0.75)  # (1.0 + 0.5) / 2

    # Soft warnings captured without crashing
    assert "missing_query_ids" in report.warnings
    assert "extra_query_ids" in report.warnings
    assert "no_relevant_docs" in report.warnings
    assert "insufficient_retrieved_docs" in report.warnings


def test_duplicate_query_id_raises():
    dataset = GroundTruthDataset(
        dataset_id="dup_test",
        version="1.0",
        queries={"q1": GroundTruthQuery(query_id="q1", query="Q1", relevance={"d1": 3})},
    )
    results = [
        RetrievalResult(query_id="q1", retrieved_documents=["d1"]),
        RetrievalResult(query_id="q1", retrieved_documents=["d2"]),
    ]
    config = EvalConfig(k_values=[1], metrics=["mrr"], relevance_threshold=1)

    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(dataset, results, config)