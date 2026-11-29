# groundtruth

A lightweight, modular retrieval evaluation engine for RAG systems.

`groundtruth` lets you score retrieval results against a ground-truth dataset using standard IR metrics — **MRR**, **Recall@K**, and **NDCG@K** — with built-in validation, diagnostic warnings, and human-readable reporting.

---

## Installation

```bash
pip install -e .
```

Or install with dev dependencies (for running tests):

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+.

---

## Quick Start

```python
from groundtruth.models import (
    EvalConfig,
    GroundTruthDataset,
    GroundTruthQuery,
    RetrievalResult,
)
from groundtruth.evaluation.engine import evaluate

# 1. Define your ground-truth dataset
dataset = GroundTruthDataset(
    dataset_id="my_rag_eval",
    version="1.0",
    queries={
        "q1": GroundTruthQuery(
            query_id="q1",
            query="What is the capital of France?",
            relevance={"d1": 3, "d2": 2},
        ),
        "q2": GroundTruthQuery(
            query_id="q2",
            query="Who wrote Romeo and Juliet?",
            relevance={"d3": 3},
        ),
    },
)

# 2. Provide retrieval results from your retriever
results = [
    RetrievalResult(query_id="q1", retrieved_documents=["d1", "d9", "d2"]),
    RetrievalResult(query_id="q2", retrieved_documents=["d9", "d3"]),
]

# 3. Configure the evaluation
config = EvalConfig(
    metrics=["mrr", "recall", "ndcg"],
    k_values=[1, 3, 5, 10],
    relevance_threshold=2,
)

# 4. Run evaluation
report = evaluate(dataset, results, config)

# 5. Inspect results
print(report.aggregate_metrics)      # e.g. {"mrr": 0.75, "recall@3": 1.0, ...}
print(report.per_query_metrics)      # per-query breakdown
print(report.warnings)               # diagnostic warnings (missing docs, etc.)
```

---

## Core Concepts

### Data Models

| Model | Fields | Description |
|-------|--------|-------------|
| `GroundTruthQuery` | `query_id: str`, `query: str`, `relevance: dict[str, int]` | A single query with its relevant documents and graded relevance scores. |
| `GroundTruthDataset` | `dataset_id: str`, `version: str`, `queries: dict[str, GroundTruthQuery]` | The full ground-truth dataset keyed by query ID. |
| `RetrievalResult` | `query_id: str`, `retrieved_documents: list[str]` | Documents returned by your retriever for a given query. |
| `EvalConfig` | `metrics: list[str]`, `k_values: list[int]`, `relevance_threshold: int = 1`, `aggregation: str = "macro"` | Evaluation configuration. |
| `EvalReport` | `dataset_id: str`, `aggregate_metrics: dict[str, float]`, `per_query_metrics: dict[str, dict[str, float]]`, `warnings: dict[str, list[str]]` | The evaluation result. |

### Supported Metrics

| Metric | Config key | Output key pattern | Description |
|--------|-----------|-------------------|-------------|
| Mean Reciprocal Rank | `"mrr"` | `mrr` | Reciprocal rank of the first relevant document. |
| Recall@K | `"recall"` | `recall@{k}` | Fraction of relevant documents retrieved in the top-K. |
| NDCG@K | `"ndcg"` | `ndcg@{k}` | Normalized Discounted Cumulative Gain at K. |

### Validation & Warnings

Before scoring, `evaluate()` runs `validate_and_align()`, which:

- Rejects empty `k_values` or `metrics`.
- Requires all `k > 0`.
- Requires `relevance_threshold >= 1`.
- Requires metrics to be one of `mrr`, `ndcg`, `recall`.
- Raises `ValueError` on **duplicate** `RetrievalResult` query IDs.
- Emits non-fatal warnings for:
  - `missing_query_ids` — ground-truth queries with no retrieval result.
  - `extra_query_ids` — retrieval results not in the ground truth.
  - `no_relevant_docs` — queries where no document meets the threshold.
  - `insufficient_retrieved_docs` — fewer retrieved docs than max `k`.

Queries with no relevant documents (below threshold) are excluded from the macro-average.

---

## Reporting

Two built-in formatters are available in `groundtruth.reporting`:

```python
from groundtruth.reporting.formatter import format_json, format_terminal

# JSON output
print(format_json(report, indent=2))

# Human-readable terminal summary
print(format_terminal(report, primary_metric="mrr", worst_n=3))
```

`format_terminal` prints aggregate metrics, validation warnings, and a diagnostic slice of the lowest-scoring queries.

---

## Running Tests

```bash
pip install -e ".[dev]"
python -m pytest
```

---

## Project Structure

```
groundtruth/
├── pyproject.toml          # Package config (setuptools)
├── README.md               # This file
├── src/
│   └── groundtruth/
│       ├── __init__.py     # Public API exports
│       ├── models.py       # Dataclasses (Query, Dataset, Result, Config, Report)
│       ├── validation.py   # validate_and_align() — pre-evaluation checks
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── engine.py   # evaluate() — main entry point
│       ├── metrics/
│       │   ├── mrr.py      # Mean Reciprocal Rank
│       │   ├── recall.py   # Recall@K
│       │   └── ndcg.py     # NDCG@K
│       └── reporting/
│           ├── __init__.py
│           └── formatter.py# JSON and terminal formatters
└── tests/
    ├── __init__.py
    ├── test_engine.py      # End-to-end evaluate() tests
    └── test_metrics.py     # Metric unit tests
```

---

## License

MIT
