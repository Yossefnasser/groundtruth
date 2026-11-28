from dataclasses import dataclass

@dataclass
class GroundTruthQuery:
  query_id: str
  query: str
  relevance: dict[str, int]  # Mapping from document_id to relevance score
  
@dataclass
class GroundTruthDataset:
  dataset_id: str
  version: str
  queries: dict[str, GroundTruthQuery]  # Mapping from query_id to GroundTruthQuery

@dataclass
class RetrievalResult:
  query_id: str
  retrieved_documents: list[str]  # List of document IDs retrieved for the query
  
@dataclass
class EvalConfig:
  metrices: list[str]  # List of evaluation metrics to be used
  k_values: list[int]  # List of k values for metrics like Precision@k, Recall@k, etc.
  relevance_threshold: int = 1  # Minimum relevance score to consider a document as relevant
  aggregation: str = "macro"  # Method to aggregate scores across queries (e.g., mean, median)
  
@dataclass
class EvalReport:
  dataset_id: str
  aggregate_metrics: dict[str, float]  # Mapping from metric name to its aggregated score
  per_query_metrics: dict[str, dict[str, float]]  # Mapping from query_id to its metrics
  warnings: dict[str, list[str]]  # Mapping from query_id to warning messages, if any