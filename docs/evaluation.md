# Evaluation

The project ships a small retrieval-evaluation framework: `RAGEvaluator` (`src/evaluation/metrics.py`) plus two scripts under `scripts/`.

---

## Metrics Glossary

All metrics are computed on ranked retrieval results against a set of known-relevant document IDs.

| Metric | Question it answers | Formula |
|--------|---------------------|---------|
| Precision@k | Of the top-k retrieved docs, how many are relevant? | `relevant_in_top_k / min(k, len(retrieved))` |
| Recall@k | Of all relevant docs, how many were found in the top-k? | `relevant_found_in_top_k / len(relevant)` (1.0 if there are no relevant docs) |
| MRR (Mean Reciprocal Rank) | How high does the first relevant doc rank? | `1 / rank_of_first_relevant` (0 if none) |
| Hit Rate@k | Did at least one relevant doc make the top-k? | `1` if any relevant doc is in the top-k, else `0` |

## RAGEvaluator API

```python
from src.evaluation.metrics import RAGEvaluator

evaluator = RAGEvaluator(k=5)          # default k=5

evaluator.evaluate_single_query(retrieved_ids, relevant_ids, k=None)
# -> {"precision@5", "recall@5", "mrr", "hit_rate@5", "num_retrieved", "num_relevant"}

evaluator.evaluate_dataset(results)    # list of {"retrieved_ids": [...], "relevant_ids": [...]}
# -> {"avg_precision@5", "avg_recall@5", "avg_mrr", "avg_hit_rate@5",
#     "total_queries", "total_retrieved_docs", "total_relevant_docs", "k"}
```

Individual methods (`precision_at_k`, `recall_at_k`, `mrr`, `hit_rate`) are also public if you need them separately.

---

## Datasets

### `data/test_dataset.json`

A list of items:

```json
[
  {"query": "...", "relevant_doc_ids": ["doc_1"]}
]
```

Two producers exist:

- **`scripts/generate_test_dataset.py`** - 28 hand-written Persian/English seed queries mapped to the 6 sample documents, expanded with rephrasing variations (x4) and padded to 100 items, shuffled, and saved. Run it to (re)generate the 100-query dataset.
- **`scripts/evaluate_system.py` fallback** - if the file is missing, the evaluator creates a default 10-query dataset instead. The file currently checked into `data/` is such a 10-query fallback file.

### `data/evaluation_results.json`

Output of the evaluation run:

```json
{
  "metrics": { "avg_precision@5": 0.2, "avg_recall@5": 1.0, "avg_mrr": 1.0, "avg_hit_rate@5": 1.0, ... },
  "results": [ { "query": ..., "retrieved_ids": [...], "relevant_ids": [...], "answer": ..., "success": ..., "error": ... } ],
  "total_queries": 10,
  "k": 5
}
```

---

## Running an Evaluation

```bash
# 1. Make sure the vector store has documents
python scripts/ingest_data.py

# 2. (Optional) generate the 100-query dataset
python scripts/generate_test_dataset.py

# 3. Run the evaluation (default limit=10)
python scripts/evaluate_system.py
```

What the script does:

1. Builds the full pipeline (same components as `main.py`, minus cache/memory).
2. Loads the dataset and takes the first `limit` queries (edit `asyncio.run(evaluate(limit=10))` at the bottom to change it; `limit=None` processes everything).
3. For each query: runs the **full pipeline** for the answer, and additionally queries the vector store **directly** (top-10) to obtain `retrieved_ids` for scoring.
4. Aggregates metrics with `RAGEvaluator(k=5)` and writes `data/evaluation_results.json`.

> Note: the scored ranking comes from a direct top-10 vector search - it measures raw retrieval quality, not the Planner/Reasoner filtering.

---

## Current Results (checked-in run, 10 queries, k=5)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| avg Precision@5 | 0.20 | With only 1 relevant doc per query among ~6 total docs, at most 1 of 5 retrieved slots can be relevant (1/5 = 0.2) |
| avg Recall@5 | 1.00 | The relevant doc is always retrieved within top-5 |
| avg MRR | 1.00 | The relevant doc always ranks **first** |
| avg Hit Rate@5 | 1.00 | Always at least one hit |
| total retrieved / relevant | 60 / 10 | 6 docs x 10 queries; one relevant per query |

These numbers are strong but measured on a tiny 6-document corpus - they mainly prove the plumbing works end-to-end, not production-level retrieval quality.

## Improving the Evaluation

- Grow the corpus (more documents) and regenerate the 100-query dataset, then run with `limit=None`.
- Score the **pipeline's** final ranked docs (post-Planner/Reasoner) in addition to raw vector search.
- Sweep multiple k values (1, 3, 5, 10) for a fuller picture.
- Add answer-quality metrics (faithfulness/groundedness) - the framework currently evaluates retrieval only.
- Persist per-query latencies in the results file for regression tracking.