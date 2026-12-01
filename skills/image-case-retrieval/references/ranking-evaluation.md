# Reproduce ranking metrics

`scripts/ranking_metrics.py` grades already frozen ordered outputs. It performs
no prediction, network request or model selection. Retain the serving order;
do not convert an unordered positive set into an allegedly measured ranking.

The input JSON contains `cohorts`. Each cohort has `references` keyed by query
ID and `systems`, each with a matching `predictions` map. A reference supplies
`relevant` identifiers and optionally `reference_count`; a prediction supplies
an ordered `items` list. The separate denominator retains unavailable fid
references and multiple fid references represented by a single local image.
The scorer credits a returned identity at most once and preserves its first
occurrence. Use the same identity normalization and references for all systems.

```powershell
python scripts/ranking_metrics.py --benchmark <sealed-benchmark.json> --out <metrics.json>
```

NDCG@10 uses binary high-weight relevance and averages queries with nonempty
references. P@10 has ten fixed slots. R@K divides by the full reference count.
Strict precision averages nonempty returned lists, while empty returns retain
zero recall. The original E2E “Top10 consecutive” metric means the first five
positions are positive. Report valid query counts alongside macro metrics.

Historical Skill precision/coverage are relation micro averages. The E2E strict
precision headline is a query macro average. Do not compare those as the same
metric. Query scope and reference revision must also match before calculating
improvement. Hard-negative classification requires its own reference labels;
retrieval NDCG does not measure three-class labeling accuracy.

See [the reproducible comparison](../../../docs/evaluation-ranking-comparison.md)
for the 153-query historical group, a separately retrained 115-query group,
and the full external-service run. The colleague's reference result is a
reported aggregate only; it is not inserted into a shared-query comparison.
