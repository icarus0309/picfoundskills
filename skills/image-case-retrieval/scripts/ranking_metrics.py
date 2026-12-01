"""Score frozen ordered retrieval lists. This module does not generate predictions."""
import argparse
import json
import math
from pathlib import Path
import statistics


def ordered_unique(items):
    if not isinstance(items, list) or not all(isinstance(item, str) and item for item in items):
        raise ValueError('Items must be an ordered list of nonempty identifiers')
    return list(dict.fromkeys(items))


def score_case(reference, prediction):
    relevant = set(reference['relevant'])
    count = reference.get('reference_count', len(relevant))
    if type(count) is not int or count < len(relevant) or count < 0:
        raise ValueError('Invalid reference denominator')
    ordered = ordered_unique(prediction['items'])
    actual = set(ordered)
    hits = len(actual & relevant)
    n = len(ordered)
    top10 = len(set(ordered[:10]) & relevant)
    result = dict(tp=hits, fp=n-hits, fn=count-hits, reference=count, returned=n,
                  precision_strict=hits/n if n else None,
                  recall_strict=hits/count if count else float(not n),
                  p_at_30_high=len(set(ordered[:30]) & relevant)/len(ordered[:30]) if ordered[:30] else 0.0)
    ranked = ['ndcg_at_10_high', 'top1_acc', 'top10_acc', 'top10_consistent', 'p_at_10_high',
              'hit_at_10', 'r_at_10_high', 'r_at_50_high', 'r_at_100_high']
    result.update({key: None for key in ranked})
    if count:
        ideal = sum(1/math.log2(i+2) for i in range(min(10, count)))
        dcg = sum(1/math.log2(i+2) for i, item in enumerate(ordered[:10]) if item in relevant)
        result.update(ndcg_at_10_high=dcg/ideal,
                      top1_acc=float(bool(ordered and ordered[0] in relevant)),
                      top10_acc=top10/min(10, count),
                      top10_consistent=float(n >= 5 and all(item in relevant for item in ordered[:5])),
                      p_at_10_high=top10/10, hit_at_10=float(top10 > 0),
                      **{f'r_at_{k}_high': len(set(ordered[:k]) & relevant)/count for k in (10, 50, 100)})
    for key in ['function_pass', 'latency_ms']:
        if key in prediction:
            value = prediction[key]
            if key == 'function_pass':
                if type(value) is not bool:
                    raise ValueError('function_pass must be boolean')
                result[key] = float(value)
            else:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid measured latency')
                result[key] = value
    return result


def percentile_inc(values, p):
    ordered = sorted(values)
    pos = (len(ordered)-1)*p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo]*(1-(pos-lo))+ordered[hi]*(pos-lo)


def evaluate(cohort):
    refs = cohort['references']
    outputs = {}
    for name, system in cohort['systems'].items():
        if set(system['predictions']) != set(refs):
            raise ValueError('Different query scopes: '+name)
        cases = {qid: score_case(reference, system['predictions'][qid]) for qid, reference in refs.items()}
        values = list(cases.values())
        keys = ['precision_strict', 'recall_strict', 'ndcg_at_10_high', 'top1_acc', 'top10_acc',
                'top10_consistent', 'p_at_10_high', 'p_at_30_high', 'hit_at_10',
                'r_at_10_high', 'r_at_50_high', 'r_at_100_high', 'function_pass']
        macro = {}
        for key in keys:
            measured = [row[key] for row in values if row.get(key) is not None]
            macro[key] = {'value': statistics.mean(measured) if measured else None, 'count': len(measured)}
        micro_rows = values if cohort.get('micro_scope') == 'all_cases' else [r for r in values if r['reference']]
        total = {key: sum(r[key] for r in micro_rows) for key in ['tp', 'fp', 'fn', 'reference', 'returned']}
        ratio = lambda n, d: n/d if d else None
        micro = {**total, 'precision': ratio(total['tp'], total['returned']),
                 'recall': ratio(total['tp'], total['reference']),
                 'f1': ratio(2*total['tp'], 2*total['tp']+total['fp']+total['fn'])}
        latencies = [r['latency_ms'] for r in values if 'latency_ms' in r]
        outputs[name] = {'cases': cases, 'macro': macro, 'micro': micro,
                         'queries': len(values), 'high_weight_queries': sum(r['reference'] > 0 for r in values),
                         'latency': {'mean_ms': statistics.mean(latencies), 'p95_ms': percentile_inc(latencies, .95),
                                     'count': len(latencies)} if latencies else None}
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding='utf8'))
    result = {name: evaluate(cohort) for name, cohort in benchmark['cohorts'].items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({name: {s: {'ndcg_at_10_high': r['macro']['ndcg_at_10_high'],
                                'precision_micro': r['micro']['precision'], 'recall_micro': r['micro']['recall']}
                            for s, r in systems.items()} for name, systems in result.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
