"""Recompute the anonymized historical and external-service comparisons offline."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'skills/image-case-retrieval/scripts'))
from ranking_metrics import evaluate


def close(actual, expected, location='root'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError('Different fields: '+location)
        for key in expected:
            close(actual[key], expected[key], location+'/'+key)
    elif type(expected) in (float, int):
        if not math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError('Different metric: '+location)
    elif actual != expected:
        raise ValueError('Different value: '+location)


def verify(directory):
    for name, digest in json.loads((directory/'seal.json').read_text(encoding='utf8')).items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Changed benchmark file: '+name)
    data = json.loads((directory/'benchmark.json').read_text(encoding='utf8'))
    expected = json.loads((directory/'summary.json').read_text(encoding='utf8'))
    for name, cohort in data['cohorts'].items():
        result = {system: {k: v for k, v in metrics.items() if k != 'cases'}
                  for system, metrics in evaluate(cohort).items()}
        close(result, expected[name], name)
    peer = json.loads((directory/'peer-reported.json').read_text(encoding='utf8'))
    if peer['verification'] != 'reported_only' or peer['per_query_results_available']:
        raise ValueError('Reference summary must not be presented as independently replayed')
    print('Verified all historical/shared-query/full-service metrics; peer summary remains reported-only.')


if __name__ == '__main__':
    verify(ROOT/'benchmarks/ranking-comparison-20261201')
