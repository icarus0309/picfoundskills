import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ranking_metrics import evaluate, score_case


class RankingMetricsTest(unittest.TestCase):
    def test_order_and_unavailable_reference_stay_in_denominator(self):
        row = score_case({'relevant': ['h1', 'h2'], 'reference_count': 3},
                         {'items': ['bad', 'h2', 'h1', 'h1']})
        self.assertEqual((row['tp'], row['fp'], row['fn']), (2, 1, 1))
        self.assertAlmostEqual(row['ndcg_at_10_high'],
                               (1/math.log2(3)+1/2)/(1+1/math.log2(3)+1/2))
        self.assertEqual(row['p_at_10_high'], .2)
        self.assertEqual(row['r_at_10_high'], 2/3)
        self.assertEqual(row['top1_acc'], 0)

    def test_empty_output_is_zero_recall_but_precision_unavailable(self):
        row = score_case({'relevant': ['h']}, {'items': []})
        self.assertIsNone(row['precision_strict'])
        self.assertEqual(row['recall_strict'], 0)
        self.assertEqual(row['ndcg_at_10_high'], 0)

    def test_empty_reference_does_not_inflate_ndcg(self):
        cohort = {'references': {'positive': {'relevant': ['h']}, 'empty': {'relevant': []}},
                  'systems': {'run': {'predictions': {'positive': {'items': ['bad']}, 'empty': {'items': []}}}}}
        result = evaluate(cohort)['run']
        self.assertEqual(result['macro']['ndcg_at_10_high'], {'value': 0, 'count': 1})
        self.assertEqual(result['macro']['recall_strict']['value'], .5)

    def test_unordered_outputs_and_mixed_scopes_are_rejected(self):
        with self.assertRaises(ValueError):
            score_case({'relevant': ['h']}, {'items': {'h'}})
        with self.assertRaises(ValueError):
            evaluate({'references': {'a': {'relevant': []}}, 'systems': {'run': {'predictions': {}}}})


if __name__ == '__main__':
    unittest.main()
