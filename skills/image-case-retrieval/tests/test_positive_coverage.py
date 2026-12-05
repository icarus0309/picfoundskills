import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extend_visual_coverage import positive_pool
from visual_acceptance import infer


class PositiveCoverageTests(unittest.TestCase):
    def test_wide_query_has_no_cap_on_reviewing_proposed_positives(self):
        rows = [dict(image=str(i), score=1000-i, selected=i < 600) for i in range(700)]
        snap = dict(rows=dict(q=rows))
        selected = positive_pool(snap, {"q": {"650": 3}})["q"]
        self.assertTrue(set(str(i) for i in range(600)) <= set(selected))
        self.assertIn("650", selected)
        self.assertNotIn("699", selected)

    def test_no_positive_query_receives_global_ranked_fallback(self):
        rows = [dict(image=str(i), score=-i, selected=False) for i in range(300)]
        self.assertEqual(len(positive_pool(dict(rows=dict(q=rows)), {})["q"]), 256)

    def test_missing_review_fails_instead_of_inheriting_many_positives(self):
        snap = dict(threshold=1, rows=dict(q=[dict(image="a", score=10, selected=True)]))
        with self.assertRaisesRegex(ValueError, "coverage incomplete"):
            infer(snap, {}, {}, {})

    def test_clear_visual_negative_overrides_even_high_ranker_confidence(self):
        snap = dict(threshold=1, rows=dict(q=[dict(image="a", score=10, selected=True),
                                            dict(image="b", score=.5, selected=False),
                                            dict(image="c", score=.4, selected=False)]))
        decision = dict(accept_grade=2, add_margin=2, grade2_text_guard=False,
                        keep_borderline_base=False, boost=.5)
        result = infer(snap, {"q": {"c": 3}}, {"q": {"a": 0, "b": 3, "c": None}}, decision)
        self.assertEqual(result["q"]["items"], ["b"])


if __name__ == "__main__":
    unittest.main()
