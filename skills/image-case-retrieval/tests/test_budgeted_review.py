import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from budgeted_review import apply, image_groups, schedule, seal_write, sealed
from visual_budget_api import parse, usage_summary
from review_release_gate import assess
from hybrid_review_policy import infer as hybrid_infer
from text_evidence_review import parse as parse_text
from head_listwise import parse as parse_order
from unittest.mock import patch
from visual_budget_api import MeteredAPI, ReviewAbstention


class BudgetedReviewTests(unittest.TestCase):
    def test_unreviewed_or_abstained_positive_survives(self):
        snapshot = dict(threshold=1, rows=dict(q=[dict(image="a", score=1.2, selected=True),
                                                dict(image="b", score=.9, selected=False)]))
        policy = dict(drop_grade=1, add_grade=2, protect_margin=2, add_margin=.5, boost=1)
        self.assertEqual(apply(snapshot, {"q": {"a": None, "b": 3}}, policy)["q"]["items"], ["b", "a"])
        self.assertEqual(apply(snapshot, {}, policy)["q"]["items"], ["a"])

    def test_budget_never_changes_original_decisions(self):
        rows = [dict(image=str(i), score=20-i, selected=i<10) for i in range(20)]
        snap = dict(rows=dict(q=rows))
        self.assertEqual(len(schedule(snap, top_k=3, margin=2, cap=5)["q"]), 5)
        self.assertEqual(sum(r["selected"] for r in rows), 10)
        with self.assertRaises(ValueError):
            schedule(snap, top_k=6, cap=5)

    def test_queries_sharing_image_are_independent_and_bounded(self):
        groups = image_groups({str(q): ["a"] for q in range(19)}, group_size=8)
        self.assertEqual([len(qs) for _, qs in groups], [8, 8, 3])
        self.assertEqual(len({q for _, qs in groups for q in qs}), 19)

    def test_seal_rejects_overwrite_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "prediction.json"
            seal_write(p, {"items": ["a"]})
            with self.assertRaises(ValueError):
                seal_write(p, {"items": ["answer"]})
            p.write_text('{"items":[]}', encoding="utf8")
            with self.assertRaises(ValueError):
                sealed(p)

    def test_seals_resume_json_equivalent_tuple_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.json"
            seal_write(path, {"jobs": [("image", ["query"])]})
            seal_write(path, {"jobs": [("image", ["query"])]})
            self.assertEqual(sealed(path), {"jobs": [["image", ["query"]]]})

    def test_text_grades_cannot_silently_shift_image_identity(self):
        self.assertEqual(parse_text({"g": {"1": 3, "0": 0}}, 2), [0, 3])
        self.assertIsNone(parse_text({"g": {"0": 3, "2": 0}}, 2))
        self.assertIsNone(parse_text({"g": [3, 0]}, 2))

    def test_reranker_must_preserve_every_returned_item(self):
        self.assertEqual(parse_order({"order": ["1", "0"]}, ["0", "1"]), ["1", "0"])
        for bad in [["0", "0"], ["0"], ["0", "2"], [{"id": "0"}, "1"]]:
            self.assertIsNone(parse_order({"order": bad}, ["0", "1"]))

    def test_provider_block_propagates_across_query_groups(self):
        class Blocked:
            status_code = 400
            def json(self):
                return {"error": {"code": "data_inspection_failed", "message": "image rejected"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); photo = root / "image.jpg"; photo.write_bytes(b"fixture-image")
            api = MeteredAPI(dict(model="fixture", base_url="https://example.invalid/v1"), "fixture-secret", root / "rpc", 10)
            with patch("visual_budget_api.httpx.post", return_value=Blocked()) as post:
                with self.assertRaises(ReviewAbstention):
                    api.call("first question", photo)
                with self.assertRaises(ReviewAbstention):
                    api.call("different question", photo)
                self.assertEqual(post.call_count, 1)

    def test_rate_limit_halts_without_contending_with_live_retries(self):
        class Limited:
            status_code = 429
            def json(self):
                return {"error": {"code": "rate_limit"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); photo = root / "image.jpg"; photo.write_bytes(b"fixture")
            api = MeteredAPI(dict(model="fixture", base_url="https://example.invalid/v1"), "fixture-secret", root / "rpc", 10)
            with patch("visual_budget_api.httpx.post", return_value=Limited()) as post:
                for question in ("q1", "q2"):
                    with self.assertRaises(RuntimeError):
                        api.call(question, photo)
                self.assertEqual(post.call_count, 1)

    def test_hard_negative_needs_two_evidence_fields(self):
        self.assertIsNone(parse({"a": [[0, "H", "same category", ""]]}, 1))
        self.assertIsNotNone(parse({"a": [[0, "H", "same category", "wrong count"]]}, 1))
        self.assertEqual(parse({"a": [[0, "?", "unknown", ""]]}, 1)[0][0], None)
        self.assertIsNone(parse({"a": [[True, "P", "yes", ""]]}, 1))
        self.assertEqual(parse({"a": [["3", "P", "visible", ""]]}, 1)[0][0], 3)
        self.assertEqual(parse({"a": [[0, "N", "", "wrong object"]]}, 1)[0][2], "wrong object")

    def test_explicit_visual_abstention_cannot_add_text_only_positive(self):
        snap = dict(threshold=1, rows=dict(q=[dict(image="a", score=.9, selected=False)]))
        decision = dict(fusion="override", review_mode="all", drop_grade=0, add_grade=3,
                        protect_margin=2, add_margin=2, text_boost=.5, visual_boost=.5)
        self.assertEqual(hybrid_infer(snap, {"q": {"a": 3}}, {"q": {"a": None}}, decision)["q"]["items"], [])
        self.assertEqual(hybrid_infer(snap, {"q": {"a": 3}}, {}, decision)["q"]["items"], ["a"])

    def test_all_billable_attempts_count_and_unknown_is_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "attempts"; root.mkdir()
            rows = [dict(stage="compact", http_status=200, usage=dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)),
                    dict(stage="compact", http_status=200, usage=dict(prompt_tokens=5, completion_tokens=3, total_tokens=8)),
                    dict(stage="compact", status="transport_error", usage=None)]
            for n, row in enumerate(rows):
                (root / f"{n}.json").write_text(json.dumps(row), encoding="utf8")
            summary = usage_summary(Path(directory))["compact"]
            self.assertEqual((summary["total_tokens"], summary["attempts"], summary["unknown_usage"]), (15, 3, 1))

    def test_gate_cannot_promote_single_metric_gain_or_incomplete_cost(self):
        common = dict(query_scope_sha256="q", gallery_sha256="g", reference_sha256="r",
                      metric_protocol="high-weight-v1", prediction_sha256="sealed", complete=True)
        baseline = dict(common, metrics=dict(ndcg_at_10=.83, precision_micro=.66, recall_micro=.68))
        candidate = dict(common, metrics=dict(ndcg_at_10=.91, precision_micro=.71, recall_micro=.72),
                         calibration_policy_sha256="policy", confirmation=dict(complete=True,
                         query_scope_sha256="confirmation-q", reference_sha256="r", prediction_sha256="confirmation-pred", calibration_policy_sha256="policy",
                         baseline_metrics=dict(ndcg_at_10=.74, precision_micro=.55, recall_micro=.46),
                         candidate_metrics=dict(ndcg_at_10=.80, precision_micro=.60, recall_micro=.52)))
        arm = dict(pair_scope_sha256="pairs", requested_model="vlm", endpoint_sha256="endpoint",
                   measured=True, complete=True, unknown_usage=0)
        tokens = dict(baseline=dict(arm, total_tokens=10000), candidate=dict(arm, total_tokens=6000),
                      paired_relations=64, reduction_ci95_lower=.35)
        self.assertTrue(assess(baseline, candidate, tokens)["promotable"])
        regressive = copy.deepcopy(candidate); regressive["metrics"]["recall_micro"] = .67
        self.assertFalse(assess(baseline, regressive, tokens)["promotable"])
        unknown = copy.deepcopy(tokens); unknown["candidate"]["unknown_usage"] = 1
        self.assertFalse(assess(baseline, candidate, unknown)["promotable"])
        changed = copy.deepcopy(tokens); changed["candidate"]["requested_model"] = "different-vlm"
        self.assertFalse(assess(baseline, candidate, changed)["promotable"])


if __name__ == "__main__":
    unittest.main()
