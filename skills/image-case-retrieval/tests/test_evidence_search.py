import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pipeline as p
from lexical_facts import family_inventory
from weighted_retrieval import sha
from evidence_search import standard_result, validate_gallery_views
from boundary_review import read_parent
from media_identity import validate_media_file
import os


def gallery(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    inv = dict(images=rows)
    p.write_json(root / "inventory.json", inv)
    p.write_json(root / "weighted_docs.json", {r["id"]: {"summary": "fixture"} for r in rows})
    p.write_json(root / "gallery.json", dict(inventory=family_inventory(inv), index="fixture-index",
                 docs_sha256=sha(root / "weighted_docs.json")))
    return root


class EvidenceSearchTests(unittest.TestCase):
    def test_timestamp_transport_requires_verified_content_and_source_binding(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "image.jpg"; path.write_bytes(b"photo")
            actual = path.stat().st_mtime_ns
            row = dict(size=5, mtime_ns=actual+17)
            receipt = dict(size=5, source_mtime_ns=actual+17, local_mtime_ns=actual, sha256=sha(path))
            with self.assertRaises(ValueError):
                validate_media_file(path, row)
            self.assertEqual(validate_media_file(path, row, receipt), "verified_transport_sha256")
            path.write_bytes(b"other"); os.utime(path, ns=(actual, actual))
            with self.assertRaises(ValueError):
                validate_media_file(path, row, receipt)

    def test_preview_view_preserves_original_identity_and_all_images(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = gallery(root / "source", [dict(id="i", path="folder/source.jpg", size=1000, mtime_ns=1)])
            view = gallery(root / "view", [dict(id="i", path="I00000.jpg", size=100, mtime_ns=2,
                           original_path="folder\\source.jpg", original_size=1000)])
            self.assertEqual(validate_gallery_views(source, view)["images"], 1)
            gallery(view, [dict(id="i", path="I00000.jpg", size=100, mtime_ns=2,
                               original_path="different.jpg", original_size=1000)])
            with self.assertRaises(ValueError):
                validate_gallery_views(source, view)

    def test_standard_output_preserves_rank_and_rejects_post_seal_change(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            g = gallery(root / "gallery", [dict(id=i, path=i+".jpg", size=1, mtime_ns=1) for i in ["a", "b", "c"]])
            snapshot = dict(queries={"q": "fixture"}, features="features", model="model",
                            rows={"q": [dict(image="a", score=10), dict(image="b", score=9), dict(image="c", score=8)]})
            pred = {"q": {"items": ["b", "a"]}}
            out = root / "result"
            standard_result(g, snapshot, pred, out, {"recipe": "frozen"})
            data, _, _ = read_parent(out)
            self.assertEqual(data["ranker"]["q"], ["b", "a"])
            with (out / "matches.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["image_id"] for r in rows], ["b", "a"])
            self.assertGreater(float(rows[0]["score"]), float(rows[1]["score"]))
            before = sha(out / "matches.csv")
            standard_result(g, snapshot, pred, out, {"recipe": "frozen"})
            with self.assertRaises(ValueError):
                standard_result(g, snapshot, {"q": {"items": ["a", "b"]}}, out, {"recipe": "frozen"})
            self.assertEqual(before, sha(out / "matches.csv"))


if __name__ == "__main__":
    unittest.main()
