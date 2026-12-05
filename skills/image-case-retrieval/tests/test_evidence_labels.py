import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evidence_labels import convert
from cached_usage import summarize


class EvidenceLabelsTests(unittest.TestCase):
    def test_negative_split_never_changes_a_frozen_positive_set(self):
        self.assertEqual(convert(True,[0,'N','wrong object',''])['state'],'1')
        self.assertEqual(convert(False,[3,'P','visible object',''])['state'],'?')
        self.assertEqual(convert(False,[0,'H','same category','wrong color'])['state'],'H')
        self.assertEqual(convert(False,[None,'?','missing location',''])['state'],'?')

    def test_hard_negative_requires_both_evidence_fields(self):
        with self.assertRaises(ValueError):
            convert(False,[0,'H','same category',''])

    def test_unknown_cached_usage_is_not_certified_as_zero_cost(self):
        with tempfile.TemporaryDirectory() as d:
            cache=Path(d)/'cache';cache.mkdir()
            (cache/'one.json').write_text(json.dumps(dict(usage={})))
            (cache/'two.json').write_text(json.dumps(dict(usage=dict(prompt_tokens=5,completion_tokens=2,total_tokens=7))))
            value=summarize(Path(d))
            self.assertEqual((value['total_tokens'],value['unknown_usage']),(7,1))
            self.assertFalse(value['complete_attempt_accounting'])
