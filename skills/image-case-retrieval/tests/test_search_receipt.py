import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from search_receipt import write_receipt


class SearchReceiptTest(unittest.TestCase):
    def test_receipt_points_to_completed_reviewed_output_instead_of_initial_ranker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'run';result=out/'venue-result';result.mkdir(parents=True)
            model=root/'model';model.mkdir()
            (model/'model.json').write_text('{}')
            (result/'predictions.json').write_text('{"ranker": {"q": ["i"]}}')
            proof=write_receipt(out,result,model,True,True)
            self.assertEqual(proof['result_directory'],'venue-result')
            self.assertTrue(proof['boundary_review'])
            self.assertEqual(json.loads((out/'search_receipt.json').read_text()),proof)
            with self.assertRaises(ValueError):write_receipt(out,root,model)


if __name__ == '__main__':unittest.main()
