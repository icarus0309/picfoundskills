"""Describe the actual completed search output for platform adapters."""
import hashlib
import json
from pathlib import Path


def write_receipt(out, result, model, reviewed=False, venue_filtered=False):
    out, result = Path(out).resolve(), Path(result).resolve()
    if not result.is_relative_to(out):
        raise ValueError('Search output escapes its run directory')
    prediction = result/'predictions.json'
    if not prediction.is_file():
        raise ValueError('Completed search prediction is missing')
    value = {'schema': 1, 'result_directory': result.relative_to(out).as_posix(),
             'prediction_sha256': hashlib.sha256(prediction.read_bytes()).hexdigest(),
             'model_sha256': hashlib.sha256((Path(model)/'model.json').read_bytes()).hexdigest(),
             'boundary_review': bool(reviewed), 'venue_filter': bool(venue_filtered)}
    temporary = out/'search_receipt.tmp'
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(out/'search_receipt.json')
    return value
