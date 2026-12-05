"""Successful-response usage is a lower bound, never a complete attempt bill."""
from pathlib import Path
import pipeline as p


def summarize(directory):
    result = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                  cached_responses=0, unknown_usage=0,
                  scope="successful_cached_responses_only; transport_and_failed_attempts_not_fully_metered",
                  complete_attempt_accounting=False)
    for file in (Path(directory) / "cache").glob("*.json"):
        row = p.read_json(file)
        result["cached_responses"] += 1
        usage = row.get("usage")
        if not isinstance(usage, dict) or any(type(usage.get(k)) is not int for k in
                    ("prompt_tokens", "completion_tokens", "total_tokens")):
            result["unknown_usage"] += 1
            continue
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            result[key] += usage[key]
    return result
