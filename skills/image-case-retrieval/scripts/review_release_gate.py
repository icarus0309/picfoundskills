"""Fail closed before replacing a live retrieval policy; no deployment side effects."""
import argparse
import json
import math
from pathlib import Path

from budgeted_review import sealed, seal_write, digest


def validate_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def assess(baseline, candidate, token_benchmark):
    reasons = []
    for key in ("query_scope_sha256", "gallery_sha256", "reference_sha256", "metric_protocol"):
        if not baseline.get(key) or baseline.get(key) != candidate.get(key):
            reasons.append("different_or_missing_" + key)
    for label, artifact in (("baseline", baseline), ("candidate", candidate)):
        if not artifact.get("prediction_sha256") or not artifact.get("complete"):
            reasons.append(label + "_predictions_incomplete_or_unsealed")
    if not candidate.get("calibration_policy_sha256"):
        reasons.append("candidate_policy_not_frozen")
    changes = {}
    for key in ("ndcg_at_10", "precision_micro", "recall_micro"):
        old, new = baseline.get("metrics", {}).get(key), candidate.get("metrics", {}).get(key)
        if not all(validate_number(v) and 0 <= v <= 1 for v in (old, new)):
            reasons.append("invalid_" + key)
            continue
        changes[key] = new - old
        if new <= old:
            reasons.append(key + "_did_not_improve")
    # The exact paired workload must be identical. No mixing 27B historical
    # token counts with Flash, partial completion with full runs, or estimates
    # with measured usage. Sampling scope is explicit and cannot imply a full
    # production cost comparison.
    reduction = None
    old, new = token_benchmark.get("baseline", {}), token_benchmark.get("candidate", {})
    for key in ("pair_scope_sha256", "requested_model", "endpoint_sha256"):
        if not old.get(key) or old.get(key) != new.get(key):
            reasons.append("token_benchmark_different_or_missing_" + key)
    for label, arm in (("baseline", old), ("candidate", new)):
        if arm.get("measured") is not True or arm.get("complete") is not True:
            reasons.append(label + "_tokens_not_complete_measurements")
        if arm.get("unknown_usage") != 0:
            reasons.append(label + "_tokens_have_unknown_usage")
    a, b = old.get("total_tokens"), new.get("total_tokens")
    if not validate_number(a) or a <= 0 or not validate_number(b) or b < 0:
        reasons.append("invalid_token_totals")
    else:
        reduction = 1-b/a
        if reduction < .30:
            reasons.append("token_reduction_below_30_percent")
    if token_benchmark.get("paired_relations", 0) < 64:
        reasons.append("token_pilot_fewer_than_64_paired_relations")
    lower = token_benchmark.get("reduction_ci95_lower")
    if not validate_number(lower) or lower < .30:
        reasons.append("token_reduction_lower_confidence_bound_below_30_percent")
    # Historical test sets were already inspected in earlier work. They can
    # diagnose progress, but require a separately frozen confirmation cohort.
    confirmation = candidate.get("confirmation", {})
    if (confirmation.get("complete") is not True or
            not all(confirmation.get(k) for k in ("query_scope_sha256", "reference_sha256", "prediction_sha256", "calibration_policy_sha256"))):
        reasons.append("independent_confirmation_missing_or_regressive")
    else:
        for key in ("ndcg_at_10", "precision_micro", "recall_micro"):
            before = confirmation.get("baseline_metrics", {}).get(key)
            after = confirmation.get("candidate_metrics", {}).get(key)
            if not all(validate_number(v) and 0 <= v <= 1 for v in (before, after)) or after < before:
                reasons.append("independent_confirmation_" + key + "_missing_or_regressive")
    goals = dict(ndcg_at_10=.90, precision_micro=.70, recall_micro=.70)
    attained = {k: validate_number(candidate.get("metrics", {}).get(k)) and candidate["metrics"][k] >= v
                for k, v in goals.items()}
    attained["vlm_token_reduction"] = reduction is not None and reduction >= .30
    return dict(promotable=not reasons, reasons=reasons, changes=changes,
                measured_token_reduction=reduction, target_attained=attained,
                all_targets_attained=all(attained.values()),
                activation="pending_jobs_only_with_frozen_new_policy; never mutate_running_jobs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "tokens", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    inputs = [sealed(path) for path in (a.baseline, a.candidate, a.tokens)]
    result = assess(*inputs)
    seal_write(a.out, dict(result, evidence_sha256=digest(inputs)))
    print(json.dumps(result, ensure_ascii=False))
