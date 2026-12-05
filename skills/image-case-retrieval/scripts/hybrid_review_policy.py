"""Calibrate on an explicit calibration partition; apply without any references.

Late fusion of frozen ranker scores, text-evidence grades, visual grades, and
existing explicit-place constraints. Every choice is sealed before validation.
"""
import argparse
import itertools
import json
from pathlib import Path

import pipeline as p
from budgeted_review import sealed, seal_write, digest, schedule, image_groups
from weighted_retrieval import sha


def eligibility(snapshot, plans, docs):
    from lexical_venue import applies, proof
    for q, query in snapshot["queries"].items():
        if plans[q]["query"] != query:
            raise ValueError("Query plan mismatch")
    return {q: {r["image"] for r in rows if not applies(plans[q]) or proof(docs[r["image"]], plans[q])}
            for q, rows in snapshot["rows"].items()}


def infer(snapshot, text, visual, decision, allowed=None):
    predictions = {}
    for q, rows in snapshot["rows"].items():
        selected = []
        for rank, row in enumerate(rows):
            i, score = row["image"], row["score"]
            if allowed is not None and i not in allowed[q]:
                continue
            tg, vg = text.get(q, {}).get(i), visual.get(q, {}).get(i)
            has_visual = i in visual.get(q, {})
            if decision.get("review_mode", "all") == "disagreement" and not needs_vision(rank, row, tg):
                vg = None
                has_visual = False
            for grade in (tg, vg):
                if grade is not None and (type(grade) is not int or not 0 <= grade <= 3):
                    raise ValueError("Invalid grade")
            if decision["fusion"] == "text":
                vg = None
                has_visual = False
            elif decision["fusion"] == "visual":
                tg = None
            # An available visual observation overrides description claims.
            # A contradictory weak visual observation can instead abstain in
            # the explicitly calibrated consensus variant.
            # An attempted visual abstention preserves the base decision. It
            # must not be confused with a deliberately unrequested visual vote
            # and silently converted into a new text-only positive.
            grade = vg if has_visual else tg
            source = "visual" if has_visual else "text"
            if decision["fusion"] == "consensus" and vg is not None and tg is not None and abs(vg-tg) >= 2:
                grade = None
            keep = row["selected"]
            if grade is not None:
                if grade <= decision["drop_grade"] and score < snapshot["threshold"] + decision["protect_margin"]:
                    keep = False
                elif grade >= decision["add_grade"] and score >= snapshot["threshold"] - decision["add_margin"]:
                    keep = True
            boost = decision["visual_boost"] if source == "visual" else decision["text_boost"]
            fused = score + (boost * (grade-1.5) if grade is not None else 0)
            if keep:
                selected.append((fused, score, i))
        predictions[q] = dict(items=[i for _, _, i in sorted(selected, key=lambda r: (-r[0], -r[1], r[2]))])
    return predictions


def needs_vision(rank, row, text_grade):
    # Always inspect the first page for ranking. Otherwise spend vision on
    # disagreement/uncertainty, not easy consensus negatives or positives.
    return rank < 12 or text_grade is None or (row["selected"] != (text_grade >= 2)) or text_grade == 2


def review_schedule(snapshot, text, decision):
    # Preserve original query grouping/payloads. A group with no required pair
    # can be skipped in its entirety; retained requests stay byte-equivalent
    # to the calibration observations used for masked replay.
    return schedule(snapshot, top_k=32, margin=48, cap=192)


def review_requirements(snapshot, text, decision):
    base = review_schedule(snapshot, text, decision)
    if decision["fusion"] == "text":
        return {q: [] for q in base}
    if decision.get("review_mode", "all") == "all":
        return base
    result = {}
    for q, rows in snapshot["rows"].items():
        allowed = set(base[q])
        result[q] = [r["image"] for rank, r in enumerate(rows)
                     if r["image"] in allowed and needs_vision(rank, r, text.get(q, {}).get(r["image"]))]
    return result


def planned_request_count(snapshot, text, decision):
    base = review_schedule(snapshot, text, decision)
    required = {q: set(v) for q, v in review_requirements(snapshot, text, decision).items()}
    return sum(any(i in required[q] for q in qs) for i, qs in image_groups(base))


def verify_votes(snapshot_file, path):
    if path is None:
        return {}, None
    review = sealed(path)
    if review["snapshot"] != sha(snapshot_file):
        raise ValueError("Votes/snapshot mismatch")
    return review["votes"], sha(path)


def summary(refs, predictions):
    from ranking_metrics import evaluate
    m = evaluate(dict(references=refs, systems=dict(candidate=dict(predictions=predictions))))["candidate"]
    return dict(ndcg_at_10=m["macro"]["ndcg_at_10_high"]["value"],
                precision_micro=m["micro"]["precision"], recall_micro=m["micro"]["recall"],
                f1_micro=m["micro"]["f1"], tp=m["micro"]["tp"], fp=m["micro"]["fp"], fn=m["micro"]["fn"])


def calibrate(snapshot, text, visual, refs, allowed):
    results = []
    # Small declared grid; no query-specific overrides or validation labels.
    for fusion, drop, add, protect, margin, boost, review_mode in itertools.product(
            ("text", "visual", "override", "consensus"), (0, 1), (2, 3),
            (0, 2), (.5, 2, 1000), (0, .5, 1.5), ("all", "disagreement")):
        d = dict(fusion=fusion, drop_grade=drop, add_grade=add, protect_margin=protect,
                 add_margin=margin, text_boost=boost, visual_boost=boost, review_mode=review_mode)
        metrics = summary(refs, infer(snapshot, text, visual, d, allowed))
        results.append(dict(decision=d, metrics=metrics))
    goals = dict(ndcg_at_10=.9, precision_micro=.7, recall_micro=.7)
    # Maximize the weakest normalized target, then NDCG+F1. Capped at one
    # prevents overshooting precision from masking inadequate recall.
    def quality(row):
        m = row["metrics"]
        return (min(m[k]/v for k, v in goals.items()),
                sum(min(m[k]/v, 1) for k, v in goals.items()), m["ndcg_at_10"]+m["f1_micro"])
    chosen = max(results, key=quality)
    passing = [row for row in results if all(row["metrics"][k] >= v for k, v in goals.items())]
    if passing:
        costs = {}
        for row in passing:
            d = row["decision"]
            key = d["fusion"], d["review_mode"]
            if key not in costs:
                costs[key] = planned_request_count(snapshot, text, d)
            row["planned_visual_requests"] = costs[key]
        chosen = max(passing, key=lambda row: (-row["planned_visual_requests"],
                     row["metrics"]["ndcg_at_10"] + row["metrics"]["f1_micro"]))
    return chosen, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "apply", "plan-review"))
    for name in ("snapshot", "plans", "gallery", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("text", "visual", "references", "partition", "policy"):
        parser.add_argument("--"+name, type=Path)
    a = parser.parse_args()
    snap = sealed(a.snapshot)
    if snap["plans"] != sha(a.plans):
        raise ValueError("Query plans differ from the frozen inference snapshot")
    text, th = verify_votes(a.snapshot, a.text)
    visual, vh = verify_votes(a.snapshot, a.visual)
    docs_file = a.gallery / "weighted_docs.json"
    allowed = eligibility(snap, p.read_json(a.plans), p.read_json(docs_file))
    if a.stage == "calibrate":
        if not a.references or not a.partition:
            parser.error("Calibration requires references and an explicit train/calibration/test partition")
        partition = p.read_json(a.partition)
        qids = set(snap["queries"])
        if not qids <= set(partition["calibration"]) or qids & set(partition["test"]):
            raise ValueError("Cannot tune on validation/test queries")
        refs = p.read_json(a.references)
        if set(refs) != qids:
            raise ValueError("Calibration reference scope mismatch")
        chosen, grid = calibrate(snap, text, visual, refs, allowed)
        a.out.mkdir(parents=True, exist_ok=True)
        seal_write(a.out / "policy.json", dict(decision=chosen["decision"],
                    calibration_snapshot=sha(a.snapshot), text=th, visual=vh,
                    reference=sha(a.references), partition=sha(a.partition),
                    plans=sha(a.plans), docs=sha(docs_file),
                    ranker_model=snap["model"],
                    selection="among quality-target-passing choices minimize planned visual groups, then NDCG+F1; otherwise maximize weakest normalized target",
                    code=sha(Path(__file__))))
        p.write_json(a.out / "calibration-results.json", dict(chosen=chosen, grid=grid))
        print(json.dumps(chosen))
    else:
        if a.references or a.partition or not a.policy:
            parser.error("Inference accepts a frozen policy and no references/partition")
        policy = sealed(a.policy)
        if policy["docs"] != sha(docs_file) or policy["ranker_model"] != snap["model"]:
            raise ValueError("Policy belongs to a different gallery/ranker; calibrate a compatible version")
        if a.stage == "plan-review":
            plan = review_schedule(snap, text, policy["decision"])
            seal_write(a.out, dict(version=1, parent=sha(a.snapshot), queries=snap["queries"],
                                   schedule=plan, policy=sha(a.policy), text=th,
                                   required_pairs=review_requirements(snap, text, policy["decision"]),
                                   budget=dict(top_k=32, margin=48, cap=192)))
            return
        result = infer(snap, text, visual, policy["decision"], allowed)
        seal_write(a.out, dict(snapshot=sha(a.snapshot), text=th, visual=vh,
                              policy=sha(a.policy), predictions=result))


if __name__ == "__main__":
    main()
