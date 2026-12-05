"""Experimental visual gate covering all proposed positives; no live defaults.

Calibration references are accepted only for the explicitly isolated calibration
partition. Application consumes a frozen policy and observation files, not gold.
"""
import argparse
import itertools
from pathlib import Path

import pipeline as p
from budgeted_review import sealed, seal_write, sha
from extend_visual_coverage import positive_pool, verify
from hybrid_review_policy import eligibility, summary


def infer(snapshot, text, visual, decision, allowed=None):
    pool = positive_pool(snapshot, text)
    predictions = {}
    for q, rows in snapshot["rows"].items():
        required = set(pool[q])
        if not required <= set(visual.get(q, {})):
            raise ValueError("Visual coverage incomplete; cannot silently inherit unreviewed positives")
        chosen = []
        for row in rows:
            i, score = row["image"], row["score"]
            if allowed is not None and i not in allowed[q]:
                continue
            if i not in required:
                continue
            grade = visual[q][i]
            if grade is not None and (type(grade) is not int or not 0 <= grade <= 3):
                raise ValueError("Invalid visual grade")
            tg = text.get(q, {}).get(i)
            if grade is None:
                # Preserve the frozen ranker decision under genuine uncertainty,
                # never upgrade on text claims after a failed visual assessment.
                keep = row["selected"]
            elif grade >= decision["accept_grade"]:
                keep = score >= snapshot["threshold"] - decision["add_margin"] or row["selected"]
                if grade == 2 and decision["grade2_text_guard"]:
                    keep = keep and (row["selected"] or tg == 3)
            elif grade == 1 and decision["keep_borderline_base"]:
                keep = row["selected"]
            else:
                keep = False
            if keep:
                fused = score + decision["boost"] * ((grade - 1.5) if grade is not None else 0)
                chosen.append((fused, score, i))
        predictions[q] = dict(items=[i for _, _, i in sorted(chosen, key=lambda v: (-v[0], -v[1], v[2]))])
    return predictions


def calibrate(snapshot, text, visual, refs, allowed):
    results = []
    for accept, guard, borderline, margin, boost in itertools.product(
            (2, 3), (False, True), (False, True), (2, 1000), (0, .5, 1.5, 4, 16)):
        d = dict(accept_grade=accept, grade2_text_guard=guard,
                 keep_borderline_base=borderline, add_margin=margin, boost=boost)
        m = summary(refs, infer(snapshot, text, visual, d, allowed))
        results.append(dict(decision=d, metrics=m))
    goals = dict(ndcg_at_10=.9, precision_micro=.7, recall_micro=.7)
    def key(row):
        m = row["metrics"]
        return (min(m[k]/v for k, v in goals.items()),
                sum(min(m[k]/v, 1) for k, v in goals.items()), m["ndcg_at_10"]+m["f1_micro"])
    passing = [r for r in results if all(r["metrics"][k] >= v for k, v in goals.items())]
    return max(passing, key=lambda r: r["metrics"]["ndcg_at_10"]+r["metrics"]["f1_micro"]) if passing else max(results, key=key), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "apply"))
    for name in ("snapshot", "text", "visual", "gallery", "plans", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("references", "partition", "policy"):
        parser.add_argument("--"+name, type=Path)
    a = parser.parse_args()
    snap = sealed(a.snapshot)
    if snap["plans"] != sha(a.plans):
        raise ValueError("Plans differ from inference snapshot")
    text, visual = verify(a.snapshot, a.text)["votes"], verify(a.snapshot, a.visual)["votes"]
    docs_file = a.gallery / "weighted_docs.json"
    allowed = eligibility(snap, p.read_json(a.plans), p.read_json(docs_file))
    if a.stage == "calibrate":
        if not a.references or not a.partition or a.policy:
            parser.error("Calibration requires references/partition, not a policy")
        partition = p.read_json(a.partition)
        qids = set(snap["queries"])
        if not qids <= set(partition["calibration"]) or qids & set(partition["test"]):
            raise ValueError("Calibration may not use validation/test labels")
        refs = p.read_json(a.references)
        if set(refs) != qids:
            raise ValueError("Reference scope mismatch")
        chosen, grid = calibrate(snap, text, visual, refs, allowed)
        a.out.mkdir(parents=True, exist_ok=True)
        seal_write(a.out / "policy.json", dict(version="visual-acceptance-v1", decision=chosen["decision"],
                  snapshot=sha(a.snapshot), text=sha(a.text), visual=sha(a.visual),
                  reference=sha(a.references), partition=sha(a.partition), docs=sha(docs_file),
                  ranker_model=snap["model"], code=sha(Path(__file__))))
        p.write_json(a.out / "calibration-results.json", dict(chosen=chosen, grid=grid))
        print(chosen)
    else:
        if a.references or a.partition or not a.policy:
            parser.error("Inference requires a frozen policy and no references")
        policy = sealed(a.policy)
        if policy["docs"] != sha(docs_file) or policy["ranker_model"] != snap["model"]:
            raise ValueError("Gallery/ranker mismatch")
        seal_write(a.out, dict(snapshot=sha(a.snapshot), policy=sha(a.policy), text=sha(a.text),
                   visual=sha(a.visual), predictions=infer(snap, text, visual, policy["decision"], allowed)))


if __name__ == "__main__":
    main()
