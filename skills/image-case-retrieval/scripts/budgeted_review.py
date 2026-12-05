"""Answer-blind, budgeted visual reranking. Experimental; never changes live defaults.

Capture full ranker scores, plan a deterministic review pool, then apply frozen
visual grades. References are deliberately not accepted by this executable.
"""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import pipeline as p
from weighted_retrieval import sha

VERSION = "budgeted-review-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def seal_write(path, value):
    """Immutable output: resuming must never overwrite different predictions."""
    path = Path(path)
    value = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    if path.exists() and p.read_json(path) != value:
        raise ValueError("Output differs; use a new artifact path")
    p.write_json(path, value)
    p.write_json(path.with_suffix(path.suffix + ".seal"), {"sha256": sha(path)})


def sealed(path):
    path = Path(path)
    if p.read_json(path.with_suffix(path.suffix + ".seal")) != {"sha256": sha(path)}:
        raise ValueError("Artifact seal mismatch")
    return p.read_json(path)


def capture(features, model, plans, scope, out):
    import numpy as np
    import lexical_ranker as lr
    manifest, ids = lr.read_features(features)
    spec = p.read_json(model / "model.json")
    cfg = spec["decision"]
    models = []
    for name in (*lr.KINDS, "count"):
        file = model / (name + ".txt")
        if sha(file) != spec["weights"][name]:
            raise ValueError("Ranker weights changed")
        models.append(lr.lgb.Booster(model_str=file.read_text(encoding="utf8")))
    queries = p.read_json(plans)
    qids = p.read_json(scope)
    if not isinstance(qids, list) or len(qids) != len(set(qids)):
        raise ValueError("Scope must be a unique query ID list")
    rows = {}
    for q in qids:
        doc, x = lr.load_block(features, manifest, q)
        raw = lr.probabilities(models, x, cfg["iterations"])
        count = models[-1].predict([lr.count_features(x)], num_threads=1)[0]
        score = lr.relative_score(raw, cfg["pairwise_weight"], count,
                                  cfg["count_adjustment"])
        order = np.argsort(-score, kind="stable")
        rows[q] = [{"image": ids[int(doc[j])], "score": float(score[j]),
                    "selected": bool(score[j] >= cfg["threshold"])} for j in order]
    seal_write(out, dict(version=VERSION, model=sha(model / "model.json"),
                         features=sha(features / "manifest.json"), plans=sha(plans),
                         threshold=cfg["threshold"], queries={q: queries[q]["query"] for q in qids},
                         rows=rows))


def schedule(snapshot, top_k=32, margin=48, cap=192):
    if min(top_k, cap) < 1 or margin < 0 or top_k > cap:
        raise ValueError("Invalid review budget")
    result = {}
    for q, rows in snapshot["rows"].items():
        if len({r["image"] for r in rows}) != len(rows):
            raise ValueError("Duplicate image in ranker output")
        k = sum(r["selected"] for r in rows)
        limit = max(top_k, min(k + margin, cap))
        # Beyond-budget positives retain the ranker decision, with no invented
        # visual evidence. Their counts stay visible in the plan and report.
        result[q] = [r["image"] for r in rows[:limit]]
    return result


def image_groups(schedule, group_size=8):
    if group_size < 1:
        raise ValueError("Positive group size required")
    by_image = defaultdict(list)
    for q in sorted(schedule):
        for i in schedule[q]:
            by_image[i].append(q)
    return [(i, qs[n:n+group_size]) for i, qs in sorted(by_image.items())
            for n in range(0, len(qs), group_size)]


def apply(snapshot, votes, policy):
    """Fuse grades (0..3) and ranker scores; missing reviews retain base decisions.

    Drop/add margins are in the original ranker's relative score units. A grade
    never supplies a missing photograph or metadata. None is an abstention.
    """
    threshold = snapshot["threshold"]
    predictions = {}
    for q, rows in snapshot["rows"].items():
        chosen = []
        for row in rows:
            grade = votes.get(q, {}).get(row["image"])
            if grade is not None and (type(grade) is not int or not 0 <= grade <= 3):
                raise ValueError("Grades must be integers 0..3 or None")
            score = row["score"]
            keep = row["selected"]
            if grade is not None:
                if grade <= policy["drop_grade"] and score < threshold + policy["protect_margin"]:
                    keep = False
                elif grade >= policy["add_grade"] and score >= threshold - policy["add_margin"]:
                    keep = True
            fused = score + (policy["boost"] * (grade - 1.5) if grade is not None else 0)
            if not math.isfinite(fused):
                raise ValueError("Non-finite score")
            if keep:
                chosen.append((fused, score, row["image"]))
        predictions[q] = {"items": [i for _, _, i in sorted(chosen, key=lambda r: (-r[0], -r[1], r[2]))]}
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("capture")
    for name in ("features", "model", "plans", "scope", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    c = sub.add_parser("schedule")
    for name in ("snapshot", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    c.add_argument("--top-k", type=int, default=32)
    c.add_argument("--margin", type=int, default=48)
    c.add_argument("--cap", type=int, default=192)
    c = sub.add_parser("apply")
    for name in ("snapshot", "votes", "policy", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    if a.stage == "capture":
        capture(a.features, a.model, a.plans, a.scope, a.out)
    elif a.stage == "schedule":
        source = sealed(a.snapshot)
        seal_write(a.out, dict(version=VERSION, parent=sha(a.snapshot),
                              budget=dict(top_k=a.top_k, margin=a.margin, cap=a.cap),
                              queries=source["queries"],
                              schedule=schedule(source, a.top_k, a.margin, a.cap)))
    else:
        source, review = sealed(a.snapshot), sealed(a.votes)
        policy = sealed(a.policy)
        if review["snapshot"] != sha(a.snapshot):
            raise ValueError("Review belongs to another ranker snapshot")
        seal_write(a.out, dict(version=VERSION, snapshot=sha(a.snapshot),
                              review=sha(a.votes), policy=sha(a.policy),
                              predictions=apply(source, review["votes"], policy["decision"])))


if __name__ == "__main__":
    main()
