"""Extend visual observations to every proposed positive, without label inputs.

Observations from previous request groups are reused with explicit provenance;
they are not represented as responses to a newly grouped request. Only absent
pairs enter the delta schedule. Unknown observations are retained as unknown.
"""
import argparse
from pathlib import Path

import pipeline as p
from budgeted_review import sealed, seal_write, schedule, sha


def positive_pool(snapshot, text):
    baseline = schedule(snapshot)
    result = {}
    for q, rows in snapshot["rows"].items():
        ids = set(baseline[q])
        ids.update(r["image"] for r in rows if r["selected"])
        ids.update(r["image"] for r in rows if (text.get(q, {}).get(r["image"]) or 0) >= 2)
        if sum(r["selected"] for r in rows) < 3:
            ids.update(r["image"] for r in rows[:256])
        result[q] = [r["image"] for r in rows if r["image"] in ids]
    return result


def verify(snapshot_file, vote_file):
    value = sealed(vote_file)
    if value["snapshot"] != sha(snapshot_file):
        raise ValueError("Observation snapshot mismatch")
    return value


def make_plan(snapshot_file, text_file, source_file, out):
    snapshot = sealed(snapshot_file)
    text, source = verify(snapshot_file, text_file), verify(snapshot_file, source_file)
    wanted = positive_pool(snapshot, text["votes"])
    delta = {q: [i for i in ids if i not in source["votes"].get(q, {})] for q, ids in wanted.items()}
    seal_write(out, dict(version="positive-coverage-v1", parent=sha(snapshot_file),
                        queries=snapshot["queries"], schedule=delta, desired_schedule=wanted,
                        source_votes=sha(source_file), text_votes=sha(text_file),
                        budget=dict(all_base_positives=True, all_text_positives=True,
                                    fallback_top_k=256, original_boundary=True)))
    return dict(desired_pairs=sum(map(len, wanted.values())), new_pairs=sum(map(len, delta.values())))


def merge(snapshot_file, plan_file, source_file, delta_file, out):
    plan = sealed(plan_file)
    source, delta = verify(snapshot_file, source_file), verify(snapshot_file, delta_file)
    if plan["parent"] != sha(snapshot_file) or plan["source_votes"] != sha(source_file):
        raise ValueError("Delta lineage mismatch")
    delta_protocol_file = delta_file.with_name("protocol.json")
    dp = sealed(delta_protocol_file)
    if delta["protocol"] != sha(delta_protocol_file) or dp["schedule"] != sha(plan_file):
        raise ValueError("Delta protocol mismatch")
    sp_file = source_file.with_name("protocol.json")
    sp = sealed(sp_file)
    if source["protocol"] != sha(sp_file):
        raise ValueError("Source protocol mismatch")
    for key in ("model", "endpoint", "inventory", "docs", "rubric", "edge"):
        if sp[key] != dp[key]:
            raise ValueError("Visual observation contract changed: " + key)
    votes = {q: dict(values) for q, values in source["votes"].items()}
    for q, ids in plan["schedule"].items():
        if set(delta["votes"][q]) != set(ids):
            raise ValueError("Incomplete delta observations")
        for i in ids:
            if i in votes[q]:
                raise ValueError("Overlapping observations cannot replace frozen judgments")
            votes[q][i] = delta["votes"][q][i]
    for q, ids in plan["desired_schedule"].items():
        if not set(ids) <= set(votes[q]):
            raise ValueError("Proposed positive was never reviewed")
    seal_write(out, dict(snapshot=sha(snapshot_file), source_votes=sha(source_file),
                        delta_votes=sha(delta_file), plan=sha(plan_file), votes=votes,
                        provenance="Per-pair observation reuse; original query-group contexts retained in source protocols."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "merge"))
    for name in ("snapshot", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("text", "plan", "delta"):
        parser.add_argument("--" + name, type=Path)
    a = parser.parse_args()
    if a.stage == "plan":
        if not a.text:
            parser.error("plan requires --text")
        print(make_plan(a.snapshot, a.text, a.source, a.out))
    else:
        if not a.plan or not a.delta:
            parser.error("merge requires --plan and --delta")
        merge(a.snapshot, a.plan, a.source, a.delta, a.out)


if __name__ == "__main__":
    main()
