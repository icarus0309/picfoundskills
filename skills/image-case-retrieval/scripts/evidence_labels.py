"""Split the frozen evidence retrieval's negatives without changing positives.

Reuse the actual compact image judgments when available. Review remaining
negative candidates with the same VLM contract. No reference labels are inputs.
"""
import argparse
import csv
from pathlib import Path

import pipeline as p
import budgeted_review as b
import visual_budget_api as v
from lexical_facts import signature


LABELS = {"positive": "1", "negative": "0", "hard_negative": "H", "uncertain": "?"}


def convert(positive, judgment):
    if positive:
        return dict(state="1", label="positive", reason="frozen_evidence_positive", similarity="", exclusion="")
    grade, label, evidence, exclusion = judgment
    if grade is None or label in ("?", "P"):
        return dict(state="?", label="uncertain", reason=evidence if label == "?" else "视觉相关与冻结精排选择冲突，待核实",
                    similarity="", exclusion="")
    if label == "H" and evidence.strip() and exclusion.strip():
        return dict(state="H", label="hard_negative", reason=evidence + "；" + exclusion,
                    similarity=evidence, exclusion=exclusion)
    if label == "N":
        return dict(state="0", label="negative", reason=evidence, similarity="", exclusion="")
    raise ValueError("Invalid compact classification evidence")


def judgments(run, root, gallery):
    protocol = b.sealed(run / "protocol.json")
    expected = b.sha(run / "protocol.json")
    result = {}
    photos = {r["id"]: r for r in p.read_json(gallery / "inventory.json")["images"]}
    base = (root / "图片").resolve(strict=True)
    for pair in protocol["jobs"]:
        row = b.sealed(run / "decisions" / (b.digest(pair) + ".json"))
        if row["protocol"] != expected or [row["image"], row["queries"]] != pair:
            raise ValueError("Classification observation provenance mismatch")
        photo = (base / photos[row["image"]]["path"]).resolve(strict=True)
        if not photo.is_relative_to(base) or row.get("photo_sha256") != b.sha(photo):
            raise ValueError("Classification source media changed")
        for q, judgment in zip(row["queries"], row["judgments"]):
            result[q, row["image"]] = judgment
    return result


def run(search, root, gallery, config, out, workers=2, media_receipt=None):
    snapshot_file = search / "snapshot.json"
    snapshot = b.sealed(snapshot_file)
    from boundary_review import read_parent
    source, _, _ = read_parent(search / "result")
    if source["queries"] != snapshot["queries"]:
        raise ValueError("Frozen positive result changed")
    for q in snapshot["queries"]:
        if (source["candidates"][q] != [r["image"] for r in snapshot["rows"][q]]
                or len(source["ranker"][q]) != len(set(source["ranker"][q]))
                or not set(source["ranker"][q]) <= set(source["candidates"][q])):
            raise ValueError("Classification scope differs from the frozen ranker output")
    visual_protocol = b.sealed(search / "visual/protocol.json")
    if visual_protocol["snapshot"] != b.sha(snapshot_file) or visual_protocol["docs"] != b.sha(gallery / "weighted_docs.json"):
        raise ValueError("Visual observations belong to a different query or metadata snapshot")
    positive = {q: set(ids) for q, ids in source["ranker"].items()}
    observed = judgments(search / "visual", root, gallery)
    delta = {q: [i for i in source["candidates"][q] if i not in positive[q] and (q, i) not in observed]
             for q in snapshot["queries"]}
    out.mkdir(parents=True, exist_ok=True)
    plan = out / "negative-schedule.json"
    b.seal_write(plan, dict(parent=b.sha(snapshot_file), queries=snapshot["queries"], schedule=delta,
                           source=b.sha(search / "result/predictions.json")))
    v.run(root, gallery, snapshot_file, plan, config, out / "negative-review", workers=workers, edge=768,
          media_receipt=media_receipt)
    observed.update(judgments(out / "negative-review", root, gallery))
    inventory = p.read_json(gallery / "inventory.json")
    photos = {r["id"]: r for r in inventory["images"]}
    protocol = dict(method="evidence-three-labels-v1", source=b.sha(search / "result/predictions.json"),
                    snapshot=b.sha(snapshot_file), positive_visual=b.sha(search / "visual/protocol.json"),
                    negative_visual=b.sha(out / "negative-review/protocol.json"),
                    code=b.sha(Path(__file__)), positive_order=source["ranker"])
    b.seal_write(out / "three_labels_protocol.json", protocol)
    rows, states = [], {q: {} for q in snapshot["queries"]}
    for q, query in snapshot["queries"].items():
        for i in source["candidates"][q]:
            result = convert(i in positive[q], observed.get((q, i), [None, "?", "not_reviewed", ""]))
            row = dict(case_id=q, image_id=i, query=query, path=photos[i]["path"],
                       original_state="1" if i in positive[q] else "0", **result)
            rows.append(row)
            states[q][i] = result["state"]
            b.seal_write(out / "decisions" / (signature([q, i]) + ".json"), dict(decision=result,
                         protocol=b.sha(out / "three_labels_protocol.json")))
    # This adapter must preserve the positive set and ordered retrieval artifact.
    if any({i for i, state in states[q].items() if state == "1"} != positive[q] for q in states):
        raise ValueError("Hard-negative classification changed the frozen positive set")
    b.seal_write(out / "predictions.json", dict(states=states, evidence=rows, labels=LABELS,
                 method="evidence-three-labels-v1", positive_order=source["ranker"]))
    p.write_json(out / "inventory.json", dict(inventory, cases=[dict(id=q, query=t) for q, t in snapshot["queries"].items()]))
    columns = ["case_id", "query", "image_id", "path", "original_state", "state", "label", "reason", "similarity", "exclusion"]
    for name, selected in (("labels.csv", rows), ("hard_negatives.csv", [r for r in rows if r["state"] == "H"])):
        with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(selected)
    with (out / "matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "query", *photos])
        for q, query in snapshot["queries"].items():
            writer.writerow([q, query, *[states[q].get(i, "S") for i in photos]])
    b.seal_write(out / "predictions_seal.json", dict(sha256=b.sha(out / "predictions.json"), labels_used_in_inference=False))
    files = ["predictions.json", "predictions_seal.json", "inventory.json", "labels.csv", "hard_negatives.csv", "matrix.csv", "three_labels_protocol.json"]
    b.seal_write(out / "three_labels_seal.json", {name: b.sha(out / name) for name in files})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("search", "root", "gallery", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--media-receipt", type=Path)
    args = parser.parse_args()
    print(run(args.search, args.root, args.gallery, args.config, args.out, args.workers, args.media_receipt))
