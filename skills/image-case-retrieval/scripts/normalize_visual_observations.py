"""Reparse sealed raw observations with deterministic schema normalization.

No references, provider calls, or best-of-response selection. Prefer the first
schema-valid logical response; consult its bounded repair only if necessary.
Keep source hashes and the exact original request IDs for cost accounting.
"""
import argparse
from pathlib import Path

import pipeline as p
from budgeted_review import digest, sealed, seal_write
from visual_budget_api import compact_prompt, parse, request_identity
from weighted_retrieval import sha


def run(snapshot_file, source, gallery, out, media_caches=()):
    snapshot, previous = sealed(snapshot_file), sealed(source / "protocol.json")
    old_votes = sealed(source / "votes.json")
    if previous["snapshot"] != sha(snapshot_file) or old_votes["snapshot"] != sha(snapshot_file):
        raise ValueError("Source observation scope differs from snapshot")
    if previous["docs"] != sha(gallery / "weighted_docs.json"):
        raise ValueError("Source metadata changed")
    docs = p.read_json(gallery / "weighted_docs.json")
    caches = [source / "thumbs", *media_caches]
    votes = {q: {} for q in snapshot["queries"]}
    calls = []
    counts = dict(groups=0, changed_pairs=0, recovered_pairs=0, newly_abstained_pairs=0,
                  used_base=0, used_repair=0, abstained=0)
    for image, qs in previous["jobs"]:
        old_file = source / "decisions" / (digest([image, qs]) + ".json")
        old = sealed(old_file)
        if old["image"] != image or old["queries"] != qs or old["protocol"] != sha(source / "protocol.json"):
            raise ValueError("Source decision identity changed")
        thumb = next((directory / f"{image}-{previous['edge']}.jpg" for directory in caches
                      if (directory / f"{image}-{previous['edge']}.jpg").is_file()), None)
        result, used = None, []
        accepted = None
        if thumb:
            prompt = compact_prompt([snapshot["queries"][q] for q in qs], docs.get(image, {}))
            repair = prompt + "\n格式校正：a必须恰有" + str(len(qs)) + "项，顺序一致，每项4字段。无法判断用[null,\"?\",\"待核实\",\"\"]。"
            for stage, text in (("compact", prompt), ("compact-repair", repair)):
                identity = request_identity(previous["model"], previous["endpoint"], text, sha(thumb), stage)
                call_id = digest(identity); used.append(call_id)
                file = source / "rpc/cache" / (call_id + ".json")
                if file.exists():
                    record = p.read_json(file)
                    if record["identity"] != identity:
                        raise ValueError("Original request cache identity changed")
                    result = parse(record["result"], len(qs))
                    if result is not None:
                        accepted = stage
                        break
        if result is None:
            result = [[None, "?", "no schema-valid observation", ""] for _ in qs]
        counts["used_base" if accepted == "compact" else "used_repair" if accepted else "abstained"] += 1
        for q, row, old_row in zip(qs, result, old["judgments"]):
            votes[q][image] = row[0]
            counts["changed_pairs"] += row[0] != old_row[0]
            counts["recovered_pairs"] += row[0] is not None and old_row[0] is None
            counts["newly_abstained_pairs"] += row[0] is None and old_row[0] is not None
        calls.append(dict(image=image, queries=qs, used_calls=used, accepted=accepted))
        counts["groups"] += 1
    protocol = dict(previous, code=sha(Path(__file__)),
                    raw_source_protocol_sha256=sha(source / "protocol.json"),
                    raw_source_votes_sha256=sha(source / "votes.json"),
                    observation_kind="deterministic_sealed_response_replay; no_new_provider_inference",
                    parser_code_sha256=sha(Path(__file__).with_name("visual_budget_api.py")))
    out.mkdir(exist_ok=True, parents=True)
    seal_write(out / "protocol.json", protocol)
    seal_write(out / "votes.json", dict(snapshot=sha(snapshot_file), protocol=sha(out / "protocol.json"), votes=votes))
    seal_write(out / "used_calls.json", calls)
    p.write_json(out / "normalization_report.json", counts)
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "source", "gallery", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--media-cache", nargs="*", type=Path, default=[])
    a = parser.parse_args()
    run(a.snapshot, a.source, a.gallery, a.out, a.media_cache)
