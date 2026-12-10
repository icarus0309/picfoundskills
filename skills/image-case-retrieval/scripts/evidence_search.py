"""Experimental end-to-end evidence retrieval for new queries, with no answer input.

Uses the existing global retriever and frozen ranker, text/visual review, and an
optional listwise head. Writes the standard sealed search result/receipt. This
is an opt-in entry point; legacy searches and running jobs remain unchanged.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pipeline as p
import budgeted_review as b
import hybrid_review_policy as h
import lexical_search
import text_evidence_review as text_review
import visual_budget_api as visual_review
import head_listwise
from lexical_facts import family_inventory, signature
from providers import load_vision_config, request_profile
from weighted_retrieval import sha


def source_identity(row):
    return (str(row.get("original_path") or row["path"]).replace("\\", "/"),
            row.get("original_size", row["size"]))


def validate_gallery_views(gallery, view):
    for directory in {gallery, view}:
        meta = p.read_json(directory / "gallery.json")
        if (meta["inventory"] != family_inventory(p.read_json(directory / "inventory.json"))
                or meta["docs_sha256"] != sha(directory / "weighted_docs.json")):
            raise ValueError("Gallery manifest differs from its frozen files")
    sources = {r["id"]: r for r in p.read_json(gallery / "inventory.json")["images"]}
    views = {r["id"]: r for r in p.read_json(view / "inventory.json")["images"]}
    if sources.keys() != views.keys() or any(source_identity(r) != source_identity(views[i]) for i, r in sources.items()):
        raise ValueError("Retrieval and visual galleries contain different photo identities")
    if p.read_json(gallery / "weighted_docs.json") != p.read_json(view / "weighted_docs.json"):
        raise ValueError("Retrieval and visual metadata differ")
    return dict(retrieval_inventory=sha(gallery / "inventory.json"),
                visual_inventory=sha(view / "inventory.json"), images=len(sources),
                relation="same_original_photos; media_representations_may_differ")


def standard_result(gallery, snapshot, predictions, out, provenance):
    """Preserve the exact order, including any listwise head permutation."""
    inv = p.read_json(gallery / "inventory.json")
    meta = p.read_json(gallery / "gallery.json")
    if meta["inventory"] != family_inventory(inv) or meta["docs_sha256"] != sha(gallery / "weighted_docs.json"):
        raise ValueError("Serving gallery manifest changed")
    photos = {r["id"]: r for r in inv["images"]}
    proto = dict(gallery_metadata=meta, queries=list(snapshot["queries"]),
                 features=snapshot["features"], model=snapshot["model"],
                 method="budgeted-evidence", provenance=provenance)
    data = dict(queries=snapshot["queries"], ranker={}, literal={}, candidates={})
    if set(predictions) != set(snapshot["queries"]) or set(snapshot["rows"]) != set(snapshot["queries"]):
        raise ValueError("Incomplete prediction scope")
    for q, prediction in predictions.items():
        items = prediction["items"]
        candidates = [r["image"] for r in snapshot["rows"][q]]
        if len(items) != len(set(items)) or not set(items) <= set(candidates) or not set(candidates) <= photos.keys():
            raise ValueError("Duplicate or foreign returned image")
        data["ranker"][q], data["literal"][q], data["candidates"][q] = items, [], candidates
    if (out / "seal.json").exists():
        from boundary_review import read_parent
        previous, previous_protocol, _ = read_parent(out)
        if previous != data or previous_protocol != proto:
            raise ValueError("Sealed standard output changed; use a fresh directory")
        return
    out.mkdir(exist_ok=True, parents=True)
    temporary_csv = out / "matches.csv.tmp"
    with temporary_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "query", "image_id", "relative_path", "score", "evidence"])
        writer.writeheader()
        for q, prediction in predictions.items():
            items = prediction["items"]
            by_id = {r["image"]: r for r in snapshot["rows"][q]}
            for rank, image in enumerate(items, 1):
                # The ordinal score represents output order, not probability.
                # Keep the actual ranker score in evidence rather than allowing
                # downstream score-sorting to undo listwise reranking.
                writer.writerow(dict(case_id=q, query=snapshot["queries"][q], image_id=image,
                    relative_path=photos[image]["path"], score=len(items)-rank+1,
                    evidence=json.dumps(dict(rank=rank, score_kind="ordinal_output_order",
                                             original_relative_score=by_id[image]["score"]))))
    temporary_csv.replace(out / "matches.csv")
    p.write_json(out / "predictions.json", data)
    p.write_json(out / "prediction_protocol.json", proto)
    p.write_json(out / "seal.json", dict(predictions=sha(out / "predictions.json"),
                 matches=sha(out / "matches.csv"), protocol=signature(proto)))


def run(a):
    policy, recipe = b.sealed(a.policy), b.sealed(a.recipe)
    folder = Path(__file__).parent
    if any(sha(folder/name) != value for name, value in recipe["components_sha256"].items()):
        raise ValueError("Pipeline component changed; freeze a new recipe before inference")
    if recipe["positive_policy_sha256"] != sha(a.policy) or policy["ranker_model"] != sha(a.model / "model.json"):
        raise ValueError("Frozen policy, recipe and ranker do not match")
    docs_hash = sha(a.gallery / "weighted_docs.json")
    if docs_hash != policy["docs"] and not a.allow_gallery_update:
        raise ValueError("Gallery differs from calibrated corpus; explicit shadow validation required")
    view = a.vision_gallery or a.gallery
    views = validate_gallery_views(a.gallery, view)
    text_conf, _ = load_vision_config(a.text_config)
    vision_conf, _ = load_vision_config(a.vision_config)
    import search_relevance
    rubric_profile = vision_conf.get("rubric", "compact")
    if rubric_profile not in ("compact", search_relevance.PROFILE):
        raise ValueError("Unknown visual rubric")
    if recipe["vision"].get("rubric_profile", "compact") != rubric_profile:
        raise ValueError("Visual rubric changed; freeze and validate a new recipe")
    if recipe["vision"]["group_size"] != (1 if rubric_profile == search_relevance.PROFILE else 8):
        raise ValueError("Visual group size differs from configured rubric")
    for actual, expected in ((text_conf, recipe["text"]), (vision_conf, recipe["vision"])):
        if actual["model"] != expected["model"] or b.digest(actual["base_url"].rstrip("/")) != expected["endpoint"]:
            raise ValueError("Model/endpoint changed; freeze and validate a new recipe")
        default = 'deepseek' if actual is text_conf else 'qwen'
        profile = request_profile(actual, default) if 'provider' in actual or 'request_options' in actual else None
        if profile != expected.get('request_profile'):
            raise ValueError('Provider request options changed; use a new recipe and output directory')
    a.out.mkdir(exist_ok=True, parents=True)
    b.seal_write(a.out / "evidence_request.json", dict(recipe=sha(a.recipe), policy=sha(a.policy),
                queries=sha(a.queries), model=sha(a.model / "model.json"), gallery_docs=docs_hash,
                gallery_changed=docs_hash != policy["docs"], views=views,
                code=sha(Path(__file__))))
    base = a.out / "retrieval"
    planner_key = None
    if text_conf.get('key_file'):
        planner_key = Path(text_conf['key_file'])
        if not planner_key.is_absolute():
            planner_key = a.text_config.resolve().parent / planner_key
    legacy = SimpleNamespace(gallery=a.gallery, queries=a.queries, out=base, model=a.model,
                plans=a.plans, contrast=a.contrast, key_file=a.key_file or planner_key, workers=1,
                text_model=a.text_model, clip_model=a.clip_model, text_index=a.text_index,
                clip_index=a.clip_index, feedback_bank=None, projection=None, review_config=None,
                photo_root=None, three_labels_config=None, require_venue_evidence=False, llm_config=a.text_config)
    lexical_search.search(legacy)
    plans = a.plans or base / "plans.json"
    features = base / ("pixel-features" if a.clip_model else "text-features" if a.text_model else "album")
    if not features.exists():
        features = base / "features"
    scope = a.out / "scope.json"
    b.seal_write(scope, sorted(p.read_json(a.queries)))
    snapshot_file = a.out / "snapshot.json"
    if not snapshot_file.exists():
        b.capture(features, a.model, plans, scope, snapshot_file)
    snapshot = b.sealed(snapshot_file)
    if snapshot["model"] != sha(a.model / "model.json") or snapshot["plans"] != sha(plans):
        raise ValueError("Resume snapshot differs from current inputs")
    text_run = a.out / "text"
    text_review.run(snapshot_file, a.gallery, a.text_config, text_run,
                    depth=recipe["text"]["depth"], batch_size=recipe["text"]["batch_size"])
    text = b.sealed(text_run / "votes.json")["votes"]
    schedule_file = a.out / "visual-schedule.json"
    b.seal_write(schedule_file, dict(parent=sha(snapshot_file), queries=snapshot["queries"],
                  schedule=h.review_schedule(snapshot, text, policy["decision"]),
                  required_pairs=h.review_requirements(snapshot, text, policy["decision"]), policy=sha(a.policy)))
    visual_run = a.out / "visual"
    visual_review.run(a.photo_root, view, snapshot_file, schedule_file, a.vision_config, visual_run,
                      workers=a.vlm_workers, edge=recipe["vision"]["edge"], media_receipt=a.media_receipt)
    visual = b.sealed(visual_run / "votes.json")["votes"]
    allowed = h.eligibility(snapshot, p.read_json(plans), p.read_json(a.gallery / "weighted_docs.json"))
    predictions = h.infer(snapshot, text, visual, policy["decision"], allowed)
    fused = a.out / "fused.json"
    b.seal_write(fused, dict(snapshot=sha(snapshot_file), policy=sha(a.policy), predictions=predictions))
    if recipe["head"]["enabled"]:
        head = a.out / "head"
        head_listwise.run(fused, snapshot_file, a.gallery, a.text_config, head,
                          visual_run / "votes.json", depth=recipe["head"]["depth"])
        predictions = b.sealed(head / "predictions.json")["predictions"]
    result = a.out / "result"
    standard_result(view, snapshot, predictions, result, dict(recipe=sha(a.recipe),
        request=sha(a.out / "evidence_request.json"), snapshot=sha(snapshot_file),
        text=sha(text_run / "votes.json"), visual=sha(visual_run / "votes.json")))
    p.write_json(a.out / "search_receipt.json", dict(result_directory="result",
                prediction_sha256=sha(result / "predictions.json"), method="budgeted-evidence",
                recipe_sha256=sha(a.recipe), gallery_views=views))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gallery", "queries", "out", "model", "policy", "recipe", "text-config", "vision-config", "photo-root"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("plans", "contrast", "key-file", "text-model", "text-index", "clip-model", "clip-index", "vision-gallery", "media-receipt"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--vlm-workers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--allow-gallery-update", action="store_true", help="Explicit shadow inference on a changed gallery; previous metrics do not certify it")
    print(run(parser.parse_args()))


if __name__ == "__main__":
    main()
