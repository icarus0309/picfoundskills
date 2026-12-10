"""Freeze a deployable recipe from sealed calibration observations, without keys."""
import argparse
from pathlib import Path

from budgeted_review import digest, sealed, seal_write
from providers import load_vision_config, request_profile
from weighted_retrieval import sha
import text_evidence_review as text
import visual_budget_api as visual
import head_listwise as head
import search_relevance

MODULES = ("evidence_search.py", "budgeted_review.py", "hybrid_review_policy.py",
           "text_evidence_review.py", "visual_budget_api.py", "head_listwise.py", "media_identity.py",
           "pipeline.py", "providers.py", "lexical_search.py", "lexical_ranker.py", "lexical_features.py",
           "lexical_venue.py", "lexical_plans.py", "lexical_contrast.py", "lexical_album.py",
           "lexical_index.py", "lexical_facts.py", "semantic_features.py", "semantic_index.py",
           "clip_index.py", "weighted_retrieval.py", "score_weighted.py", "search_receipt.py", "cached_usage.py")


def freeze(policy_file, text_votes, vision_votes, text_proof, vision_proof,
           text_config, vision_config, out, head_proof=None, head_source=None):
    policy = sealed(policy_file)
    tv, vv = sealed(text_votes), sealed(vision_votes)
    tp, vp = sealed(text_proof), sealed(vision_proof)
    vision_conf, _ = load_vision_config(vision_config)
    rubric_profile = vision_conf.get("rubric", "compact")
    if rubric_profile not in ("compact", search_relevance.PROFILE):
        raise ValueError("Unknown visual rubric")
    relevance = rubric_profile == search_relevance.PROFILE
    expected_rubric = search_relevance.rubric() if relevance else visual.RUBRIC
    if vp["group_size"] != (1 if relevance else 8):
        raise ValueError("Visual group size differs from configured rubric")
    if relevance and (vp.get("relevance_adapter") != sha(Path(search_relevance.__file__))
                      or vp.get("rubric_profile") != rubric_profile):
        raise ValueError("Relevance adapter differs from calibration")
    if policy["text"] != sha(text_votes) or policy["visual"] != sha(vision_votes):
        raise ValueError("Calibration observations differ from selected policy")
    for votes, proof_file in ((tv, text_proof), (vv, vision_proof)):
        if votes["snapshot"] != policy["calibration_snapshot"] or votes["protocol"] != sha(proof_file):
            raise ValueError("Calibration observation lineage mismatch")
    if tp["rubric"] != text.RUBRIC or vp["rubric"] != expected_rubric:
        raise ValueError("Grading rubric changed; recalibrate before freezing")
    for config, proof in ((text_config, tp), (vision_config, vp)):
        profile, _ = load_vision_config(config)
        if profile["model"] != proof["model"] or digest(profile["base_url"].rstrip("/")) != proof["endpoint"]:
            raise ValueError("Connection differs from calibrated model/endpoint")
        default = 'deepseek' if config == text_config else 'qwen'
        options = request_profile(profile, default) if 'provider' in profile or 'request_options' in profile else None
        if proof.get('request_profile') != options:
            raise ValueError('Provider request options differ from calibration observations')
    extra_head = dict(enabled=False)
    if bool(head_proof) != bool(head_source):
        raise ValueError("Provide both head calibration protocol and source predictions")
    if head_proof:
        hp, source = sealed(head_proof), sealed(head_source)
        if (hp["predictions"] != sha(head_source) or source["policy"] != sha(policy_file)
                or hp["snapshot"] != policy["calibration_snapshot"]
                or hp["model"] != tp["model"] or hp["endpoint"] != tp["endpoint"] or hp["rubric"] != head.RUBRIC):
            raise ValueError("Head calibration does not match positive policy/text model")
        extra_head = dict(enabled=True, depth=hp["depth"], calibration_protocol_sha256=sha(head_proof))
    folder = Path(__file__).parent
    recipe = dict(version=1, positive_policy_sha256=sha(policy_file),
                  ranker_model_sha256=policy["ranker_model"], calibrated_gallery_docs_sha256=policy["docs"],
                  text=dict(model=tp["model"], endpoint=tp["endpoint"], depth=tp["depth"], batch_size=tp["batch_size"]),
                  vision=dict(model=vp["model"], endpoint=vp["endpoint"], edge=vp["edge"], group_size=vp["group_size"]),
                  endpoint_digest_format="sha256_canonical_json_string", head=extra_head,
                  calibration_proofs=dict(text=sha(text_proof), vision=sha(vision_proof)),
                  components_sha256={name: sha(folder/name) for name in MODULES},
                  promotion="requires separate same-cohort quality/cost gate and live-gallery confirmation")
    for key, proof in (('text',tp),('vision',vp)):
        if 'request_profile' in proof:recipe[key]['request_profile']=proof['request_profile']
    if relevance:
        recipe["vision"]["rubric_profile"] = rubric_profile
        recipe["components_sha256"]["search_relevance.py"] = sha(Path(search_relevance.__file__))
        recipe["components_sha256"]["../prompts/search-relevance-v1.txt"] = sha(search_relevance.PROMPT_FILE)
    seal_write(out, recipe)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "text-votes", "vision-votes", "text-proof", "vision-proof", "text-config", "vision-config", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--head-proof", type=Path)
    p.add_argument("--head-source", type=Path)
    a = p.parse_args()
    freeze(a.policy, a.text_votes, a.vision_votes, a.text_proof, a.vision_proof,
           a.text_config, a.vision_config, a.out, a.head_proof, a.head_source)
