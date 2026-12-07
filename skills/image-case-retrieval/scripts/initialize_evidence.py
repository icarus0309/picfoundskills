"""Create a local A-policy runtime for configurable OpenAI-compatible models.

No model calls, labels, or calibration are performed. This is an explicitly
unvalidated model/endpoint transfer of the published decision policy.
"""
import argparse
from pathlib import Path
from budgeted_review import digest, sealed, seal_write
from freeze_evidence_recipe import MODULES
from providers import load_vision_config, request_profile
from weighted_retrieval import sha

def initialize(llm_config, vlm_config, out, model=None):
    scripts=Path(__file__).parent
    assets=scripts.parent/'assets'
    model=model or assets/'semantic-ranker'
    source=assets/'evidence-fusion-a'/'policy.json'
    policy=sealed(source)
    if sha(model/'model.json')!=policy['ranker_model']:
        raise ValueError('The published A decision policy requires its packaged semantic ranker')
    out.mkdir(parents=True,exist_ok=True)
    policy_file=out/'policy.json'; seal_write(policy_file,policy)
    connections={}
    for name, file, default in [('text',llm_config,'deepseek'),('vision',vlm_config,'qwen')]:
        conf,_=load_vision_config(file)
        item=dict(model=conf['model'],endpoint=digest(conf['base_url'].rstrip('/')))
        if 'provider' in conf or 'request_options' in conf:item['request_profile']=request_profile(conf,default)
        connections[name]=item
    connections['text'].update(depth=256,batch_size=24)
    connections['vision'].update(edge=768,group_size=8)
    recipe=dict(version=1,positive_policy_sha256=sha(policy_file),
        ranker_model_sha256=policy['ranker_model'],calibrated_gallery_docs_sha256=policy['docs'],
        **connections,head=dict(enabled=False),components_sha256={name:sha(scripts/name) for name in MODULES},
        endpoint_digest_format='sha256_canonical_json_string',
        calibration_status='unvalidated_model_or_endpoint_transfer',
        source_policy_sha256=sha(source),
        evidence_note='Historical scores apply only to their recorded models, endpoints and corpus; this runtime needs independent validation.')
    recipe_file=out/'recipe.json';seal_write(recipe_file,recipe)
    return policy_file,recipe_file

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('llm-config','vlm-config','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model',type=Path)
    a=p.parse_args();print(initialize(a.llm_config,a.vlm_config,a.out,a.model))
