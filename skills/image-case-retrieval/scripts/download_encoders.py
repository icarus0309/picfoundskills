"""Download the fixed feature encoders expected by the packaged LightGBM model.

These local encoders are separate from the freely configurable LLM and VLM.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
SOURCES={
 'bge':('Xenova/bge-small-zh-v1.5','75c43b069aac4d136ba6bc1122f995fedcfd2781',['onnx/model_quantized.onnx','tokenizer.json']),
 'clip':('Xenova/chinese-clip-vit-base-patch16','f26904860903e70e050b8f48255e5f48401816e9',['onnx/model_quantized.onnx','tokenizer.json','preprocessor_config.json'])}
def download(out):
    for name,(repo,revision,files) in SOURCES.items():
        target=out/name;target.mkdir(parents=True,exist_ok=True);hashes={}
        for file in files:
            source=Path(hf_hub_download(repo_id=repo,revision=revision,filename=file))
            dest=target/Path(file).name
            if not dest.exists() or hashlib.sha256(dest.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():shutil.copy2(source,dest)
            hashes[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
        (target/'source.json').write_text(json.dumps(dict(repo=repo,revision=revision,sha256=hashes),indent=2),encoding='utf-8')
        print(name,target,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);download(p.parse_args().out)
