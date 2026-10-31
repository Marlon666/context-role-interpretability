import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'cache/huggingface')
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['HF_HUB_DISABLE_XET']='1'
import json,time
from huggingface_hub import HfApi,snapshot_download
repo='Qwen/Qwen3-4B'
info=HfApi().model_info(repo,token=False)
meta=dict(repo=repo,revision=info.sha,gated=info.gated,private=info.private,started=time.time())
(ROOT/'models').mkdir(exist_ok=True)
(ROOT/'models/model_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(json.dumps(meta),flush=True)
snapshot_download(repo,revision=info.sha,token=False,local_dir=ROOT/'models/Qwen3-4B',allow_patterns=['*.json','*.safetensors','*.jinja','vocab.json','merges.txt','LICENSE','README.md'],max_workers=4)
meta['completed']=time.time()
(ROOT/'models/model_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('DOWNLOAD COMPLETE',flush=True)
