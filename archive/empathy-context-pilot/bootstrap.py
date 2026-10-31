"""Download public research assets anonymously; record exact revisions/hashes."""
import os
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
from pathlib import Path
import hashlib, json, sys, time, zipfile
import xml.etree.ElementTree as ET
import requests

ROOT = Path(__file__).resolve().parent
for folder in ['data/raw', 'models', 'results', 'logs', 'checkpoints', 'cache']:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)

def fetch(url, dst):
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    dst.write_bytes(r.content)
    print('downloaded', dst.name, len(r.content), flush=True)
    return hashlib.sha256(r.content).hexdigest()

def main():
    import torch
    import transformers
    assert torch.cuda.is_available(), 'CUDA must work before downloading model weights'
    x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    assert torch.isfinite(y).all().item()
    env = {'python': sys.version, 'torch': torch.__version__, 'transformers': transformers.__version__,
           'gpu': torch.cuda.get_device_name(0), 'capability': torch.cuda.get_device_capability(0),
           'cuda': torch.version.cuda, 'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
           'timestamp': time.time()}
    print(json.dumps(env), flush=True)
    (ROOT/'results/environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    api = requests.get('https://api.github.com/repos/behavioral-data/Empathy-Mental-Health/commits/master', timeout=60)
    api.raise_for_status()
    commit = api.json()['sha']
    base = f'https://raw.githubusercontent.com/behavioral-data/Empathy-Mental-Health/{commit}/'
    hashes = {}
    for name in ['dataset/interpretations-reddit.csv', 'README.md', 'Althoff attribution only license.docx']:
        hashes[name] = fetch(base + requests.utils.quote(name, safe='/'), ROOT/'data/raw'/Path(name).name)
    with zipfile.ZipFile(ROOT/'data/raw/Althoff attribution only license.docx') as z:
        xml = ET.fromstring(z.read('word/document.xml'))
        text = '\n'.join(''.join(p.itertext()) for p in xml.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'))
    (ROOT/'data/raw/LICENSE-extracted.txt').write_text(text, encoding='utf-8')
    info = requests.get('https://huggingface.co/api/models/distilbert/distilbert-base-uncased', timeout=60)
    info.raise_for_status()
    revision = info.json()['sha']
    from huggingface_hub import snapshot_download
    snapshot_download('distilbert/distilbert-base-uncased', revision=revision,
                      local_dir=str(ROOT/'models/distilbert-base-uncased'), token=False,
                      allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt'],
                      max_workers=2)
    manifest = {'dataset_commit': commit, 'dataset_hashes': hashes, 'model_revision': revision,
                'model': 'distilbert/distilbert-base-uncased',
                'protocol_sha256': hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()}
    (ROOT/'results/provenance.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('ASSETS_READY', flush=True)

if __name__ == '__main__':
    main()
