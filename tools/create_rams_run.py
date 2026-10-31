"""Stage a NEW seed-17 TRAIN/DEV run without changing the historical archive."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='New run name under .runs; refuses overwrite')
    parser.add_argument('--rams-dir', type=Path, required=True, help='Extracted RAMS_1.0c directory')
    parser.add_argument('--model-dir', type=Path, required=True, help='Local distilbert-base-uncased snapshot')
    parser.add_argument('--prepare', action='store_true', help='Prepare complete TRAIN/DEV; no GPU inference')
    parser.add_argument('--train', action='store_true', help='Prepare, then train all three arms on CUDA')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.name):
        parser.error('Use a short alphanumeric run name, optionally with - or _.')
    # absolute() avoids Windows realpath ACL traversal on readable source directories.
    rams = args.rams_dir.absolute()
    model = args.model_dir.absolute()
    if not rams.is_dir() or not model.is_dir():
        parser.error('Both source directories must exist and be readable.')
    for rel in ('data/train.jsonlines','data/dev.jsonlines','scorer/scorer.py','scorer/event_role_multiplicities.txt'):
        if not (rams/rel).is_file():
            parser.error(f'Missing required RAMS file: {rel}')
    cfg = json.loads((model/'config.json').read_text(encoding='utf-8'))
    if cfg.get('model_type') != 'distilbert' or cfg.get('n_layers') != 6 or cfg.get('dim') != 768:
        parser.error('This historical computation requires the six-layer, 768-dimensional DistilBERT backbone.')
    if not any((model/name).is_file() for name in ('model.safetensors','pytorch_model.bin')):
        parser.error('The model directory must include pretrained weights.')
    base = ROOT/'.runs'/args.name
    if base.exists():
        parser.error(f'Run already exists: {base}; choose a new name.')
    study = base/'research_rams_roles'
    study.mkdir(parents=True)
    for name in ('prepare_data.py','training_runner.py'):
        shutil.copyfile(ROOT/'archive/workspace/research_rams_roles'/name, study/name)
    data_dest = base/'research_scope_review/sources/rams/RAMS_1.0c'
    # A small local copy preserves the original sibling-directory contract without symlink assumptions.
    shutil.copytree(rams, data_dest)
    protocol = json.loads((ROOT/'configs/rams_train_dev_template.json').read_text(encoding='utf-8'))
    protocol['models']['pretrained_path'] = model.as_posix()
    protocol['task_definition']['local_archive'] = 'Local extracted data copied from --rams-dir'
    protocol['fresh_run_name'] = args.name
    (study/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    manifest = {
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'purpose':'Fresh seed-17 TRAIN/DEV rerun; not an extension of a historical confirmation lock',
        'command':sys.argv,
        'source_sha256':{name:digest(study/name) for name in ('prepare_data.py','training_runner.py','protocol.json')},
        'source_rams_dir':str(rams),'pretrained_dir':str(model),
        'test_model_inference':False,
    }
    (base/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'run_directory':str(base),'study_directory':str(study)}),flush=True)
    if args.prepare or args.train:
        subprocess.run([sys.executable,'-X','utf8',str(study/'prepare_data.py')],check=True)
    if args.train:
        subprocess.run([sys.executable,'-X','utf8',str(study/'training_runner.py'),'--train'],check=True)
    else:
        print('Staged only or CPU-prepared. Training has not been started.')

if __name__=='__main__':
    main()
