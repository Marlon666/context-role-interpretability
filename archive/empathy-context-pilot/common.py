import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import json, time, random, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from transformers import AutoTokenizer, DistilBertForSequenceClassification

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/'protocol.json').read_text())
DEVICE = 'cuda'
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def log(event, **kw):
    record = dict(timestamp=time.time(), event=event, **kw)
    line = json.dumps(record, ensure_ascii=False)
    print(line, flush=True)
    with (ROOT/'logs/events.jsonl').open('a', encoding='utf-8') as f:
        f.write(line+'\n')
    save_json(ROOT/'results/status.json', record)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def tokenizer():
    return AutoTokenizer.from_pretrained(ROOT/'models/distilbert-base-uncased', local_files_only=True)

def model_at(path=None, seed=17):
    seed_all(seed)
    model = DistilBertForSequenceClassification.from_pretrained(
        path or ROOT/'models/distilbert-base-uncased', num_labels=2,
        local_files_only=True, attn_implementation='sdpa')
    return model.to(DEVICE)

def encode(rows, condition='response_context', tok=None):
    tok = tok or tokenizer()
    responses = tok([r['response_post'] for r in rows], add_special_tokens=False)['input_ids']
    contexts = tok([r['seeker_post'] for r in rows], add_special_tokens=False)['input_ids']
    ids, masks, rmasks, dropped = [], [], [], []
    for r, c in zip(responses, contexts):
        orig_r, orig_c = len(r), len(c)
        r = r[:P['response_token_budget']]
        seq = [tok.cls_token_id] + r + [tok.sep_token_id]
        if condition == 'response_context':
            c = c[:P['max_length'] - len(seq) - 1]
            seq += c + [tok.sep_token_id]
        real = len(seq)
        rm = [False] + [True]*len(r) + [False]*(P['max_length']-1-len(r))
        ids.append(seq+[tok.pad_token_id]*(P['max_length']-real))
        masks.append([1]*real+[0]*(P['max_length']-real))
        rmasks.append(rm)
        dropped.append((orig_r > len(r), orig_c > len(c)))
    return dict(input_ids=torch.tensor(ids), attention_mask=torch.tensor(masks),
                response_mask=torch.tensor(rmasks), truncation=np.array(dropped))

def batch_inputs(encoded, ix):
    return {k: encoded[k][ix].to(DEVICE) for k in ('input_ids','attention_mask')}

@torch.inference_mode()
def predict(model, enc, batch=32, representations=False):
    model.eval()
    margins, reps = [], []
    for start in range(0,len(enc['input_ids']),batch):
        sl = slice(start,start+batch)
        out = model(**batch_inputs(enc,sl), output_hidden_states=representations)
        margins.append((out.logits[:,1]-out.logits[:,0]).float().cpu().numpy())
        if representations:
            rm = enc['response_mask'][sl].to(DEVICE).unsqueeze(-1)
            layers = []
            for h in out.hidden_states:
                mean = (h*rm).sum(1)/rm.sum(1).clamp_min(1)
                layers.append(torch.stack((h[:,0],mean),1).float().cpu().numpy())
            reps.append(np.stack(layers,1))
    return np.concatenate(margins), np.concatenate(reps) if representations else None

def metrics(y, margin):
    y = np.asarray(y); pred = np.asarray(margin)>0
    return dict(n=len(y),accuracy=float(accuracy_score(y,pred)),
        macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
        per_class_f1=f1_score(y,pred,average=None,labels=[0,1],zero_division=0).tolist(),
        auc=float(roc_auc_score(y,margin)), confusion=confusion_matrix(y,pred,labels=[0,1]).tolist(),
        predicted_positive_rate=float(pred.mean()))

def bootstrap(values, families, seed=20261023, draws=5000):
    table = pd.DataFrame({'v':np.asarray(values,dtype=float),'g':families}).groupby('g')['v'].mean()
    a = table.to_numpy()
    rng = np.random.default_rng(seed)
    means = a[rng.integers(len(a),size=(draws,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),
                n_families=len(a),n_cases=len(values))

def check_time():
    path = ROOT/'results/compute_start.json'
    if path.exists():
        elapsed = time.time()-json.loads(path.read_text())['timestamp']
        if elapsed>P['compute_time_limit_seconds']:
            raise TimeoutError('Predeclared eight-hour compute window exhausted')

