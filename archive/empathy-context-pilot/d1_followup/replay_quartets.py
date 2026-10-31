"""Reload checkpoints and independently score reconstructed quartet inputs."""
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
sys.path.insert(0,str(BASE))
from common import model_at,predict

data=torch.load(BASE/'mechanistic_v2/data/prepared.pt',weights_only=False)['confirmation']['original']
audit=json.loads((ROOT/'results/data_audit.json').read_text())['quartets']
pairs=audit['row_pairs']

def input_cell(ci,ri):
    # Reconstruct directly using separator positions implied by response length and attention length.
    ids=data['input_ids'];rl=int(data['response_mask'][ri].sum());clen=int(data['attention_mask'][ci].sum())
    assert rl==int(data['response_mask'][ci].sum())
    r=ids[ri,1:1+rl].tolist();ctx=ids[ci,rl+2:clen-1].tolist()
    seq=[101]+r+[102]+ctx+[102]
    return seq+[0]*(256-len(seq)),[1]*len(seq)+[0]*(256-len(seq))

aa=[];bb=[]
for side in [0,1]:
    for i,j in pairs:
        ri=(i,j)[side];aa.append(input_cell(i,ri));bb.append(input_cell(j,ri))
pack=lambda rows:dict(input_ids=torch.tensor([x[0] for x in rows]),attention_mask=torch.tensor([x[1] for x in rows]))
A=pack(aa);B=pack(bb);n=len(pairs)
for seed in [17,29,43]:
    model=model_at(BASE/f'checkpoints/response_context_{seed}',seed)
    ma,_=predict(model,A);mb,_=predict(model,B)
    inter=(ma[:n]-mb[:n])-(ma[n:]-mb[n:])
    saved=np.load(ROOT/f'results/effects_{seed}.npz')['E4_interaction']
    error=float(np.max(np.abs(inter-saved)));assert error<1e-5,error
    np.savez_compressed(ROOT/f'results/quartet_replay_{seed}.npz',margin_A=ma,margin_B=mb,interaction=inter,max_error=error)
    print(json.dumps(dict(seed=seed,max_error=error)),flush=True)
    del model;torch.cuda.empty_cache()
