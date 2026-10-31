"""Local Qwen inference and exact last-position attention-head interventions."""
import os, json, time, hashlib, random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'cache/huggingface')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['CUDA_CACHE_PATH']=str(ROOT/'cache/cuda')
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
P=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
for d in ['results','logs','data']: (ROOT/d).mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
START=time.time()

def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def log(event,**kw):
    r=dict(event=event,timestamp=time.time(),elapsed_seconds=time.time()-START,**kw)
    line=json.dumps(r,ensure_ascii=False);print(line,flush=True)
    with (ROOT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(line+'\n')
    save(ROOT/'results/status.json',r)

def guard():
    if time.time()-START>P['runtime_cap_seconds']:raise TimeoutError('Frozen eight-hour compute cap reached')

class Engine:
    def __init__(self):
        self.tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3-4B',local_files_only=True,padding_side='left')
        self.model=AutoModelForCausalLM.from_pretrained(ROOT/'models/Qwen3-4B',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        self.layers=self.model.model.layers
        self.labels={x:self.tok.encode(x,add_special_tokens=False) for x in ['A','B']}
        assert all(len(v)==1 for v in self.labels.values()),self.labels
        self.label_ids=[self.labels['A'][0],self.labels['B'][0]]
        self.batch=P['batch_size']
        log('model_loaded',layers=len(self.layers),heads=32,head_dim=128,allocated_gb=torch.cuda.memory_allocated()/1e9)

    def text(self,user):
        return self.tok.apply_chat_template([dict(role='user',content=user)],tokenize=False,add_generation_prompt=True,enable_thinking=False)

    def encode(self,users):
        texts=[self.text(u) for u in users]
        for s in texts[:2]:
            base=self.tok.encode(s,add_special_tokens=False)
            for label in ['A','B']:
                assert self.tok.encode(s+label,add_special_tokens=False)==base+self.labels[label], 'Continuation token boundary mismatch'
        enc=self.tok(texts,add_special_tokens=False,padding=True,return_tensors='pt')
        assert enc['input_ids'].shape[1]<=P['max_input_tokens'],enc['input_ids'].shape
        return enc

    @torch.inference_mode()
    def run(self,users,capture=False,donor=None,selection=None,enc=None):
        enc=self.encode(users) if enc is None else enc
        outs=[];mass=[];caps=[]
        for st in range(0,len(enc['input_ids']),self.batch):
            guard();end=min(st+self.batch,len(enc['input_ids']))
            inp={k:v[st:end].to('cuda') for k,v in enc.items()}
            inp['position_ids']=(inp['attention_mask'].cumsum(-1)-1).clamp_min(0)
            local={};handles=[]
            def hook_for(l):
                def hook(module,args):
                    x=args[0]
                    assert x.shape[-1]==32*128,x.shape
                    if capture:local[l]=x[:,-1].detach().cpu().clone()
                    if selection and str(l) in selection:
                        heads=selection[str(l)]
                        y=x.clone();z=y[:,-1].view(-1,32,128)
                        source=donor[st:end,l].to('cuda').view(-1,32,128)
                        z[:,heads]=source[:,heads]
                        return (y,)+args[1:]
                return hook
            for l,layer in enumerate(self.layers):
                if capture or (selection and str(l) in selection):handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook_for(l)))
            try:
                hidden=self.model.model(**inp,use_cache=False).last_hidden_state[:,-1]
                logits=self.model.lm_head(hidden).float()
                labs=logits[:,self.label_ids]
                outs.append(labs.cpu().numpy())
                mass.append(torch.exp(torch.logsumexp(labs,-1)-torch.logsumexp(logits,-1)).cpu().numpy())
                if capture:caps.append(torch.stack([local[l] for l in range(len(self.layers))],dim=1))
            finally:
                for h in handles:h.remove()
        return dict(logits=np.concatenate(outs),mass=np.concatenate(mass),cache=torch.cat(caps) if capture else None,lengths=enc['attention_mask'].sum(-1).numpy())

    @torch.inference_mode()
    def generate(self,users,seed):
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
        result=[]
        for st in range(0,len(users),self.batch):
            guard();enc=self.encode(users[st:st+self.batch]);inp={k:v.to('cuda') for k,v in enc.items()}
            out=self.model.generate(**inp,do_sample=True,temperature=P['generation']['temperature'],top_p=P['generation']['top_p'],top_k=P['generation']['top_k'],max_new_tokens=P['generation']['max_new_tokens'],pad_token_id=self.tok.pad_token_id)
            result.extend(self.tok.batch_decode(out[:,inp['input_ids'].shape[1]:],skip_special_tokens=True))
        return result

def family_mean_ci(values,families):
    values=np.asarray(values,float);families=np.asarray(families)
    keys=np.unique(families);means=np.array([values[families==g].mean() for g in keys])
    rng=np.random.default_rng(P['statistics']['seed']);ix=rng.integers(len(keys),size=(P['statistics']['bootstrap_replicates'],len(keys)))
    boot=means[ix].mean(1)
    return dict(mean=float(means.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),per_family={str(g):float(v) for g,v in zip(keys,means)},n_families=len(keys),n_observations=len(values))

def restoration(delta,ef,er,groups):
    delta=np.asarray(delta,float);ef=np.asarray(ef,float);er=np.asarray(er,float);groups=np.asarray(groups)
    den=delta**2;err=((delta-ef)**2+(delta-er)**2)/2
    keys=np.unique(groups)
    D=np.array([den[groups==g].mean() for g in keys]);E=np.array([err[groups==g].mean() for g in keys])
    rng=np.random.default_rng(P['statistics']['seed']);ix=rng.integers(len(keys),size=(P['statistics']['bootstrap_replicates'],len(keys)))
    boot=1-E[ix].mean(1)/np.maximum(D[ix].mean(1),1e-20)
    val=float(1-E.mean()/max(D.mean(),1e-20))
    return dict(F=val,F_forward=float(1-np.mean((delta-ef)**2)/max(den.mean(),1e-20)),F_reverse=float(1-np.mean((delta-er)**2)/max(den.mean(),1e-20)),ci95=np.quantile(boot,[.025,.975]).tolist(),rms_delta=float(np.sqrt(den.mean())),mean_absolute_effect=float(np.mean((abs(ef)+abs(er))/2)),per_family={str(k):float(1-e/max(d,1e-20)) for k,d,e in zip(keys,D,E)}),boot

def effect(engine,pairs,c0,c1,sel,donor_index=None):
    u0=[p['user0'] for p in pairs];u1=[p['user1'] for p in pairs]
    signs=np.array([1 if p['label0']=='A' else -1 for p in pairs])
    m0=(c0['logits'][:,0]-c0['logits'][:,1])*signs
    m1=(c1['logits'][:,0]-c1['logits'][:,1])*signs
    d0=c0['cache'] if donor_index is None else c0['cache'][donor_index]
    d1=c1['cache'] if donor_index is None else c1['cache'][donor_index]
    f=engine.run(u1,donor=d0,selection=sel)['logits'];r=engine.run(u0,donor=d1,selection=sel)['logits']
    ef=(f[:,0]-f[:,1])*signs-m1
    er=m0-(r[:,0]-r[:,1])*signs
    return m0-m1,ef,er
