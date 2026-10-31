"""Frozen-model activation readout and single-position causal interventions."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
for k, v in {'HF_HOME': str(WORK/'cache/huggingface'), 'HF_HUB_OFFLINE': '1',
             'HF_HUB_DISABLE_TELEMETRY': '1', 'TOKENIZERS_PARALLELISM': 'false',
             'CUDA_CACHE_PATH': str(WORK/'cache/cuda'), 'OMP_NUM_THREADS': '4',
             'MKL_NUM_THREADS': '4'}.items():
    os.environ[k] = v
import hashlib
import json
import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def log(event, **kwargs):
    value = {'event': event, 'time': time.time(), **kwargs}
    save(ROOT/'results/status.json', value)
    with (ROOT/'results/events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False)+'\n')
    print(json.dumps(value, ensure_ascii=True), flush=True)

def dump_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Engine:
    def __init__(self, protocol):
        self.p = protocol
        self.tok = AutoTokenizer.from_pretrained(WORK/protocol['model'], local_files_only=True, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(WORK/protocol['model'], local_files_only=True,
                        dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        self.model.requires_grad_(False)
        self.layers = self.model.model.layers
        self.ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in 'ABC']
        assert all(self.tok.encode(c, add_special_tokens=False)==[i] for c,i in zip('ABC',self.ids))
        assert not any(p.requires_grad for p in self.model.parameters())
        self.batch = protocol['evaluation']['batch']
        self.cache = {}; self.context_tokens = {}; self.token_audit = []
        log('model_loaded', parameters=sum(p.numel() for p in self.model.parameters()),
            allocated_gb=torch.cuda.memory_allocated()/1e9)

    def weight_hash(self):
        h=hashlib.sha256()
        for name,p in self.model.named_parameters():
            h.update(name.encode()); h.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()

    def encode(self, rows):
        texts = [self.tok.apply_chat_template([{'role':'user','content':r['user']}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False) for r in rows]
        enc = self.tok(texts, padding=True, add_special_tokens=False, return_offsets_mapping=True, return_tensors='pt')
        offsets = enc.pop('offset_mapping').numpy()
        assert enc['input_ids'].shape[1] <= self.p['evaluation']['max_tokens']
        positions=[]; masks=[]
        for i,(r,t) in enumerate(zip(rows,texts)):
            start=t.index(r['user']); point=start+r['context_end']-1
            hits=np.flatnonzero((offsets[i,:,0]<=point)&(offsets[i,:,1]>point))
            assert len(hits)==1, (r['id'],point)
            pos=int(hits[0]); positions.append(pos)
            # No portion of the question or answer choices may enter the readout token.
            assert offsets[i,pos,1] <= start+r['question_start']
            valid=enc['attention_mask'][i].bool()
            prefix=enc['input_ids'][i,:pos+1][valid[:pos+1]].tolist()
            cid=r['context_id']
            if cid in self.context_tokens: assert prefix==self.context_tokens[cid], cid
            else: self.context_tokens[cid]=prefix
            mask=(offsets[i,:,0]>=start)&(offsets[i,:,1]<=start+r['context_end'])&(offsets[i,:,1]>offsets[i,:,0])
            assert mask.sum()>0
            masks.append(torch.tensor(mask))
        inputs={k:v.to('cuda') for k,v in enc.items()}
        inputs['position_ids']=(inputs['attention_mask'].cumsum(-1)-1).clamp_min(0)
        return inputs, torch.tensor(positions, device='cuda'), torch.stack(masks).to('cuda')

    @torch.inference_mode()
    def extract(self, contexts, question_fn, split):
        all_h=[]; means=[]
        for st in range(0,len(contexts),self.batch):
            cc=contexts[st:st+self.batch]; rows=[question_fn(c,'owner',0) for c in cc]
            inputs,pos,mask=self.encode(rows); ii=torch.arange(len(rows),device='cuda')
            collected={}; handles=[]
            def emb_hook(module,args,out):
                collected[0]=out[ii,pos].float().cpu()
                collected['mean']=(out.float()*mask[:,:,None]).sum(1).div(mask.sum(1)[:,None]).cpu()
            handles.append(self.model.model.embed_tokens.register_forward_hook(emb_hook))
            for layer in range(1,len(self.layers)+1):
                def capture(module,args,out,layer=layer):
                    value=out[0] if isinstance(out,tuple) else out
                    collected[layer]=value[ii,pos].float().cpu()
                handles.append(self.layers[layer-1].register_forward_hook(capture))
            try: self.model.model(**inputs,use_cache=False)
            finally:
                for handle in handles: handle.remove()
            hs=torch.stack([collected[j] for j in range(len(self.layers)+1)],1)
            all_h.append(hs); means.append(collected['mean'])
            for j,c in enumerate(cc): self.cache[c['id']]=hs[j]
            if st==0 or (st//self.batch+1)%10==0:
                log('extract',split=split,done=min(st+self.batch,len(contexts)),total=len(contexts))
        value={'h':torch.cat(all_h), 'mean':torch.cat(means), 'ids':[c['id'] for c in contexts]}
        torch.save(value, ROOT/'results'/f'{split}_activations.pt')
        return value

    @torch.inference_mode()
    def score(self, rows, spec=None):
        result=[]
        for st in range(0,len(rows),self.batch):
            batch=rows[st:st+self.batch]; inputs,pos,_=self.encode(batch)
            ii=torch.arange(len(batch),device='cuda'); handles=[]; audits={}
            if spec:
                layer=spec['layer']; method=spec['method']
                donor=torch.stack([self.cache[r['donor_context_id']][layer] for r in batch]).to('cuda')
                cached_recipient=torch.stack([self.cache[r['context_id']][layer] for r in batch]).to('cuda')
                basis=spec.get('basis'); reference=spec.get('reference_basis')
                if basis is not None: basis=basis.to('cuda')
                if reference is not None: reference=reference.to('cuda')
                def patch(module,args,out):
                    value=out[0] if isinstance(out,tuple) else out
                    old=value[ii,pos].float(); diff=donor-old
                    delta=diff if method=='full_vector' else (diff@basis)@basis.T
                    if method in ('random_rank_matched_101','random_rank_matched_202','shuffled_probe_rank_matched'):
                        target=((diff@reference)@reference.T).norm(dim=-1,keepdim=True)
                        delta=delta*(target/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12))
                    new=(old+delta).to(value.dtype)
                    actual=new.float()-old
                    audits['delta_norm']=delta.norm(dim=-1).cpu().tolist()
                    audits['actual_delta_norm']=actual.norm(dim=-1).cpu().tolist()
                    audits['base_norm']=old.norm(dim=-1).cpu().tolist()
                    audits['cache_discrepancy_norm']=(old-cached_recipient).norm(dim=-1).cpu().tolist()
                    if method in ('probe_subspace','same_role_donor'):
                        audits['actual_projection_error']=((new.float()-donor)@basis).norm(dim=-1).cpu().tolist()
                        if spec.get('probe_w') is not None:
                            audits['actual_probe_score_error']=((new.float()-donor)@spec['probe_w'].to('cuda')).norm(dim=-1).cpu().tolist()
                    changed=value.clone(); changed[ii,pos]=new
                    return (changed,)+out[1:] if isinstance(out,tuple) else changed
                handles.append(self.layers[layer-1].register_forward_hook(patch))
            try:
                h=self.model.model(**inputs,use_cache=False).last_hidden_state[:,-1]
                logits=self.model.lm_head(h).float(); lab=logits[:,self.ids]
                top=logits.argmax(-1).cpu().tolist(); labs=lab.cpu().tolist()
                masses=(lab.logsumexp(-1)-logits.logsumexp(-1)).exp().cpu().tolist()
            finally:
                for handle in handles: handle.remove()
            for j,(r,t,l,mass) in enumerate(zip(batch,top,labs,masses)):
                pred='ABC'[self.ids.index(t)] if t in self.ids else 'other'
                tie=sum(v==max(l) for v in l)>1
                cond='ABC'[int(np.argmax(l))]
                item={'id':r['id'],'context_id':r['context_id'],'block_id':r['block_id'],
                      'question_role':r['role'],'order':r['order'],'pred':pred,'conditional_pred':cond,
                      'top_token_id':t,'logits':l,'candidate_mass':mass,'tie':tie,
                      'correct':bool(pred==r['correct_letter'] and not tie),
                      'expected_letter':r['correct_letter'],'invalid':pred=='other'}
                for k in ('pair_id','donor_context_id','target_role','original_letter','family','owner_slot','reporter_slot','target_before','target_after'):
                    if k in r: item[k]=r[k]
                if spec:
                    item.update({k:v[j] for k,v in audits.items()})
                    item['method']=spec['method']; item['layer']=spec['layer']
                result.append(item)
            if st==0 or (st//self.batch+1)%50==0:
                log('score',method=spec['method'] if spec else 'baseline',layer=spec['layer'] if spec else None,
                    done=min(st+self.batch,len(rows)),total=len(rows))
        return result

def ridge_candidates(train_x, dev_x, train_y, dev_y, alphas):
    """Dual ridge; all normalization uses train only. Coefficients in raw coordinates."""
    x=train_x.double(); z=dev_x.double()
    mean=x.mean(0); scale=(x-mean).square().mean().sqrt().clamp_min(1e-8)
    x=(x-mean)/scale; z=(z-mean)/scale
    target=torch.nn.functional.one_hot(torch.tensor(train_y),3).double()
    prior=target.mean(0); yc=target-prior
    eig, vec=torch.linalg.eigh(x@x.T)
    eig=eig.clamp_min(0); vy=vec.T@yc
    options=[]
    for alpha in alphas:
        w=x.T@(vec@(vy/(eig+len(x)*alpha)[:,None]))/scale
        w=w-w.mean(1,keepdim=True)
        b=prior-mean@w
        pred=(dev_x.float()@w.float()+b.float()).argmax(-1).numpy()
        acc=float(np.mean(pred==dev_y))
        options.append({'alpha':alpha,'dev_accuracy':acc,'w':w.float(),'b':b.float()})
    best=max(options,key=lambda c:(c['dev_accuracy'],-c['alpha']))
    return best,[{k:v for k,v in c.items() if k not in ('w','b')} for c in options]

def basis_for(w):
    w=w.double()-w.double().mean(1,keepdim=True)
    u,s,_=torch.linalg.svd(w,full_matrices=False)
    rank=min(2,int((s>s[0]*1e-6).sum()))
    assert rank>0
    u=u[:,:rank].float()
    assert torch.allclose(u.T@u,torch.eye(rank),atol=1e-5)
    # The projector preserves every class-logit contrast used by this probe.
    assert torch.allclose(u@u.T@w.float(),w.float(),atol=1e-5,rtol=1e-4)
    return u
