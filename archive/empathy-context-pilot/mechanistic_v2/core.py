import sys, os, json, time, hashlib, gc
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE))
from common import model_at, encode, batch_inputs, tokenizer, save_json, metrics, DEVICE
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'protocol.json').read_text())
for sub in ['data','results','cache','logs','output/pdf','tmp/pdfs']:
    (ROOT/sub).mkdir(parents=True,exist_ok=True)

def log(event,**kw):
    rec=dict(timestamp=time.time(),event=event,**kw)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
    with (ROOT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    save_json(ROOT/'results/status.json',rec)

def check_time():
    p=ROOT/'results/start.json'
    if not p.exists():
        save_json(p,dict(timestamp=time.time(),protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()))
    rec=json.loads(p.read_text())
    assert rec['protocol_sha256']==hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
    if time.time()-rec['timestamp']>CFG['runtime_limit_seconds']:raise TimeoutError('Eight-hour v2 window exhausted')

def recovery(delta,ef,er):
    den=np.mean(np.asarray(delta,dtype=float)**2)
    return float(1-np.mean(.5*((delta-ef)**2+(delta-er)**2))/max(den,1e-20))

def terms(delta,ef,er):
    return .5*((delta-ef)**2+(delta-er)**2)

def interval(values):
    return dict(ci95=np.quantile(values,[.025,.975]).tolist(),ci9833=np.quantile(values,[.05/6,1-.05/6]).tolist())

def summarize(delta,ef,er,groups,random_ef=None,random_er=None):
    groups=np.asarray(groups); unique=np.unique(groups)
    ix=[np.flatnonzero(groups==g) for g in unique]
    den=np.array([np.mean(delta[j]**2) for j in ix])
    err=terms(delta,ef,er); eg=np.array([np.mean(err[j]) for j in ix])
    rng=np.random.default_rng(6123); draw=rng.integers(len(ix),size=(3000,len(ix)))
    counts=np.array([len(j) for j in ix]); dd=(den[draw]*counts[draw]).sum(1)
    ff=1-(eg[draw]*counts[draw]).sum(1)/np.maximum(dd,1e-20)
    out=dict(F=recovery(delta,ef,er),**interval(ff),n_groups=len(unique),n_pairs=len(delta),
             forward_F=float(1-np.mean((delta-ef)**2)/max(np.mean(delta**2),1e-20)),
             reverse_F=float(1-np.mean((delta-er)**2)/max(np.mean(delta**2),1e-20)),
             rms_delta=float(np.sqrt(np.mean(delta**2))),rms_patch_effect=float(np.sqrt(np.mean(.5*(ef**2+er**2)))))
    if random_ef is not None:
        re=np.mean(terms(delta[None,:],random_ef,random_er),axis=0)
        rg=np.array([np.mean(re[j]) for j in ix])
        adv=((rg[draw]-eg[draw])*counts[draw]).sum(1)/np.maximum(dd,1e-20)
        out.update(random_F=[recovery(delta,a,b) for a,b in zip(random_ef,random_er)],
            advantage=float((np.mean(re)-np.mean(err))/max(np.mean(delta**2),1e-20)),advantage_interval=interval(adv))
    return out

def prepare():
    dest=ROOT/'data/prepared.pt'; meta_path=ROOT/'data/meta.json'
    if dest.exists(): return torch.load(dest,weights_only=False),json.loads(meta_path.read_text())
    df=pd.read_json(BASE/'data/natural_split.jsonl',lines=True); tok=tokenizer()
    all_rows={}; audit={}
    for split,src in [('discovery','val'),('confirmation','test')]:
        rows=df[df.split==src].sort_values('pair').to_dict('records')
        for row in rows:
            response=row['response_post']; rationale=row.get('rationales')
            parts=[] if not isinstance(rationale,str) else [s.strip() for s in rationale.split('|') if s.strip()]
            enc_r=tok(response,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            offsets=enc_r['offset_mapping'][:160]; mask=np.zeros(256,dtype=bool); status='no_rationale'
            if parts:
                status='aligned'; spans=[]
                for part in parts:
                    start=response.lower().find(part.lower())
                    if start<0 or response.lower().find(part.lower(),start+1)>=0: status='ambiguous_or_no_exact_match'; break
                    end=start+len(part)
                    if not offsets or end>offsets[-1][1]: status='truncated_rationale'; break
                    spans.append((start,end))
                if status=='aligned':
                    for j,(a,b) in enumerate(offsets):
                        if any(a<e and b>s for s,e in spans):mask[j+1]=True
                    if mask.sum()==0 or mask.sum()>len(offsets)-mask.sum():status='insufficient_nonrationale'
            row['rationale_mask']=mask.tolist();row['rationale_status']=status
        if split=='discovery':
            yes=[r for r in rows if r['rationale_status']=='aligned'][:96]
            ids={r['pair'] for r in yes}; rest=[r for r in rows if r['pair'] not in ids]
            rows=sorted(yes+rest[:192-len(yes)],key=lambda r:r['pair'])
        all_rows[split]=rows
        audit[split]=dict(n=len(rows),groups=len({r['group'] for r in rows}),rationale_status=pd.Series([r['rationale_status'] for r in rows]).value_counts().to_dict())
    data={}; meta={}
    for split,rows in all_rows.items():
        original=encode(rows,tok=tok); n=len(rows)
        context_lens=np.array([len(tok(r['seeker_post'],add_special_tokens=False,verbose=False)['input_ids']) for r in rows])
        ctx_rows=[]; m=[]; chosen_donors=[]
        for rep in range(2):
            for i,r in enumerate(rows):
                rng=np.random.default_rng(90811+10000*rep+i)
                valid=np.array([j for j in range(n) if rows[j]['group']!=r['group']])
                dist=np.abs(np.log1p(context_lens[valid])-np.log1p(context_lens[i]))
                near=valid[np.argsort(dist,kind='stable')[:24]]
                donor=int(rng.choice(near))
                if rep and donor==chosen_donors[i]:donor=int(next(j for j in near if j!=donor))
                chosen_donors.append(donor)
                ctx_rows.append(dict(r,seeker_post=rows[donor]['seeker_post']))
                m.append(dict(pair=r['pair'],group=int(r['group']),rep=rep,donor_pair=rows[donor]['pair'],
                    eligible=r['rationale_status']=='aligned',rationale_status=r['rationale_status'],
                    response_tokens=int(original['response_mask'][i].sum()),rationale_tokens=int(sum(r['rationale_mask']))))
        clean={k:torch.cat([v,v]) if isinstance(v,torch.Tensor) else np.concatenate([v,v]) for k,v in original.items()}
        corrupt=encode(ctx_rows,tok=tok)
        assert torch.equal(clean['input_ids'][clean['response_mask']],corrupt['input_ids'][corrupt['response_mask']])
        response={k:v.clone() if isinstance(v,torch.Tensor) else v.copy() for k,v in original.items()}
        for i,r in enumerate(rows):
            indices=torch.nonzero(original['response_mask'][i],as_tuple=True)[0].numpy()
            select=np.random.default_rng(7766+i).choice(indices,max(1,int(np.ceil(.2*len(indices)))),replace=False)
            response['input_ids'][i,select]=tok.mask_token_id
        rm=torch.tensor([r['rationale_mask'] for r in rows]*2,dtype=torch.bool)
        masks={}; eligible=np.array([r['eligible'] for r in m])
        for draw in range(20):
            out=torch.zeros_like(rm)
            for i in np.flatnonzero(eligible):
                pool=torch.nonzero(clean['response_mask'][i]&~rm[i],as_tuple=True)[0].numpy().tolist()
                ev=torch.nonzero(rm[i],as_tuple=True)[0].numpy(); rng=np.random.default_rng(14111+draw*1000+i%n)
                for p in rng.permutation(ev):
                    near=sorted(pool,key=lambda j:abs(j-p))[:min(8,len(pool))]
                    j=int(rng.choice(near));out[i,j]=True;pool.remove(j)
            masks[str(draw)]=out
        data[split]=dict(A=clean,B=corrupt,original=original,response=response,evidence_mask=rm,random_masks=masks,eligible=eligible)
        meta[split]=m
    torch.save(data,dest);save_json(meta_path,meta);save_json(ROOT/'results/data_audit.json',audit)
    log('data_prepared',audit=audit)
    return data,meta

def module_for(model,kind,layer):
    block=model.distilbert.transformer.layer[layer]
    return block.attention.out_lin if kind=='heads' else block.ffn.lin2 if kind=='units' else block

@torch.inference_mode()
def capture(model,enc,batch=16,blocks=False):
    cache={}; margins=[]; model.eval()
    for start in range(0,len(enc['input_ids']),batch):
        sl=slice(start,start+batch); handles=[]
        for kind in (['heads','units','block'] if blocks else ['heads','units']):
            for layer in range(6):
                key=f'{kind}_{layer}'
                if kind=='block':
                    def hook(mod,args,out,key=key):cache.setdefault(key,[]).append(out[0].float().cpu())
                    handles.append(module_for(model,kind,layer).register_forward_hook(hook))
                else:
                    def hook(mod,args,key=key):cache.setdefault(key,[]).append(args[0][:,0].float().cpu())
                    handles.append(module_for(model,kind,layer).register_forward_pre_hook(hook))
        try:
            out=model(**batch_inputs(enc,sl));margins.append((out.logits[:,1]-out.logits[:,0]).cpu().numpy())
        finally:
            for h in handles:h.remove()
    result={k:torch.cat(v) for k,v in cache.items()};result['margin']=np.concatenate(margins)
    return result

@torch.inference_mode()
def patched(model,enc,donor,kind,selection,position_mask=None,batch=24):
    vals=[]; model.eval()
    for start in range(0,len(enc['input_ids']),batch):
        sl=slice(start,start+batch);handles=[]
        for layer,indices in selection.items():
            layer=int(layer);key=f'{kind}_{layer}'
            src=donor[key][sl].to(DEVICE)
            if kind in ['heads','units']:
                dims=np.array([j for h in indices for j in range(h*64,(h+1)*64)]) if kind=='heads' else np.asarray(indices)
                def hook(mod,args,src=src,dims=dims):
                    x=args[0].clone();x[:,0,dims]=src[:,dims];return (x,)
                handles.append(module_for(model,kind,layer).register_forward_pre_hook(hook))
            else:
                mask=position_mask[sl].to(DEVICE)
                def hook(mod,args,out,src=src,mask=mask):
                    x=out[0].clone();x[mask]=src[mask];return (x,)
                handles.append(module_for(model,kind,layer).register_forward_hook(hook))
        try:
            out=model(**batch_inputs(enc,sl));vals.append((out.logits[:,1]-out.logits[:,0]).cpu().numpy())
        finally:
            for h in handles:h.remove()
    return np.concatenate(vals)

def pair_patch(model,A,B,ca,cb,kind,selection,mask=None):
    f=patched(model,B,ca,kind,selection,mask)-cb['margin']
    r=ca['margin']-patched(model,A,cb,kind,selection,mask)
    return f,r

def subset_enc(enc,ix):
    return {k:v[ix] for k,v in enc.items()}

def subset_cache(cache,ix):return {k:v[ix] for k,v in cache.items()}

def units_rank(model,encA,encB,ca,cb):
    scores=np.zeros((6,3072)); model.eval()
    for start in range(0,len(encB['input_ids']),12):
        sl=slice(start,start+12); stored={};handles=[]
        for layer in range(6):
            def hook(mod,args,layer=layer):stored[layer]=args[0];args[0].retain_grad()
            handles.append(module_for(model,'units',layer).register_forward_pre_hook(hook))
        try:
            model.zero_grad(set_to_none=True)
            out=model(**batch_inputs(encB,sl));margin=out.logits[:,1]-out.logits[:,0]
            delta=torch.tensor(ca['margin'][sl]-cb['margin'][sl],device=DEVICE)
            (margin*delta).sum().backward()
            for layer in range(6):
                diff=(ca[f'units_{layer}'][sl]-cb[f'units_{layer}'][sl]).to(DEVICE)
                scores[layer]+=(stored[layer].grad[:,0]*diff).sum(0).detach().cpu().numpy()
        finally:
            for h in handles:h.remove()
            model.zero_grad(set_to_none=True)
    return scores

def energy(model,cache,kind,layer):
    x=cache[f'{kind}_{layer}'].numpy()
    w=module_for(model,kind,layer).weight.detach().float().cpu().numpy()
    if kind=='heads':
        return np.sqrt((x.reshape(len(x),12,64)**2).mean((0,2)))*np.sqrt((w.reshape(w.shape[0],12,64)**2).sum((0,2)))
    return np.sqrt((x*x).mean(0))*np.sqrt((w*w).sum(0))

def random_selections(model,ca,kind,selection):
    rng=np.random.default_rng(7701);sets=[]
    for draw in range(20):
        control={}
        for layer,chosen in selection.items():
            en=energy(model,ca,kind,int(layer));pool=list(range(len(en)));selected=[]
            for unit in chosen:
                near=sorted(pool,key=lambda j:abs(np.log(en[j]+1e-9)-np.log(en[unit]+1e-9)))[:4 if kind=='heads' else 128]
                j=int(rng.choice(near));selected.append(j);pool.remove(j)
            control[str(layer)]=selected
        sets.append(control)
    return sets
