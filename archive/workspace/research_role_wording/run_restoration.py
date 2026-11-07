"""Fixed layer sweep for query-versus-other clean-state restoration."""
from pathlib import Path
import argparse
from collections import Counter
import json
import time
import gc
import numpy as np
import torch
from safetensors.torch import load_file
from run_wording import HERE,OLD,P,OUT,BS,inputs,subset,check_lock,log
from prepare_data import read_json,read_lines,dump,dump_lines,sha
from training_runner import SpanModel,load_data,state_hash,window_candidates,aggregate_candidates,selected_links
from causal_runner import stable_seed
from cross_story_runner import canonical_url

RP=read_json(HERE/'restoration_protocol.json')
RDIR=HERE/'restoration'
CONDS=[f'{site}_L{l}' for l in RP['layers'] for site in ('query','other')]+[f'random_L2_{s}' for s in (103,211,307,401)]

def prepare():
    assert not (RDIR/'preparation.json').exists()
    check_lock()
    assert read_json(OUT/'verification.json')['status']=='PASS'
    files=[HERE/'restoration_protocol.json',Path(__file__),HERE/'run_wording.py',HERE/'preparation.json',OUT/'summary.json',OUT/'verification.json']
    dump(RDIR/'preparation.json',dict(created_epoch=time.time(),hashes={str(f.resolve()):sha(f) for f in files},conditions=CONDS,no_restoration_outputs=True))

def records(z,data,threshold):
    ag=aggregate_candidates(window_candidates(z,data),data['queries']);_,keep=selected_links(ag,data['queries'],threshold);out=[]
    for q,pr in zip(data['queries'],keep):
        gold=sorted(q['gold_spans']);pred=sorted([c['start_word'],c['end_word']] for c in pr)
        n=sum((Counter(map(tuple,gold))&Counter(map(tuple,pred))).values())
        out.append(dict(id=q['id'],source=canonical_url(q['source_url']),role=q['role'],gold=gold,pred=pred,correct=n,predicted=len(pred),gold_count=len(gold),exact=pred==gold))
    return out

@torch.inference_mode()
def run(seed):
    prep=check_lock();lock=read_json(RDIR/'preparation.json')
    for f,h in lock['hashes'].items(): assert sha(f)==h,f
    out=RDIR/f'seed_{seed}'
    assert not (out/'execution.json').exists()
    out.mkdir(parents=True,exist_ok=True)
    old=read_json(OUT/f'seed_{seed}'/'execution.json');cp=old['checkpoint'];th=old['threshold'];assert sha(cp['path'])==cp['sha256']
    model=SpanModel(read_json(OLD/'protocol.json')['models']['pretrained_path']).cuda().eval();model.load_state_dict(load_file(cp['path']));before=state_hash(model);assert before==cp['state_hash']
    dump(out/'execution.json',dict(started_epoch=time.time(),seed=seed,threshold=th,checkpoint=cp,preparation_sha256=sha(RDIR/'preparation.json'),conditions=CONDS,precision='FP32',training=False,test_inference=False))
    data=subset(load_data('dev'),P['aliases']);allz={c:[] for c in CONDS};checks=[];norms=[]
    def close(a,b,label):
        err=float((a-b).abs().max());assert err<1e-4,(label,err);checks.append(dict(label=label,error=err))
    for begin in range(0,len(data['rows']),BS):
        rr=list(range(begin,min(begin+BS,len(data['rows']))));xx=inputs(data,rr,'alias',prep['tokens']);cc=inputs(data,rr,'canonical',prep['tokens'])
        hc=model.encoder(**cc,output_hidden_states=True,return_dict=True);ha=model.encoder(**xx,output_hidden_states=True,return_dict=True)
        zc=model.span_head(hc.last_hidden_state);za=model.span_head(ha.last_hidden_state)
        def patch(layer,site,target):
            module=model.encoder.embeddings if layer==0 else model.encoder.transformer.layer[layer-1]
            def hook(m,args,output):
                h=output if isinstance(output,torch.Tensor) else output[0]
                if site=='whole':new=target.clone()
                elif site=='query':new=h.clone();new[:,3]=target[:,3]
                elif site=='other':new=target.clone();new[:,3]=h[:,3]
                else:raise ValueError(site)
                return new if isinstance(output,torch.Tensor) else (new,)+output[1:]
            h=module.register_forward_hook(hook)
            try:return model(**xx)
            finally:h.remove()
        for l in RP['layers']:
            clean=hc.hidden_states[l];alias=ha.hidden_states[l]
            close(patch(l,'whole',clean),zc,'whole_canonical')
            close(patch(l,'query',alias),za,'query_self')
            zq=patch(l,'query',clean);zo=patch(l,'other',clean)
            allz[f'query_L{l}'].append(zq.cpu().numpy());allz[f'other_L{l}'].append(zo.cpu().numpy())
            if l==0:close(zq,zc,'L0_query_canonical');close(zo,za,'L0_other_alias')
            if l==6:
                close(zq[:,:3],za[:,:3],'L6_query_cls');close(zq[:,4:],za[:,4:],'L6_query_context')
                close(zo[:,:3],zc[:,:3],'L6_other_cls');close(zo[:,4:],zc[:,4:],'L6_other_context')
        base=ha.hidden_states[2];delta=hc.hidden_states[2][:,3]-base[:,3];target_norm=delta.norm(dim=-1)
        for s in (103,211,307,401):
            val=base.clone();n=[]
            for j,r in enumerate(rr):
                rng=np.random.default_rng(stable_seed(data['rows'][r]['id'],s,'restoration'))
                direction=torch.as_tensor(rng.normal(size=768),dtype=torch.float32,device='cuda')
                val[j,3]+=direction/direction.norm()*target_norm[j]
                n.append(float((val[j,3]-base[j,3]).norm()))
            assert np.allclose(n,target_norm.cpu().numpy(),rtol=1e-5,atol=1e-5)
            allz[f'random_L2_{s}'].append(patch(2,'query',val).cpu().numpy());norms.append(dict(start=begin,random_seed=s,target_norm=target_norm.cpu().tolist(),actual_norm=n))
        close(model(**xx),za,'restore')
        if begin%(BS*25)==0:log(stage='restoration',seed=seed,done=begin+len(rr),total=len(data['rows']))
    for c in CONDS:
        z=np.concatenate(allz[c]);np.savez_compressed(out/f'{c}.npz',logits=z)
        rec=records(z,data,th);dump_lines(out/f'{c}.jsonl',rec)
        n=sum(r['predicted'] for r in rec);g=sum(r['gold_count'] for r in rec);hit=sum(r['correct'] for r in rec)
        log(stage='restoration_result',seed=seed,condition=c,f1=2*hit/(n+g))
    assert state_hash(model)==before
    dump(out/'sanity.json',dict(status='PASS',checks=len(checks),max_error=max(c['error'] for c in checks),norm_checks=norms))
    dump(out/'completion.json',dict(status='COMPLETE',completed_epoch=time.time(),unchanged_weights=True,model_state_hash=before,hashes={f.name:sha(f) for f in out.iterdir() if f.is_file()}))
    del model;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',action='store_true');args=ap.parse_args()
    if args.prepare:prepare()
    if args.run:
        for seed in P['seeds']:run(seed)
