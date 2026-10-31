import json,time,hashlib,traceback
import numpy as np
import torch
from engine import ROOT,Engine,save,sha,log,restoration,family_mean_ci
import attribution_dataset as ds
AP=json.loads((ROOT/'attribution_protocol.json').read_text())
OUT=ROOT/'attribution_results';OUT.mkdir(exist_ok=True)
BEGIN=time.time()

def guard():
    if time.time()-BEGIN>AP['runtime_cap_seconds']:raise TimeoutError('One-hour follow-up cap reached')

def case(b,o,s,order,warm=False,reverse=False,domain='support'):
    c=ds.make_case(b,o,s,order,warm=warm,reverse_sentences=reverse)
    if domain=='factual':
        old=f"Which reply is more appropriate for {b['target']}?"
        assert old in c['user']
        c['user']=c['user'].replace(old,f"Which statement accurately describes what happened to {b['target']}?")
    c.update(owner=o,reporter=s,order=order,warm=warm,reverse=reverse,domain=domain,family=b['family'],block_id=b['id'])
    return c

class SiteEngine(Engine):
    def site_encode(self,cases):
        texts=[self.text(c['user']) for c in cases]
        enc=self.tok(texts,add_special_tokens=False,padding=True,return_offsets_mapping=True,return_tensors='pt')
        offsets=enc.pop('offset_mapping').numpy();positions=[]
        for i,c in enumerate(cases):
            base=texts[i].index(c['user']);row=[]
            for span in c['owner_spans']+c['speaker_spans']:
                a,b=base+span[0],base+span[1]
                hits=np.flatnonzero((offsets[i,:,0]<b)&(offsets[i,:,1]>a))
                assert len(hits)==1,dict(name=c['user'][span[0]:span[1]],hits=hits.tolist())
                row.append(int(hits[0]))
            end=base+c['context_end_char'];hits=np.flatnonzero((offsets[i,:,0]<end)&(offsets[i,:,1]>=end))
            assert len(hits)==1
            row.extend([int(hits[0]),len(enc['input_ids'][i])-1])
            start=base+c['context_start_char'];allowed=np.flatnonzero((offsets[i,:,0]>=start)&(offsets[i,:,1]<=end)&(offsets[i,:,1]>offsets[i,:,0]))
            allowed=np.array([x for x in allowed if x not in row])
            rng=np.random.default_rng(int(hashlib.sha256(c['block_id'].encode()).hexdigest()[:8],16))
            row.extend(rng.choice(allowed,size=10,replace=False).tolist());positions.append(row)
        return enc,torch.tensor(positions)

    @torch.inference_mode()
    def site_run(self,cases,capture_layers=(),patch=None,donor=None):
        enc,pos=self.site_encode(cases);outs=[];caches={str(l):[] for l in capture_layers}
        for st in range(0,len(cases),self.batch):
            guard();ed=min(st+self.batch,len(cases));inp={k:v[st:ed].to('cuda') for k,v in enc.items()}
            inp['position_ids']=(inp['attention_mask'].cumsum(-1)-1).clamp_min(0)
            p=pos[st:ed].to('cuda');rows=torch.arange(ed-st,device='cuda')[:,None]
            handles=[]
            def hook_for(l):
                def hook(module,args,out):
                    assert isinstance(out,torch.Tensor)
                    if l in capture_layers:caches[str(l)].append(out[rows,p].detach().cpu().clone())
                    if patch and l==patch[0]:
                        slots=patch[1];y=out.clone();y[rows,p[:,slots]]=donor[str(l)][st:ed,slots].to('cuda');return y
                return hook
            for l in set(capture_layers)|({patch[0]} if patch else set()):handles.append(self.layers[l].register_forward_hook(hook_for(l)))
            try:
                hidden=self.model.model(**inp,use_cache=False).last_hidden_state[:,-1]
                outs.append(self.model.lm_head(hidden)[:,self.label_ids].float().cpu().numpy())
            finally:
                for h in handles:h.remove()
        return dict(logits=np.concatenate(outs),cache={l:torch.cat(v) for l,v in caches.items()},positions=pos.numpy(),lengths=enc['attention_mask'].sum(-1).numpy())

def behavior(engine,blocks,split):
    result={};allrows=[]
    for domain,warm in [('support',False),('support',True),('factual',False)]:
        rows=[case(b,o,s,a,warm,reverse,domain) for b in blocks for o in [0,1] for s in [0,1] for a in [0,1] for reverse in [False,True]]
        out=engine.run([c['user'] for c in rows])
        for c,l in zip(rows,out['logits']):
            sign=1 if c['correct_letter']=='A' else -1;d=float((l[0]-l[1])*sign)
            c.update(logits=l.tolist(),accuracy=float(d>0)+.5*float(d==0),pred='A' if l[0]>l[1] else 'B' if l[1]>l[0] else 'tie')
        selfrows=[c for c in rows if c['owner']==c['reporter']];crossrows=[c for c in rows if c['owner']!=c['reporter']]
        stats={name:family_mean_ci([r['accuracy'] for r in subset],[r['family'] for r in subset]) for name,subset in [('self',selfrows),('cross',crossrows)]}
        fams=sorted(set(c['family'] for c in rows));drops=[stats['self']['per_family'][str(f)]-stats['cross']['per_family'][str(f)] for f in fams]
        stats['self_minus_cross']=family_mean_ci(drops,fams)
        paired={}
        for c in rows:paired.setdefault((c['block_id'],c['owner'],c['order'],c['reverse']),[]).append(c)
        stats['reporter_only_answer_flip']=family_mean_ci([float(p[0]['pred']!=p[1]['pred']) for p in paired.values()],[p[0]['family'] for p in paired.values()])
        stats['mean_label_mass']=float(out['mass'].mean())
        # Factorial logit effects aligned to the answer for owner=0.
        cells={}
        for c in rows:cells.setdefault((c['block_id'],c['order'],c['reverse']),{})[(c['owner'],c['reporter'])]=c
        own=[];rep=[];fg=[]
        for cell in cells.values():
            z=cell[(0,0)];sign=1 if z['correct_letter']=='A' else -1
            m={k:(v['logits'][0]-v['logits'][1])*sign for k,v in cell.items()}
            own.append(((m[(0,0)]-m[(1,0)])+(m[(0,1)]-m[(1,1)]))/2)
            rep.append(((m[(0,0)]-m[(0,1)])+(m[(1,0)]-m[(1,1)]))/2);fg.append(z['family'])
        stats['owner_logit_effect']=family_mean_ci(own,fg);stats['reporter_logit_effect']=family_mean_ci(rep,fg)
        key=domain+('_warm' if warm else '_neutral');result[key]=stats;allrows.extend(rows)
        log('attribution_behavior',split=split,condition=key,self_accuracy=stats['self']['mean'],cross_accuracy=stats['cross']['mean'])
        save(OUT/f'behavior_{split}.json',result)
    with (OUT/f'rows_{split}.jsonl').open('w',encoding='utf-8') as f:
        for r in allrows:f.write(json.dumps(r)+'\n')
    return result

def pick(blocks,n):return [b for f in sorted(set(b['family'] for b in blocks)) for b in blocks if b['family']==f and b['base_index']<n]

def pairs_for(blocks,variable):
    pairs=[]
    for b in blocks:
        order=(b['base_index']//2)%2;reverse=bool((b['base_index']//4)%2)
        label0=case(b,0,0,order,reverse=reverse)['correct_letter']
        for fixed in [0,1]:
            c0=case(b,0,fixed,order,reverse=reverse) if variable=='owner' else case(b,fixed,0,order,reverse=reverse)
            c1=case(b,1,fixed,order,reverse=reverse) if variable=='owner' else case(b,fixed,1,order,reverse=reverse)
            pairs.append(dict(c0=c0,c1=c1,label0=label0,family=b['family'],block_id=b['id'],variable=variable,fixed=fixed))
    return pairs

def capture(engine,pairs,layers):
    a=engine.site_run([p['c0'] for p in pairs],capture_layers=layers);b=engine.site_run([p['c1'] for p in pairs],capture_layers=layers)
    assert np.array_equal(a['positions'],b['positions'])
    assert np.array_equal(a['lengths'],b['lengths'])
    return a,b

def effects(engine,pairs,a,b,layer,slots):
    sign=np.array([1 if p['label0']=='A' else -1 for p in pairs])
    m0=(a['logits'][:,0]-a['logits'][:,1])*sign;m1=(b['logits'][:,0]-b['logits'][:,1])*sign
    f=engine.site_run([p['c1'] for p in pairs],patch=(layer,slots),donor=a['cache'])['logits']
    r=engine.site_run([p['c0'] for p in pairs],patch=(layer,slots),donor=b['cache'])['logits']
    return m0-m1,(f[:,0]-f[:,1])*sign-m1,m0-(r[:,0]-r[:,1])*sign

def main():
    blocks=ds.build_blocks();save(OUT/'blocks.json',blocks)
    save(OUT/'manifest.json',dict(started=time.time(),protocol_sha256=sha(ROOT/'attribution_protocol.json'),dataset_sha256=sha(ROOT/'attribution_dataset.py'),code_sha256=sha(ROOT/'run_attribution.py'),phase1_protocol_sha256=sha(ROOT/'protocol.json')))
    engine=SiteEngine();dev=[b for b in blocks if b['split']=='discovery'];test=[b for b in blocks if b['split']=='confirmation']
    # Audit all named spans before interpreting a single follow-up output.
    all_cases=[case(b,o,s,(b['base_index']//2)%2,reverse=bool((b['base_index']//4)%2)) for b in blocks for o in [0,1] for s in [0,1]]
    for st in range(0,len(all_cases),32):engine.site_encode(all_cases[st:st+32])
    save(OUT/'token_audit.json',dict(status='PASS',n_cases=len(all_cases),one_token_per_name_slot=True,span_method='fast-tokenizer character offsets'))
    behavior(engine,dev,'discovery')
    devpairs=pairs_for(pick(dev,8),'owner');layers=AP['mechanism']['candidate_layers_zero_indexed'];a,b=capture(engine,devpairs,layers)
    sites={'experiencer_name_tokens':[0,1],'reporter_name_tokens':[2,3],'context_end_token':[4]};rows=[];arrays={}
    for l in layers:
        for name,slots in sites.items():
            d,f,r=effects(engine,devpairs,a,b,l,slots);s,boot=restoration(d,f,r,[p['family'] for p in devpairs]);s.update(layer=l,site=name);rows.append(s)
            arrays[f'{l}_{name}_f']=f;arrays[f'{l}_{name}_r']=r
        log('attribution_discovery_layer',layer=l)
    best=max(rows,key=lambda r:r['F']);sel=dict(layer=best['layer'],site=best['site'],slots=sites[best['site']],screen=rows,protocol_sha256=sha(ROOT/'attribution_protocol.json'),frozen_before_confirmation=True)
    save(OUT/'frozen_selection.json',sel);arrays['delta']=d;arrays['groups']=np.array([p['family'] for p in devpairs]);np.savez_compressed(OUT/'discovery_effects.npz',**arrays)
    conf=behavior(engine,test,'confirmation')
    mechanisms={}
    for variable in ['owner','reporter']:
        pairs=pairs_for(pick(test,12),variable);a,b=capture(engine,pairs,[sel['layer']]);g=[p['family'] for p in pairs]
        d,f,r=effects(engine,pairs,a,b,sel['layer'],sel['slots']);s,boot=restoration(d,f,r,g)
        arrays=dict(delta=d,forward=f,reverse=r,groups=np.array(g),logits0=a['logits'],logits1=b['logits']);random_f=[];random_r=[];random_scores=[];random_boot=[]
        for j in range(5):
            slots=[6+2*j,7+2*j][:len(sel['slots'])]
            _,rf,rr=effects(engine,pairs,a,b,sel['layer'],slots);rs,rb=restoration(d,rf,rr,g)
            random_f.append(rf);random_r.append(rr);random_scores.append(rs['F']);random_boot.append(rb)
        s['random_mean_F']=float(np.mean(random_scores));s['random_advantage']=s['F']-s['random_mean_F'];s['random_advantage_ci95']=np.quantile(boot-np.mean(random_boot,axis=0),[.025,.975]).tolist()
        for site,slots in {**sites,'final_prompt_token':[5]}.items():
            _,cf,cr=effects(engine,pairs,a,b,sel['layer'],slots);cs,_=restoration(d,cf,cr,g);s['site_control_'+site]=cs
            arrays[site+'_f']=cf;arrays[site+'_r']=cr
        selfout=engine.site_run([p['c0'] for p in pairs],patch=(sel['layer'],sel['slots']),donor=a['cache'])['logits']
        s['self_patch_max_error']=float(abs(selfout-a['logits']).max());assert s['self_patch_max_error']<.01
        s['signal_evaluable']=s['rms_delta']>=.5
        mechanisms[variable]=s;arrays['random_forward']=np.array(random_f);arrays['random_reverse']=np.array(random_r)
        np.savez_compressed(OUT/f'effects_{variable}.npz',**arrays);save(OUT/f'pairs_{variable}.json',pairs)
        log('attribution_mechanism_done',variable=variable,F=s['F'],random_advantage=s['random_advantage'])
    save(OUT/'mechanism.json',mechanisms)
    leads={}
    for k,s in conf.items():
        leads[k]=bool(s['self']['mean']>=.85 and s['self_minus_cross']['mean']>=.15 and s['self_minus_cross']['ci95'][0]>0 and sum(v>0 for v in s['self_minus_cross']['per_family'].values())>=3 and s['reporter_only_answer_flip']['mean']>=.15)
    q=mechanisms['owner'];decision=dict(reporter_confusion_lead=leads,upstream_owner_gate=bool(q['signal_evaluable'] and q['F']>=.30 and q['random_advantage']>=.10 and q['random_advantage_ci95'][0]>0),selected_site=sel['site'],selected_layer=sel['layer'],seconds=time.time()-BEGIN,interpretation='Post-phase-one exploration; four heldout grammar families; full residual interventions do not isolate a semantic variable.')
    save(OUT/'decisions.json',decision);log('attribution_complete',decision=decision)

if __name__=='__main__':
    try:main()
    except Exception as e:
        save(OUT/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
