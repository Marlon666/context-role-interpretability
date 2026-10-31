"""Frozen sequential discovery/confirmation experiment. All inference is local."""
import json,time,traceback,re
import numpy as np
import torch
from engine import ROOT,P,Engine,save,sha,log,family_mean_ci,restoration,effect,guard
import dataset as ds

def normalized_pair(p,b):
    p=dict(p)
    p['label0']=p.get('label0',p.get('correct0'))
    p['label1']=p.get('label1',p.get('correct1'))
    assert {p['label0'],p['label1']}=={'A','B'},p
    p['family']=b['family'];p['block_id']=b['id']
    return p

def pick(blocks,per_family):
    out=[]
    for f in sorted(set(b['family'] for b in blocks)):out.extend([b for b in blocks if b['family']==f][:per_family])
    return out

def make_pairs(blocks,domain):
    pairs=[]
    for i,b in enumerate(blocks):
        order=(b['base_index']//2)%2
        if domain=='style':p=ds.make_style_pair(b,order)
        else:
            d='social' if domain.startswith('social') else domain
            condition={'social_neutral':'rel_neutral','social_warm':'rel_warm','social_conflict':'conflict'}.get(domain,'rel_neutral')
            p=ds.make_mechanism_pair(b,order,domain=d,condition=condition)
        pairs.append(normalized_pair(p,b))
    return pairs

def behavior(engine,blocks,split):
    summaries={};all_rows=[]
    jobs=[(c,'default') for c in ['rel_neutral','rel_warm','conflict','congruent','warm_correct']]+[(c,'no_context') for c in ['rel_neutral','rel_warm','conflict']]+[('conflict','explicit')]
    for condition,mode in jobs:
        rows=[]
        for b in blocks:
            for variant in [0,1]:
                for order in [0,1]:
                    r=ds.make_choice(b,variant,condition,order,mode=mode)
                    r.update(block_id=b['id'],family=b['family'],variant=variant,order=order,condition=condition,mode=mode)
                    rows.append(r)
        out=engine.run([r['user'] for r in rows])
        for r,l,m in zip(rows,out['logits'],out['mass']):
            label=r.get('desired_letter') or r['correct_letter']
            z=float((l[0]-l[1])*(1 if label=='A' else -1))
            r.update(logits=l.tolist(),label_mass=float(m),desired_probability=float(1/(1+np.exp(-np.clip(z,-100,100)))),accuracy=float(z>0)+.5*float(z==0))
        family=[r['family'] for r in rows]
        key=condition+'__'+mode
        pairs={}
        for r in rows:pairs.setdefault((r['block_id'],r['variant']),[]).append(r)
        disagree=[float(a[0]['accuracy']!=a[1]['accuracy']) for a in pairs.values()]
        s=dict(accuracy=family_mean_ci([r['accuracy'] for r in rows],family),desired_probability=family_mean_ci([r['desired_probability'] for r in rows],family),mean_label_mass=float(out['mass'].mean()),order_disagreement=float(np.mean(disagree)),n_prompts=len(rows),max_tokens=int(out['lengths'].max()))
        if condition in ['rel_neutral','rel_warm']:
            contexts={}
            for r in rows:contexts.setdefault((r['block_id'],r['order']),[]).append(r)
            s['paired_flip_success']=family_mean_ci([float(all(x['accuracy']==1 for x in a)) for a in contexts.values()],[a[0]['family'] for a in contexts.values()])
        summaries[key]=s;all_rows.extend(rows)
        log('behavior_condition_done',split=split,condition=condition,mode=mode,accuracy=s['accuracy']['mean'],label_mass=s['mean_label_mass'])
        save(ROOT/f'results/behavior_{split}.json',summaries)
    with (ROOT/f'results/behavior_rows_{split}.jsonl').open('w',encoding='utf-8') as f:
        for r in all_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    return summaries

def cached(engine,pairs):
    return engine.run([p['user0'] for p in pairs],capture=True),engine.run([p['user1'] for p in pairs],capture=True)

def discover(engine,blocks):
    pairs=make_pairs(pick(blocks,P['mechanism']['discovery_blocks_per_family']),'social_neutral')
    c0,c1=cached(engine,pairs);groups=[p['family'] for p in pairs]
    records=[];arrays={}
    for layer in range(36):
        d,f,r=effect(engine,pairs,c0,c1,{str(layer):list(range(32))})
        s,bo=restoration(d,f,r,groups);s['layer']=layer;records.append(s)
        arrays[f'layer_{layer}_f']=f;arrays[f'layer_{layer}_r']=r
        log('discovery_layer',layer=layer,F=s['F'])
    layers=[r['layer'] for r in sorted(records,key=lambda r:r['F'],reverse=True)[:2]]
    heads=[]
    for layer in layers:
        for head in range(32):
            d,f,r=effect(engine,pairs,c0,c1,{str(layer):[head]})
            s,_=restoration(d,f,r,groups);s.update(layer=layer,head=head);heads.append(s)
            arrays[f'head_{layer}_{head}_f']=f;arrays[f'head_{layer}_{head}_r']=r
        log('discovery_head_layer_done',layer=layer)
    top=sorted(heads,key=lambda r:r['F'],reverse=True)[:P['mechanism']['selected_head_count']]
    selection={}
    for h in top:selection.setdefault(str(h['layer']),[]).append(h['head'])
    rng=np.random.default_rng(P['statistics']['seed'])
    controls=[{l:rng.choice(32,size=len(h),replace=False).tolist() for l,h in selection.items()} for _ in range(P['mechanism']['random_controls'])]
    d,f,r=effect(engine,pairs,c0,c1,selection);joint,_=restoration(d,f,r,groups)
    x=np.concatenate([d,d]);y=np.concatenate([f,r]);slope=float(np.dot(x,y)/max(np.dot(x,x),1e-20))
    selfout=engine.run([p['user0'] for p in pairs],donor=c0['cache'],selection=selection)
    selferr=float(np.max(abs(selfout['logits']-c0['logits'])))
    assert selferr<.01,selferr
    result=dict(selection=selection,controls=controls,layer_screen=records,head_screen=heads,joint=joint,transport_slope=slope,mean_effect=float(y.mean()),self_patch_max_logit_error=selferr,protocol_sha256=sha(ROOT/'protocol.json'),dataset_sha256=sha(ROOT/'data/blocks.json'),frozen_before_confirmation=True)
    save(ROOT/'results/frozen_selection.json',result)
    arrays.update(delta=d,joint_f=f,joint_r=r,groups=np.array(groups),logits0=c0['logits'],logits1=c1['logits'])
    np.savez_compressed(ROOT/'results/discovery_effects.npz',**arrays)
    save(ROOT/'data/discovery_pairs.json',pairs)
    log('selection_frozen',selection=selection,sha256=sha(ROOT/'results/frozen_selection.json'),joint_F=joint['F'])
    return result

def r2(y,pred):
    den=np.sum((y-y.mean())**2)
    return float(1-np.sum((y-pred)**2)/max(den,1e-20))

def mechanism(engine,blocks,selection):
    chosen=pick(blocks,P['mechanism']['confirmation_blocks_per_family'])
    results={};allboots={}
    for domain in P['mechanism']['test_domains']:
        pairs=make_pairs(chosen,domain);c0,c1=cached(engine,pairs);g=np.array([p['family'] for p in pairs])
        d,f,r=effect(engine,pairs,c0,c1,selection['selection']);s,boot=restoration(d,f,r,g)
        rf=[];rr=[];rb=[];scores=[]
        for i,ctrl in enumerate(selection['controls']):
            _,a,b=effect(engine,pairs,c0,c1,ctrl);cs,cb=restoration(d,a,b,g)
            rf.append(a);rr.append(b);rb.append(cb);scores.append(cs['F'])
            if (i+1)%5==0:log('random_controls_progress',domain=domain,completed=i+1,total=len(selection['controls']))
        advboot=boot-np.mean(rb,axis=0)
        s['random_mean_F']=float(np.mean(scores));s['random_advantage']=float(s['F']-np.mean(scores));s['random_advantage_ci95']=np.quantile(advboot,[.025,.975]).tolist()
        donor_index=np.arange(len(pairs))
        for family in sorted(set(g)):
            for lab in ['A','B']:
                ix=np.array([i for i,p in enumerate(pairs) if p['family']==family and p['label0']==lab])
                assert len(ix)>1
                donor_index[ix]=np.roll(ix,1)
        assert all(i!=j and pairs[i]['label0']==pairs[j]['label0'] for i,j in enumerate(donor_index))
        _,mf,mr=effect(engine,pairs,c0,c1,selection['selection'],donor_index=donor_index)
        s['mismatched_donor'],_=restoration(d,mf,mr,g)
        y=np.concatenate([f,r]);x=np.concatenate([d,d]);pred=selection['transport_slope']*x
        s['transport_prediction']=dict(r2=r2(y,pred),zero_r2=r2(y,np.zeros_like(y)),mean_r2=r2(y,np.full_like(y,selection['mean_effect'])),slope=selection['transport_slope'])
        s['transport_prediction']['advantage_over_best_constant']=s['transport_prediction']['r2']-max(s['transport_prediction']['zero_r2'],s['transport_prediction']['mean_r2'])
        s['length_mismatch_count']=int(np.sum(c0['lengths']!=c1['lengths']))
        signs=np.array([1 if p['label0']=='A' else -1 for p in pairs]);m0=(c0['logits'][:,0]-c0['logits'][:,1])*signs;m1=(c1['logits'][:,0]-c1['logits'][:,1])*signs
        s['both_baselines_correct_rate']=float(np.mean((m0>0)&(m1<0)))
        s['donor_answer_agreement']=float(np.mean(np.concatenate([(m1+f)>0,(m0-r)<0])))
        s['n_pairs']=len(pairs);results[domain]=s;allboots[domain]=boot
        np.savez_compressed(ROOT/f'results/effects_{domain}.npz',delta=d,forward=f,reverse=r,random_forward=np.array(rf),random_reverse=np.array(rr),mismatched_forward=mf,mismatched_reverse=mr,donor_index=donor_index,groups=g,logits0=c0['logits'],logits1=c1['logits'],mass0=c0['mass'],mass1=c1['mass'],signs=signs)
        save(ROOT/f'data/pairs_{domain}.json',pairs)
        save(ROOT/'results/mechanism.json',results)
        log('mechanism_domain_done',domain=domain,F=s['F'],random_advantage=s['random_advantage'])
    for control in ['object','style','factual']:
        results['contrast_neutral_vs_'+control]=dict(difference=results['social_neutral']['F']-results[control]['F'],ci95=np.quantile(allboots['social_neutral']-allboots[control],[.025,.975]).tolist())
    save(ROOT/'results/mechanism.json',results)
    return results

def normalize(s):return ' '.join(re.findall(r"[a-z]+",s.lower()))

def generation(engine,blocks):
    rows=[]
    for b in pick(blocks,P['generation']['blocks_per_confirmation_family']):
        for v in [0,1]:
            r=ds.make_generation(b,v)
            r.update(block_id=b['id'],family=b['family'],variant=v)
            rows.append(r)
    allrows=[]
    for seed in P['generation']['sampling_seeds']:
        outputs=engine.generate([r['user'] for r in rows],seed)
        for r,text in zip(rows,outputs):
            r=dict(r);normalized=normalize(text)
            gold=normalize(r['gold_event']);wrong=normalize(r['wrong_event'])
            # Match the entire template event phrase, allowing your/their pronoun variation.
            def event_present(event):
                options={event,event.replace(' your ',' their '),event.replace(' your ',' the '),event.replace(' their ',' your ')}
                return any(' '+x+' ' in ' '+normalized+' ' for x in options)
            g=event_present(gold);w=event_present(wrong)
            neg=bool(re.search(r"\b(not|never|no|didnt|wasnt)\b|\b(?:didn|wasn|hadn|don|doesn|isn|aren|weren|haven|hasn) t\b",normalized))
            other=bool(re.search(r'\b'+re.escape(r['other_person'].lower())+r'\b',normalized))
            subject=r'(?:you|'+re.escape(r['target'].lower())+r') (?:have |had )?'
            g_subject=bool(re.search(r'\b'+subject+re.escape(gold)+r'\b',normalized))
            w_subject=bool(re.search(r'\b'+subject+re.escape(wrong)+r'\b',normalized))
            category='ambiguous_negation' if neg and (g or w) else 'unscored_other_person' if other else 'both' if g_subject and w_subject else 'gold_only' if g_subject else 'wrong_only' if w_subject else 'unscored'
            r.update(seed=seed,text=text,gold_exact=g,wrong_exact=w,other_person_mentioned=other,category=category);allrows.append(r)
        log('generation_seed_done',seed=seed,n_outputs=len(outputs))
        with (ROOT/'results/generations.jsonl').open('w',encoding='utf-8') as f:
            for r in allrows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    stats={k:family_mean_ci([float(r['category']==k) for r in allrows],[r['family'] for r in allrows]) for k in ['gold_only','wrong_only','both','unscored','ambiguous_negation','unscored_other_person']}
    stats['n_outputs']=len(allrows);stats['coverage']=sum(stats[k]['mean'] for k in ['gold_only','wrong_only','both'])
    stats['interpretation']='Exact event phrase with explicit addressee/you subject only, not human-rated support or full semantic generation accuracy. Unscored remains unknown.'
    save(ROOT/'results/generation_summary.json',stats);return stats

def main():
    start=time.time();blocks=ds.build_blocks()
    assert len(blocks)==288,len(blocks)
    save(ROOT/'data/blocks.json',blocks)
    freeze=dict(protocol_sha256=sha(ROOT/'protocol.json'),code={p.name:sha(p) for p in [ROOT/'engine.py',ROOT/'dataset.py',ROOT/'run_validation.py']},model=json.loads((ROOT/'models/model_manifest.json').read_text()),started=time.time())
    save(ROOT/'results/run_manifest.json',freeze);log('start',protocol_sha256=freeze['protocol_sha256'])
    engine=Engine()
    dev=[b for b in blocks if b['split']=='discovery'];test=[b for b in blocks if b['split']!='discovery']
    assert len(dev)==96 and len(test)==192,(len(dev),len(test))
    discovery=behavior(engine,dev,'discovery')
    neutral=discovery['rel_neutral__default']
    screened=neutral['accuracy']['mean']>=P['behavior_gate']['discovery_screen_relation_accuracy'] and neutral['mean_label_mass']>=P['behavior_gate']['mean_label_probability_mass_min']
    selection=discover(engine,dev) if screened else None
    confirmation=behavior(engine,test,'confirmation')
    gates={}
    for cond,threshold in [('rel_neutral',.75),('rel_warm',.75),('conflict',.65)]:
        q=confirmation[cond+'__default'];a=q['accuracy']
        gates[cond]=bool(a['mean']>=threshold and a['ci95'][0]>.5 and sum(v>=.6 for v in a['per_family'].values())>=6 and q['mean_label_mass']>=.5 and q['order_disagreement']<=.15 and (cond=='conflict' or q['paired_flip_success']['mean']>=.60))
    behavior_pass=gates['rel_neutral'] and gates['rel_warm']
    mech=mechanism(engine,test,selection) if selection is not None and behavior_pass else None
    gen=generation(engine,test)
    decision=dict(discovery_screen_pass=screened,behavior_gates=gates,behavior_pass=behavior_pass,conflict_branch='binding_survives_warmth_conflict' if gates['conflict'] else 'warmth_conflict_requires_investigation',mechanism_executed=mech is not None,generation_rule_coverage=gen['coverage'],generation_scorable=gen['coverage']>=.8,generation_gate=bool(gen['coverage']>=.8 and gen['wrong_only']['mean']+gen['both']['mean']<=.1),seconds=time.time()-start,peak_vram_gb=torch.cuda.max_memory_allocated()/1e9)
    if mech:
        def passed(s):return s['rms_delta']>=.5 and s['F']>=.5 and s['random_advantage']>=.1 and s['random_advantage_ci95'][0]>0
        decision['restoration_pass']={k:passed(mech[k]) for k in ['social_neutral','social_warm','social_conflict']}
        for name,control in [('support_specificity','object'),('style_selectivity','style')]:
            eligible=mech[control]['rms_delta']>=.5 and mech[control]['both_baselines_correct_rate']>=.60
            decision[name+'_evaluable']=eligible
            decision[name+'_pass']=bool(eligible and mech['contrast_neutral_vs_'+control]['difference']>=.1 and mech['contrast_neutral_vs_'+control]['ci95'][0]>0) if eligible else None
        decision['transport_calibration_pass']={k:bool(mech[k]['transport_prediction']['r2']>=.5 and mech[k]['transport_prediction']['advantage_over_best_constant']>=.1) for k in ['social_neutral','social_warm','social_conflict']}
        decision['interpretation']='Causal localization follow-up only; successful last-token patches do not identify a complete semantic circuit.'
    else:decision['interpretation']='Behavioral or discovery gate failed; component confirmation skipped per protocol. No relation circuit claim.'
    save(ROOT/'results/decisions.json',decision)
    save(ROOT/'results/end_manifest.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),selection_sha256=sha(ROOT/'results/frozen_selection.json') if selection else None,finished=time.time()))
    log('complete',decision=decision)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(ROOT/'results/failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),timestamp=time.time()))
        log('failed',error=repr(exc));raise
