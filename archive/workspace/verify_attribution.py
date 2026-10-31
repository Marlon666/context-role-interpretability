"""Independent CPU verification of saved phase-two attribution results.

Only NumPy and standard-library imports. Does not import or run model code.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,re,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'attribution_results'
CHECKS=[]
FAILURES=[]

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(name,ok,detail=None):
    item={'name':name,'pass':bool(ok)}
    if detail is not None:item['detail']=detail
    CHECKS.append(item)
    if not ok:FAILURES.append(item)
def close(name,a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    ok=a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    check(name,ok and np.allclose(a,b,atol=1e-7,rtol=1e-7),{'max_error':float(np.max(abs(a-b))) if ok and a.size else None})

P=read(ROOT/'attribution_protocol.json')
SEED=P['statistics']['seed']
REPS=P['statistics']['bootstrap_replicates']
def grouped(v,g):
    v,g=np.asarray(v,float),np.asarray(g)
    labels=sorted(set(g.tolist()))
    return labels,np.array([sum(v[g==k])/sum(g==k) for k in labels])
def draws(n):return np.random.default_rng(SEED).integers(n,size=(REPS,n))
def meanstat(v,g):
    keys,means=grouped(v,g);boot=means[draws(len(keys))].mean(axis=1)
    return {'mean':float(means.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'per_family':{str(k):float(x) for k,x in zip(keys,means)},'n_families':len(keys),'n_observations':len(v)}
def checkmean(name,s,v,g):
    t=meanstat(v,g)
    for k in ['mean','ci95','n_families','n_observations']:close(name+'.'+k,s[k],t[k])
    for k,x in t['per_family'].items():close(name+'.family.'+k,s['per_family'][k],x)
    return t
def restore(d,f,r,g):
    d,f,r=[np.asarray(x,float) for x in (d,f,r)]
    keys,D=grouped(d*d,g);_,E=grouped(((f-d)**2+(r-d)**2)/2,g)
    ix=draws(len(keys));boot=1-E[ix].mean(1)/np.maximum(D[ix].mean(1),1e-20)
    result={'F':float(1-E.mean()/max(D.mean(),1e-20)),'F_forward':float(1-np.mean((d-f)**2)/max(np.mean(d*d),1e-20)),'F_reverse':float(1-np.mean((d-r)**2)/max(np.mean(d*d),1e-20)),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'rms_delta':float(np.sqrt(np.mean(d*d))),'mean_absolute_effect':float(np.mean((abs(f)+abs(r))/2)),'per_family':{str(k):float(1-e/max(a,1e-20)) for k,a,e in zip(keys,D,E)}}
    return result,boot
def checkrestore(name,s,d,f,r,g):
    t,boot=restore(d,f,r,g)
    for k in ['F','F_forward','F_reverse','ci95','rms_delta','mean_absolute_effect']:
        if k in s:close(name+'.'+k,s[k],t[k])
    for k,x in t['per_family'].items():close(name+'.family.'+k,s['per_family'][k],x)
    return t,boot

def casecheck(c,name):
    owner_names=c['names'] if c['owner']==0 else c['names'][::-1]
    reporter_names=c['names'] if c['reporter']==0 else c['names'][::-1]
    oi=owner_names.index(c['target'])+1;si=reporter_names.index(c['target'])+1
    order=[1,2] if c['order']==0 else [2,1]
    check(name+'.owner_label',c['correct_letter']=='AB'[order.index(oi)])
    check(name+'.reporter_label',c['speaker_letter']=='AB'[order.index(si)])
    check(name+'.context_span',c['user'][c['context_start_char']:c['context_end_char']]==c['context'])
    for role,names in [('owner',owner_names),('speaker',reporter_names)]:
        for i,(span,n) in enumerate(zip(c[role+'_spans'],names)):
            check(name+f'.{role}_span_{i}',c['user'][span[0]:span[1]]==n)
    check(name+'.owner_reporter_slots_disjoint',len(set(map(tuple,c['owner_spans']+c['speaker_spans'])))==4)

def main():
    required=['manifest.json','decisions.json','frozen_selection.json','behavior_confirmation.json','mechanism.json']
    missing=[p for p in required if not (OUT/p).exists()]
    if missing:return {'status':'PENDING','checks':0,'missing':missing}
    man=read(OUT/'manifest.json');sel=read(OUT/'frozen_selection.json');dec=read(OUT/'decisions.json')
    for field,path in [('protocol_sha256','attribution_protocol.json'),('dataset_sha256','attribution_dataset.py'),('code_sha256','run_attribution.py'),('phase1_protocol_sha256','protocol.json')]:
        check('frozen.'+field,man[field]==sha(ROOT/path))
    check('selection.protocol',sel['protocol_sha256']==sha(ROOT/'attribution_protocol.json'))
    check('selection.freeze_flag',sel['frozen_before_confirmation'])
    events=lines(ROOT/'logs/events.jsonl')
    conf_times=[x['timestamp'] for x in events if x.get('event')=='attribution_behavior' and x.get('split')=='confirmation']
    check('selection.file_before_confirmation_log',bool(conf_times and (OUT/'frozen_selection.json').stat().st_mtime<=min(conf_times)))
    blocks=read(OUT/'blocks.json');by_id={b['id']:b for b in blocks}
    check('dataset.count',len(blocks)==144 and len(by_id)==144)
    token_audit=read(OUT/'token_audit.json')
    check('tokens.audit_pass',token_audit['status']=='PASS' and token_audit['one_token_per_name_slot'])
    check('tokens.mechanism_factorial_coverage',token_audit['n_cases']==len(blocks)*4)
    repair_path=OUT/'tokenizer_name_repair_audit.json'
    if repair_path.exists():
        repair=read(repair_path)
        check('repair.status',repair['status']=='PASS' and repair['model_loaded'] is False and repair['gpu_run'] is False)
        check('repair.dataset_code_hash',repair['dataset_code_sha256']==sha(ROOT/'attribution_dataset.py'))
        check('repair.protocol_hash',repair['protocol_sha256']==sha(ROOT/'attribution_protocol.json'))
        canonical=hashlib.sha256(json.dumps(blocks,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
        check('repair.canonical_dataset_hash',repair['dataset_self_check']['dataset_sha256']==canonical)
        check('repair.full_factorial_tokenizer_coverage',repair['exact_runner_preflight_cases']==576 and repair['full_support_factorial_cases']==4608 and repair['equal_length_four_cell_groups']==1152)
        check('repair.single_token_names',all(len(v['bare'])==len(v['leading_space'])==1 and v['all_six_template_probe_pass'] for v in repair['name_token_ids'].values()))
        archive=OUT/'preflight_failed';am=read(archive/'archive_manifest.json')
        for entry in am['files']:
            check('repair.archive.'+entry['source'],sha(ROOT/entry['archive'])==entry['sha256'])
        old_source=(archive/'attribution_dataset.py').read_text(encoding='utf-8')
        for old,new in repair['repair'].items():old_source=old_source.replace(old,new)
        check('repair.name_only_source_change',old_source==(ROOT/'attribution_dataset.py').read_text(encoding='utf-8'))
        check('repair.protocol_byte_identical',(archive/'attribution_protocol.json').read_bytes()==(ROOT/'attribution_protocol.json').read_bytes())
    discovery=[b for b in blocks if b['split']=='discovery'];confirmation=[b for b in blocks if b['split']=='confirmation']
    check('dataset.split_count',len(discovery)==48 and len(confirmation)==96)
    for fields,name in [(['names'],'names'),(['event1','event2'],'events')]:
        if name=='names':a={n for b in discovery for n in b['names']};b={n for b in confirmation for n in b['names']}
        else:a={b[k] for b in discovery for k in fields};b={b[k] for b in confirmation for k in fields}
        check('dataset.disjoint_'+name,not a&b)
    previous=ROOT/'data/blocks.json'
    if previous.exists():
        old=read(previous)
        check('dataset.names_new_from_phase1',not {n for b in blocks for n in b['names']}&{n for b in old for n in b['names']})
        check('dataset.events_new_from_phase1',not {b[k] for b in blocks for k in ['event1','event2']}&{b[k] for b in old for k in ['event_a','event_b']})
    behavior={}
    for split in ['discovery','confirmation']:
        saved=read(OUT/f'behavior_{split}.json');rows=lines(OUT/f'rows_{split}.jsonl');behavior[split]=saved
        expect=(48 if split=='discovery' else 96)*16*3
        check(split+'.full_factorial_count',len(rows)==expect)
        for i,c in enumerate(rows):
            casecheck(c,split+'.row_'+str(i))
            sign=1 if c['correct_letter']=='A' else -1
            margin=(c['logits'][0]-c['logits'][1])*sign
            close(split+f'.row_{i}.accuracy',c['accuracy'],float(margin>0)+.5*float(margin==0))
            pred='A' if c['logits'][0]>c['logits'][1] else 'B' if c['logits'][0]<c['logits'][1] else 'tie'
            check(split+f'.row_{i}.prediction',c['pred']==pred)
        for key,s in saved.items():
            chosen=[c for c in rows if c['domain']+('_warm' if c['warm'] else '_neutral')==key]
            grouped_cells={}
            for c in chosen:grouped_cells.setdefault((c['block_id'],c['order'],c['reverse']),{})[(c['owner'],c['reporter'])]=c
            check(split+'.'+key+'.complete_quartets',all(set(q)=={(0,0),(0,1),(1,0),(1,1)} for q in grouped_cells.values()))
            for kind,want_self in [('self',True),('cross',False)]:
                q=[c for c in chosen if (c['owner']==c['reporter'])==want_self]
                checkmean(split+'.'+key+'.'+kind,s[kind],[c['accuracy'] for c in q],[c['family'] for c in q])
            fams=sorted({c['family'] for c in chosen});drops=[s['self']['per_family'][str(f)]-s['cross']['per_family'][str(f)] for f in fams]
            checkmean(split+'.'+key+'.drop',s['self_minus_cross'],drops,fams)
            flip_pairs={}
            for c in chosen:flip_pairs.setdefault((c['block_id'],c['owner'],c['order'],c['reverse']),[]).append(c)
            checkmean(split+'.'+key+'.flip',s['reporter_only_answer_flip'],[float(q[0]['pred']!=q[1]['pred']) for q in flip_pairs.values()],[q[0]['family'] for q in flip_pairs.values()])
            own,rep,groups=[],[],[]
            for q in grouped_cells.values():
                sign=1 if q[(0,0)]['correct_letter']=='A' else -1
                m={k:(c['logits'][0]-c['logits'][1])*sign for k,c in q.items()}
                own.append((m[(0,0)]+m[(0,1)]-m[(1,0)]-m[(1,1)])/2)
                rep.append((m[(0,0)]+m[(1,0)]-m[(0,1)]-m[(1,1)])/2)
                groups.append(q[(0,0)]['family'])
                bags=[Counter(re.findall(r'\w+|[^\w\s]',c['context'])) for c in q.values()]
                check(split+'.'+key+'.fixed_word_bag.'+q[(0,0)]['block_id']+'.'+str(q[(0,0)]['order'])+'.'+str(q[(0,0)]['reverse']),all(x==bags[0] for x in bags))
            checkmean(split+'.'+key+'.owner_effect',s['owner_logit_effect'],own,groups)
            checkmean(split+'.'+key+'.reporter_effect',s['reporter_logit_effect'],rep,groups)
    dz=np.load(OUT/'discovery_effects.npz',allow_pickle=False)
    for s in sel['screen']:
        prefix=f"{s['layer']}_{s['site']}"
        checkrestore('discovery.'+prefix,s,dz['delta'],dz[prefix+'_f'],dz[prefix+'_r'],dz['groups'])
    best=max(sel['screen'],key=lambda r:r['F'])
    check('selection.best_site',best['layer']==sel['layer'] and best['site']==sel['site'])
    slots={'experiencer_name_tokens':[0,1],'reporter_name_tokens':[2,3],'context_end_token':[4]}
    check('selection.slot_definition',sel['slots']==slots[sel['site']])
    mech=read(OUT/'mechanism.json')
    for variable,s in mech.items():
        z=np.load(OUT/f'effects_{variable}.npz',allow_pickle=False);pairs=read(OUT/f'pairs_{variable}.json')
        check(variable+'.pair_count',len(pairs)==4*12*2)
        signs=[]
        for i,p in enumerate(pairs):
            c0,c1=p['c0'],p['c1'];casecheck(c0,variable+f'.p{i}.c0');casecheck(c1,variable+f'.p{i}.c1')
            block=by_id[p['block_id']];correct_at_owner0='AB'[[1,2].index(block['target_index']+1)] if c0['order']==0 else 'AB'[[2,1].index(block['target_index']+1)]
            check(variable+f'.p{i}.sign_label',p['label0']==correct_at_owner0)
            signs.append(1 if p['label0']=='A' else -1)
            check(variable+f'.p{i}.fixed_options',c0['options']==c1['options'])
            check(variable+f'.p{i}.factor_change',(c0['owner'],c1['owner'],c0['reporter'],c1['reporter'])==((0,1,p['fixed'],p['fixed']) if variable=='owner' else (p['fixed'],p['fixed'],0,1)))
        signs=np.array(signs)
        for family in sorted(set(z['groups'].tolist())):
            labels=[p['label0'] for p in pairs if p['family']==family]
            check(variable+f'.balanced_labels.{family}',labels.count('A')==labels.count('B'))
        margin0=(z['logits0'][:,0].astype(float)-z['logits0'][:,1])*signs
        margin1=(z['logits1'][:,0].astype(float)-z['logits1'][:,1])*signs
        close(variable+'.delta_from_logits',z['delta'],margin0-margin1)
        calc,boot=checkrestore(variable,s,z['delta'],z['forward'],z['reverse'],z['groups'])
        random=[restore(z['delta'],f,r,z['groups']) for f,r in zip(z['random_forward'],z['random_reverse'])]
        mean=np.mean([r[0]['F'] for r in random]);ci=np.percentile(boot-np.mean([r[1] for r in random],axis=0),[2.5,97.5])
        close(variable+'.random_mean',s['random_mean_F'],mean);close(variable+'.random_advantage',s['random_advantage'],calc['F']-mean);close(variable+'.random_ci',s['random_advantage_ci95'],ci)
        for site in [*slots,'final_prompt_token']:
            checkrestore(variable+'.control.'+site,s['site_control_'+site],z['delta'],z[site+'_f'],z[site+'_r'],z['groups'])
        check(variable+'.self_patch',s['self_patch_max_error']<.01)
        check(variable+'.signal_evaluable',s['signal_evaluable']==(calc['rms_delta']>=.5))
    for key,s in behavior['confirmation'].items():
        expected=s['self']['mean']>=.85 and s['self_minus_cross']['mean']>=.15 and s['self_minus_cross']['ci95'][0]>0 and sum(v>0 for v in s['self_minus_cross']['per_family'].values())>=3 and s['reporter_only_answer_flip']['mean']>=.15
        check('decision.reporter_confusion.'+key,dec['reporter_confusion_lead'][key]==expected)
    s=mech['owner'];expected=s['signal_evaluable'] and s['F']>=.30 and s['random_advantage']>=.10 and s['random_advantage_ci95'][0]>0
    check('decision.owner_gate',dec['upstream_owner_gate']==expected)
    check('decision.selection',dec['selected_site']==sel['site'] and dec['selected_layer']==sel['layer'])
    return {'status':'PASS' if not FAILURES else 'FAIL','checks':len(CHECKS),'failures':FAILURES,'notes':['Post-phase-one exploratory follow-up, not a new independent confirmation of the original hypothesis.','Only four confirmation template families; bootstrap precision cannot establish population-wide validity.','The 576-case token audit covers the exact neutral mechanism configurations: four owner/reporter cells per block, one preselected candidate/sentence order. It is not a span audit of every behavioral factorial cell.','Reporter spans cannot represent later text under causal masking, but the second reporter can see the first statement. Owner-name spans precede their event phrases, so patches may pass identity information for downstream binding. Position controls are count/layer matched, not matched for causal visibility.','Reporter-intervention margins use the owner=0 answer direction, not necessarily the correct answer for their fixed owner condition.','Residual-state patches do not isolate semantic variables.'], 'details':CHECKS}

if __name__=='__main__':
    result=main()
    OUT.mkdir(exist_ok=True)
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='details'},ensure_ascii=False,indent=2))
    sys.exit(1 if result['status']=='FAIL' else 0)
