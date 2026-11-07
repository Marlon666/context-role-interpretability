"""Source-clustered paired analysis; no model inference or parameter selection."""
from pathlib import Path
import json
from collections import Counter
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))
OUT=HERE/'results'
def read(path): return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
def dump(path,x): path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def ci(x): return [float(v) for v in np.quantile(x,[.025,.975])]

def bootstrap(groups):
    names=sorted(set(groups)); indexes={v:i for i,v in enumerate(names)}
    idx=np.array([indexes[g] for g in groups]); rng=np.random.default_rng(P['statistics']['seed'])
    w=rng.multinomial(len(names),np.ones(len(names))/len(names),size=P['statistics']['bootstrap_repetitions'])
    return idx,w,len(names)

def natural(rows, roles):
    seeds=P['seeds']; conds=P['natural_conditions']
    ix=[i for i,r in enumerate(rows[seeds[0]]['canonical']) if r['role'] in roles]
    groups=[rows[seeds[0]]['canonical'][i]['source'] for i in ix]
    idx,w,ng=bootstrap(groups)
    reps={}; result={}
    for seed in seeds:
        result[str(seed)]={}; reps[seed]={}
        for cond in conds:
            r=[rows[seed][cond][i] for i in ix]
            a=np.array([[v['correct'],v['predicted'],v['gold_count']] for v in r],dtype=float)
            sums=np.zeros((ng,3)); np.add.at(sums,idx,a); res=w@sums
            rr=2*res[:,0]/np.maximum(res[:,1]+res[:,2],1); reps[seed][cond]=rr
            c,n,g=a.sum(0); f=2*c/(n+g)
            result[str(seed)][cond]=dict(f1=float(f),ci95=ci(rr),correct=int(c),predicted=int(n),gold=int(g),exact_set_accuracy=float(np.mean([v['exact'] for v in r])))
        delta=reps[seed]['alias']-reps[seed]['canonical']
        result[str(seed)]['alias_minus_canonical']=dict(points=result[str(seed)]['alias']['f1']-result[str(seed)]['canonical']['f1'],ci95=ci(delta),noninferiority_pass=bool(ci(delta)[0]>-.05))
    mean={}
    for c in conds:
        mean[c]=dict(f1=float(np.mean([result[str(s)][c]['f1'] for s in seeds])),ci95=ci(np.mean([reps[s][c] for s in seeds],axis=0)))
    delta=np.mean([reps[s]['alias']-reps[s]['canonical'] for s in seeds],axis=0)
    mean['alias_minus_canonical']=dict(points=mean['alias']['f1']-mean['canonical']['f1'],ci95=ci(delta))
    return dict(queries=len(ix),sources=ng,per_seed=result,three_fixed_seed_mean=mean)

def exact(pred,span): return pred==[span]

def causal_one(rows, roles, subset):
    r=[r for r in rows if r['role_a'] in roles and r['role_b'] in roles]
    nall=len(r)
    if subset!='all':
        r=[v for v in r if exact(v['predictions']['natural_A'],v['gold_a']) and exact(v['predictions']['natural_B'],v['gold_b'])]
    if subset=='four_correct':
        r=[v for v in r if exact(v['predictions']['natural_alias_A'],v['gold_a']) and exact(v['predictions']['natural_alias_B'],v['gold_b'])]
    idx,w,ng=bootstrap([v['source'] for v in r]); names=list(r[0]['predictions'])
    names+=['random_mean']
    values={}; reps={}; scores={}
    for c in names:
        for target in ('A','B'):
            label=c+'_'+target
            if c=='random_mean':
                x=np.mean([[exact(v['predictions'][f'random_{s}'],v[f'gold_{target.lower()}']) for s in (103,211,307,401)] for v in r],axis=1)
            else: x=np.array([exact(v['predictions'][c],v[f'gold_{target.lower()}']) for v in r],dtype=float)
            a=np.zeros((ng,2));np.add.at(a,idx,np.stack([x,np.ones(len(x))],axis=1));b=w@a; rr=b[:,0]/np.maximum(b[:,1],1)
            values[label]=x; reps[label]=rr; scores[label]=dict(rate=float(x.mean()),ci95=ci(rr),successes=float(x.sum()))
    differences={}
    for label,a,b in [('B_alias_minus_canonical','cross_alias_B_B','cross_canonical_B_B'),('A_alias_minus_canonical','same_alias_A_A','same_canonical_A_A'),('alias_B_minus_random','cross_alias_B_B','random_mean_B'),('alias_B_minus_same_alias_A','cross_alias_B_B','same_alias_A_B')]:
        differences[label]=dict(points=float(np.mean(values[a]-values[b])),ci95=ci(reps[a]-reps[b]))
    errors={}
    for nat,patched in [('natural_B','cross_canonical_B'),('natural_alias_B','cross_alias_B')]:
        wrong=[v for v in r if v['predictions'][nat] and not exact(v['predictions'][nat],v['gold_b'])]
        errors[patched]=dict(nonempty_wrong_n=len(wrong),reproduced=sum(v['predictions'][nat]==v['predictions'][patched] for v in wrong),repaired=sum(exact(v['predictions'][patched],v['gold_b']) for v in wrong),agreement_with_natural=float(np.mean([v['predictions'][nat]==v['predictions'][patched] for v in r])))
    support=len(r)>=100 and ng>=30
    specificity=all(differences[k]['points']>=.20 and differences[k]['ci95'][0]>0 for k in ('alias_B_minus_random','alias_B_minus_same_alias_A'))
    preservation=all(differences[k]['ci95'][0]>-.05 for k in ('B_alias_minus_canonical','A_alias_minus_canonical'))
    return dict(n=len(r),sources=ng,all_eligible_n=nall,coverage=len(r)/nall,scores=scores,differences=differences,errors=errors,gates=dict(support=support,specificity=specificity,preservation=preservation,all=bool(support and specificity and preservation)))

def main():
    nr={s:{c:read(OUT/f'seed_{s}'/f'natural_{c}.jsonl') for c in P['natural_conditions']} for s in P['seeds']}
    cr={s:read(OUT/f'seed_{s}'/'causal_predictions.jsonl') for s in P['seeds']}
    for s in P['seeds']:
        for c in P['natural_conditions']:
            assert [r['id'] for r in nr[s][c]]==[r['id'] for r in nr[17]['canonical']]
        assert [r['id'] for r in cr[s]]==[r['id'] for r in cr[17]]
    result=dict(status='ANALYZED_PENDING_VERIFICATION',scope=P['scope'],natural={},causal={},per_role={})
    for name,roles in [('eight_roles',list(P['aliases'])),('core_six',P['core_roles'])]:
        result['natural'][name]=natural(nr,roles)
        result['causal'][name]={str(s):{ss:causal_one(cr[s],roles,ss) for ss in ('all','canonical_both','four_correct')} for s in P['seeds']}
    for role in P['aliases']: result['per_role'][role]=natural(nr,[role])
    dump(OUT/'summary.json',result)
    for name,v in result['natural'].items(): print(name,json.dumps(v['three_fixed_seed_mean']))
    for s,v in result['causal']['eight_roles'].items():
        for subset in ('all','canonical_both','four_correct'):
            r=v[subset];print(s,subset,r['n'],r['sources'],r['scores']['cross_canonical_B_B']['rate'],r['scores']['cross_alias_B_B']['rate'],r['differences']['B_alias_minus_canonical'],r['gates'])

if __name__=='__main__': main()
