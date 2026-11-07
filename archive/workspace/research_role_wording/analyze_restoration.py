"""All-layer restoration statistics and independent raw decoding checks."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
from analyze_wording import bootstrap,ci
from verify_wording import brute_candidates,sha

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'research_rams_roles';OUT=HERE/'results';RDIR=HERE/'restoration'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

def analyze():
    p=read(HERE/'protocol.json');lock=read(RDIR/'preparation.json');conds=lock['conditions'];seeds=p['seeds']
    for f,h in lock['hashes'].items():assert sha(f)==h,f
    data={s:{c:lines(RDIR/f'seed_{s}'/f'{c}.jsonl') for c in conds} for s in seeds}
    for s in seeds:
        for c in ('canonical','alias'):data[s][c]=lines(OUT/f'seed_{s}'/f'natural_{c}.jsonl')
        ids=[r['id'] for r in data[s]['canonical']]
        assert all([r['id'] for r in rr]==ids for rr in data[s].values())
    result={}
    for name,roles in [('eight_roles',list(p['aliases'])),('core_six',p['core_roles'])]:
        ix=[i for i,r in enumerate(data[17]['canonical']) if r['role'] in roles]
        groups=[data[17]['canonical'][i]['source'] for i in ix];idx,w,ng=bootstrap(groups)
        metrics={};reps={};points={}
        for s in seeds:
            metrics[str(s)]={};reps[s]={};points[s]={}
            for c in conds+['canonical','alias']:
                rr=[data[s][c][i] for i in ix];arr=np.array([[r['correct'],r['predicted'],r['gold_count']] for r in rr],dtype=float)
                grouped=np.zeros((ng,3));np.add.at(grouped,idx,arr);b=w@grouped
                bb=2*b[:,0]/np.maximum(b[:,1]+b[:,2],1);reps[s][c]=bb
                a=arr.sum(0);f=2*a[0]/(a[1]+a[2]);points[s][c]=f
                natural=data[s]['canonical'];ali=data[s]['alias']
                broken=[i for i in ix if natural[i]['exact'] and not ali[i]['exact']]
                metrics[str(s)][c]=dict(f1=float(f),ci95=ci(bb),canonical_prediction_agreement=float(np.mean([data[s][c][i]['pred']==natural[i]['pred'] for i in ix])),canonical_correct_alias_wrong_n=len(broken),recovered=sum(data[s][c][i]['exact'] for i in broken))
            randoms=[f'random_L2_{i}' for i in (103,211,307,401)]
            reps[s]['random_L2_mean']=np.mean([reps[s][c] for c in randoms],axis=0);points[s]['random_L2_mean']=float(np.mean([points[s][c] for c in randoms]))
            for title,a,b in [('query_L2_minus_alias','query_L2','alias'),('query_L2_minus_canonical','query_L2','canonical'),('query_L2_minus_random','query_L2','random_L2_mean')]:
                metrics[str(s)][title]=dict(points=float(points[s][a]-points[s][b]),ci95=ci(reps[s][a]-reps[s][b]))
        means={c:dict(f1=float(np.mean([points[s][c] for s in seeds])),ci95=ci(np.mean([reps[s][c] for s in seeds],axis=0))) for c in points[17]}
        for title,a,b in [('query_L2_minus_alias','query_L2','alias'),('query_L2_minus_canonical','query_L2','canonical'),('query_L2_minus_random','query_L2','random_L2_mean')]:
            means[title]=dict(points=means[a]['f1']-means[b]['f1'],ci95=ci(np.mean([reps[s][a]-reps[s][b] for s in seeds],axis=0)))
        result[name]=dict(queries=len(ix),sources=ng,per_seed=metrics,three_fixed_seed_mean=means)
    dump(RDIR/'summary.json',result)
    print(json.dumps(result['eight_roles']['three_fixed_seed_mean'],indent=2))

def verify():
    p=read(HERE/'protocol.json');qs=[q for q in lines(OLD/'data/queries_dev.jsonl') if q['role'] in p['aliases']];rs=[r for q in qs for r in q['window_rows']];arrays=dict(np.load(OLD/'data/encoded_dev.npz'))
    conds=read(RDIR/'preparation.json')['conditions'];count=0;endpoints=0
    for seed in p['seeds']:
        out=RDIR/f'seed_{seed}';completion=read(out/'completion.json');ex=read(out/'execution.json');th=ex['threshold']
        assert completion['unchanged_weights'] and ex['preparation_sha256']==sha(RDIR/'preparation.json')
        for f,h in completion['hashes'].items():assert sha(out/f)==h,f
        canon=lines(OUT/f'seed_{seed}'/'natural_canonical.jsonl');alias=lines(OUT/f'seed_{seed}'/'natural_alias.jsonl')
        for c in conds:
            expected=lines(out/f'{c}.jsonl');z=np.load(out/f'{c}.npz')['logits'];assert z.shape==(len(rs),512,4) and np.isfinite(z).all();at=0
            for q,e in zip(qs,expected):
                occurrence={}
                for wi,r in enumerate(q['window_rows']):
                    cc=brute_candidates(z[at],arrays,r);at+=1;span_groups=defaultdict(list)
                    for item in cc:span_groups[item['span']].append(item)
                    for span,items in span_groups.items():
                        for rank,item in enumerate(items):
                            key=(*span,rank);val=(-item['score'],*span,item['slot'],rank,wi)
                            occurrence[key]=min(val,occurrence.get(key,val))
                actual=sorted([list(x[1:3]) for x in sorted(occurrence.values()) if -x[0]>th][:q['capacity']])
                assert actual==e['pred'],(seed,c,q['id']);count+=1
            if c in ('query_L0','other_L6'):
                assert [r['pred'] for r in expected]==[r['pred'] for r in canon];endpoints+=len(expected)
            if c in ('other_L0','query_L6'):
                assert [r['pred'] for r in expected]==[r['pred'] for r in alias];endpoints+=len(expected)
        print('restoration verified',seed,flush=True)
    dump(RDIR/'verification.json',dict(status='PASS',predictions_redecoded=count,endpoint_predictions_verified=endpoints,raw_hashes_verified=True,weights_unchanged=True,summary_sha256=sha(RDIR/'summary.json'),reviewer='Same AI; independent brute-force scorer, not human review'))

if __name__=='__main__':analyze();verify()
