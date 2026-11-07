"""Independent brute-force decoder and raw-evidence audit (CPU only).

This verifier intentionally does not import the experiment's decoding functions.
It is a separate implementation by the same AI, not independent human review.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent; OLD=HERE.parent/'research_rams_roles'; OUT=HERE/'results'
def read(p): return json.loads(p.read_text(encoding='utf8'))
def lines(p): return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def sha(p): return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()

def brute_candidates(z,arrays,row):
    sw=arrays['start_word'][row];ew=arrays['end_word'][row];sent=arrays['word_sentence'][row]
    si=np.flatnonzero(sw>=0);ei=np.flatnonzero(ew>=0)
    legal=(si[:,None]<=ei[None,:])&(sent[si,None]==sent[None,ei])
    out=[]
    for slot in (0,1):
        scores=z[si,slot*2,None].astype(np.float64)+z[ei,slot*2+1][None,:].astype(np.float64)
        scores[~legal]=-np.inf
        k=np.argmax(scores);ii,jj=np.unravel_index(k,scores.shape);s,e=int(sw[si[ii]]),int(ew[ei[jj]])
        out.append(dict(span=(s,e),score=float(scores[ii,jj]-float(z[0,slot*2])-float(z[0,slot*2+1])),slot=slot))
    return sorted(out,key=lambda x:(-x['score'],*x['span'],x['slot']))

def decode(z,arrays,row,capacity,threshold):
    c=brute_candidates(z,arrays,row)
    return sorted([list(v['span']) for v in c if v['score']>threshold][:capacity])

def main():
    p=read(HERE/'protocol.json');prep=read(HERE/'preparation.json');summary=read(OUT/'summary.json')
    for f,h in prep['hashes'].items(): assert sha(f)==h,f
    qs=lines(OLD/'data/queries_dev.jsonl');rows=lines(OLD/'data/rows_dev.jsonl');arrays=dict(np.load(OLD/'data/encoded_dev.npz'))
    qsel=[q for q in qs if q['role'] in p['aliases']];rsel=[i for q in qsel for i in q['window_rows']]
    assert len(qsel)==1605 and len(rsel)==1609
    pairs=lines(HERE/'pairs.jsonl'); raw_count=0;checked_natural=0;historical=0
    for seed in p['seeds']:
        out=OUT/f'seed_{seed}';completion=read(out/'completion.json');ex=read(out/'execution.json');th=ex['threshold']
        assert completion['unchanged_weights']
        assert ex['preparation_sha256']==sha(HERE/'preparation.json')
        assert ex['started_epoch']>prep['created_epoch']
        for f,h in completion['hashes'].items(): assert sha(out/f)==h,f
        for cond in p['natural_conditions']:
            z=np.load(out/f'natural_{cond}.npz')['logits'];assert z.shape==(len(rsel),512,4) and np.isfinite(z).all()
            predictions=lines(out/f'natural_{cond}.jsonl');at=0
            for q,expected in zip(qsel,predictions):
                occ={}
                for wi,r in enumerate(q['window_rows']):
                    candidates=brute_candidates(z[at],arrays,r);at+=1
                    byspan=defaultdict(list)
                    for c in candidates: byspan[c['span']].append(c)
                    for span,cc in byspan.items():
                        for rank,c in enumerate(cc):
                            key=(*span,rank);item=(*(-c['score'],*span,c['slot'],rank,wi),)
                            if key not in occ or item<occ[key]: occ[key]=item
                chosen=sorted(occ.values());pred=sorted([list(c[1:3]) for c in chosen if -c[0]>th][:q['capacity']])
                assert pred==expected['pred'],(seed,cond,q['id'],pred,expected['pred'])
                hit=sum((Counter(map(tuple,q['gold_spans']))&Counter(map(tuple,pred))).values())
                assert hit==expected['correct'] and len(pred)==expected['predicted']
                checked_natural+=1
            assert at==len(z)
            c=sum(v['correct'] for v in predictions);n=sum(v['predicted'] for v in predictions);g=sum(v['gold_count'] for v in predictions)
            assert abs(2*c/(n+g)-summary['natural']['eight_roles']['per_seed'][str(seed)][cond]['f1'])<1e-12
        previous=OLD/'results' if seed==17 else OLD/f'results/repeated/seed_{seed}'
        agg={r['id']:r for r in lines(previous/f'candidates/full_s{seed}_epoch3_dev_aggregated.jsonl')}
        for v in lines(out/'natural_canonical.jsonl'):
            a=agg[v['id']];pred=sorted([[c['start_word'],c['end_word']] for c in a['candidates'] if c['score']>th][:a['capacity']])
            assert pred==v['pred'],v['id'];historical+=1
        expected=lines(out/'causal_predictions.jsonl');seen=[]
        for file in sorted(out.glob('causal_*.npz')):
            f=np.load(file);ii=f['indices'];seen.extend(ii.tolist())
            assert np.isfinite(f['logits']).all()
            for j,idx in enumerate(ii):
                pair=pairs[idx];e=expected[idx];assert e['id']==pair['id']
                for k,c in enumerate(p['causal_conditions']):
                    assert decode(f['logits'][k,j],arrays,pair['row_a'],pair['capacity'],th)==e['predictions'][c]
                    if c.startswith('random'): assert np.isclose(f['norms'][k,j],f['norms'][1,j],atol=1e-5,rtol=1e-5)
                    raw_count+=1
                for c,key in [('natural_A','canonical_a'),('natural_B','canonical_b'),('natural_alias_A','alias_a'),('natural_alias_B','alias_b')]:
                    assert decode(f[key][j],arrays,pair['row_a'],pair['capacity'],th)==e['predictions'][c]
                    raw_count+=1
        assert seen==list(range(len(pairs)))
        print('verified',seed,flush=True)
    result=dict(status='PASS',new_natural_prediction_sets_redecoded=checked_natural,causal_prediction_sets_redecoded=raw_count,historical_canonical_prediction_sets_matched=historical,source_and_raw_hashes_verified=True,weight_invariance_verified=True,decoder='brute-force valid start/end Cartesian product',reviewer='same AI, separate implementation; not independent human review',summary_sha256=sha(OUT/'summary.json'))
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))

if __name__=='__main__':main()
