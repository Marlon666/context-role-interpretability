"""Guarded TEST native-state confirmation; all choices inherited from DEV."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import json,re,time,gc
import numpy as np
import torch
from safetensors.torch import load_file
import causal_runner as c
import repeat_runner as repeat
from prepare_data import ROOT,dump,dump_lines,read_json,read_lines,sha
from training_runner import SpanModel,state_hash

OUT=ROOT/'results/causal_confirmation'

def test_data():
    repeat.validate_test_preparation();d=ROOT/'data/confirmation_test'
    with np.load(d/'encoded_test.npz',allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
    return dict(arrays=a,events=read_lines(d/'events_test.jsonl'),queries=read_lines(d/'queries_test.jsonl'),rows=read_lines(d/'rows_test.jsonl'))

def prepare():
    if (OUT/'preparation.json').exists():raise RuntimeError('Already prepared')
    data=test_data();pairs,coverage=c.build_pairs(data);excluded=coverage.pop('excluded_records')
    dump_lines(OUT/'pairs.jsonl',pairs);dump_lines(OUT/'excluded_pairs.jsonl',excluded)
    def words(e):return re.sub(r'\W+',' ',' '.join(w for s in e['sentences'] for w in s).casefold()).split()
    bank=set()
    for e in read_lines(ROOT/'data/events_train.jsonl'):
        t=words(e);bank.update(' '.join(t[i:i+25]) for i in range(max(0,len(t)-24)))
    overlaps=[]
    for e in data['events']:
        t=words(e);hit=next((' '.join(t[i:i+25]) for i in range(max(0,len(t)-24)) if ' '.join(t[i:i+25]) in bank),None)
        if hit is not None:overlaps.append(dict(doc_key=e['doc_key'],source_url=e['source_url'],first_shared_25_words=hit))
    dump(OUT/'overlap_sensitivity.json',dict(rule='Join original words,casefold,re.sub Unicode nonword runs to space,split; any exact contiguous25-token string also in TRAIN',
        train_shingles=len(bank),test_events=len(data['events']),flagged_events=len(overlaps),records=overlaps,selected_without_model_outputs=True))
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'confirmation_protocol.json',ROOT/'causal_runner.py',ROOT/'causal_protocol.json',ROOT/'repeat_runner.py',ROOT/'data/confirmation_test/prepared_manifest.json']}
    dump(OUT/'preparation.json',dict(created_epoch=time.time(),coverage=coverage,sources=sources,
        pairs_sha256=sha(OUT/'pairs.jsonl'),excluded_sha256=sha(OUT/'excluded_pairs.jsonl'),overlap_sha256=sha(OUT/'overlap_sensitivity.json'),test_model_forward=False))
    print(json.dumps(dict(coverage=coverage,overlap_events=len(overlaps))),flush=True)

def validate():
    prep=read_json(OUT/'preparation.json')
    for path,digest in prep['sources'].items():assert sha(ROOT/path)==digest,path
    for path,field in [('pairs.jsonl','pairs_sha256'),('excluded_pairs.jsonl','excluded_sha256'),('overlap_sensitivity.json','overlap_sha256')]:assert sha(OUT/path)==prep[field]
    return prep

@torch.inference_mode()
def run(seed):
    validate();selected,freeze,freeze_path=repeat.test_guard();layer=int(freeze['primary_selection']['native_layer']);assert 1<=layer<=5
    assert freeze['primary_selection']['confirmation_protocol_sha256']==sha(ROOT/'confirmation_protocol.json')
    assert freeze['primary_selection']['native_test_preparation_sha256']==sha(OUT/'preparation.json')
    rec=selected['selected'][f'full_s{seed}'];data=test_data();pairs=read_lines(OUT/'pairs.jsonl');directory=OUT/f'seed_{seed}'
    if (directory/'execution.json').exists():raise RuntimeError('Existing TEST execution; no rerun')
    model=SpanModel(read_json(ROOT/'protocol.json')['models']['pretrained_path']).to('cuda').eval();model.load_state_dict(load_file(rec['checkpoint']['path']))
    before=state_hash(model);assert before==rec['checkpoint']['state_hash'];layers=[0,layer,6]
    dump(directory/'execution.json',dict(started_epoch=time.time(),seed=seed,layers=layers,threshold=rec['threshold'],checkpoint=rec['checkpoint'],
        freeze_sha256=sha(freeze_path),preparation_sha256=sha(OUT/'preparation.json'),conditions=list(c.CONDITIONS),precision='FP32',test_selected_on_dev=True))
    (directory/'raw').mkdir(parents=True,exist_ok=True);errors=[]
    def close(actual,expected,label,mask=None):
        av=actual if mask is None else actual[mask];ev=expected if mask is None else expected[mask];err=float(torch.max(torch.abs(av-ev)))
        if err>1e-5:
            np.savez_compressed(directory/'sanity_failure.npz',actual=actual.cpu().numpy(),expected=expected.cpu().numpy());dump(directory/'sanity_failure.json',dict(label=label,error=err));raise AssertionError((label,err))
        errors.append(err)
    for start in range(0,len(pairs),16):
        ps=pairs[start:start+16];ia=c.tensor_inputs(data,[p['row_a'] for p in ps]);ib=c.tensor_inputs(data,[p['row_b'] for p in ps])
        a=model.encoder(**ia,output_hidden_states=True,return_dict=True);b=model.encoder(**ib,output_hidden_states=True,return_dict=True)
        za=model.span_head(a.last_hidden_state);zb=model.span_head(b.last_hidden_state)
        identity=model.encoder.embeddings.register_forward_hook(lambda m,args,out:out)
        try:replay=model(**ia)
        finally:identity.remove()
        close(replay,za,'identity_replay')
        logs=np.empty((3,len(c.CONDITIONS),len(ps),512,4),dtype=np.float32);norms=np.zeros((3,len(c.CONDITIONS),len(ps)),dtype=np.float32)
        tokennorm=np.zeros((3,len(c.CONDITIONS),len(ps),8),dtype=np.float32);targetnorm=np.zeros((3,len(ps)),dtype=np.float32);restores=[]
        for li,l in enumerate(layers):
            logs[li,0]=za.cpu().numpy();logs[li,1]=zb.cpu().numpy();module=model.encoder.embeddings if l==0 else model.encoder.transformer.layer[l-1]
            for ci,condition in enumerate(c.CONDITIONS[2:],2):
                positions,values,ns,tn=c.intervention_values(a.hidden_states[l],b.hidden_states[l],ps,l,condition)
                hook=module.register_forward_hook(lambda m,args,out,p=positions,v=values:c.patch_output(out,p,v))
                try:z=model(**ia)
                finally:hook.remove()
                logs[li,ci]=z.cpu().numpy();norms[li,ci]=ns;targetnorm[li]=tn
                for i,(pos,val) in enumerate(zip(positions,values)):tokennorm[li,ci,i,:len(pos)]=torch.linalg.vector_norm(val-a.hidden_states[l][i,pos,:],dim=-1).cpu().numpy()
                if condition=='self':close(z,za,f'self{l}')
                if condition=='query' and l==0:close(z,zb,'embedding_B')
                if condition=='query' and l==6:
                    mask=torch.as_tensor(data['arrays']['start_valid'][[p['row_a'] for p in ps]]|data['arrays']['end_valid'][[p['row_a'] for p in ps]],device='cuda').bool();close(z,za,'last_query',mask)
                if condition.startswith('random_'):assert np.allclose(ns,tn,rtol=2e-5,atol=2e-5)
            restore=model(**ia);close(restore,za,f'restore{l}');restores.append(restore.cpu().numpy())
        path=directory/'raw'/f'batch_{start:05d}.npz';np.savez_compressed(path,logits=logs,delta_norms=norms,query_delta_norms=targetnorm,
            per_token_norms=tokennorm,pair_indices=np.arange(start,start+len(ps)),replay=replay.cpu().numpy(),restores=np.stack(restores))
        dump(path.with_suffix('.json'),dict(ids=[p['id'] for p in ps],sha256=sha(path)))
        if start%320==0:print(json.dumps(dict(event='native_test_progress',seed=seed,completed=start+len(ps),total=len(pairs))),flush=True)
    assert state_hash(model)==before
    dump(directory/'completion.json',dict(completed_epoch=time.time(),pairs=len(pairs),max_sanity_logit_error=max(errors),model_unchanged=True))
    del model;gc.collect();torch.cuda.empty_cache()

def population_summary(records):
    if not records:return None
    vals=[]
    for r in records:
        margin=lambda name:r[name]['margin']
        random_margin=np.mean([margin(f'random_{s}') for s in c.RANDOM_SEEDS])
        random_b=np.mean([r[f'random_{s}']['donor_exact'] for s in c.RANDOM_SEEDS])
        vals.append([margin('query')-random_margin,margin('query')-margin('natural_a'),
            float(r['query']['donor_exact'])-r['natural_a']['donor_exact'],r['query']['donor_exact']-random_b,
            r['query']['donor_exact'],random_b,r['context']['donor_exact']])
    names=['query_minus_random_margin','query_delta_margin','query_minus_natural_B_rate','query_minus_random_B_rate',
        'query_B_rate','random_B_rate','context_B_rate'];v=np.asarray(vals,dtype=np.float64)
    urls=sorted({r['natural_a']['source_url'] for r in records});lookup={u:i for i,u in enumerate(urls)}
    gi=np.asarray([lookup[r['natural_a']['source_url']] for r in records]);gs=np.zeros((len(urls),len(names)));np.add.at(gs,gi,v);gc=np.bincount(gi,minlength=len(urls))
    draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)));means=gs[draws].sum(1)/gc[draws].sum(1)[:,None]
    return dict(count=len(records),source_urls=len(urls),means=dict(zip(names,v.mean(0).tolist())),
        ci95={name:np.quantile(means[:,i],[.025,.975]).tolist() for i,name in enumerate(names)},
        conditions={name:{metric:float(np.mean([r[name][metric] for r in records])) for metric in
            ('donor_exact','recipient_exact','donor_inclusion','null_prediction','extra_or_wrong','donor_natural_match')}
            for name in c.CONDITIONS},bootstrap_replicates=2000,bootstrap_seed=1729)

def analyze(seed):
    validate();directory=OUT/f'seed_{seed}';assert (directory/'completion.json').exists()
    exe=read_json(directory/'execution.json');data=test_data();pairs=read_lines(OUT/'pairs.jsonl');threshold=exe['threshold'];layers=exe['layers'];seen=[];rows=[]
    flagged={r['doc_key'] for r in read_json(OUT/'overlap_sensitivity.json')['records']}
    for path in sorted((directory/'raw').glob('batch_*.npz')):
        meta=read_json(path.with_suffix('.json'));assert sha(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as f:z=f['logits'];inds=f['pair_indices'];replay=f['replay'];restores=f['restores'];norms=f['delta_norms']
        for j,idx in enumerate(inds):
            idx=int(idx);seen.append(idx);p=pairs[idx];assert meta['ids'][j]==p['id']
            na=c.decoded(z[0,0,j],data,p,threshold);nb=c.decoded(z[0,1,j],data,p,threshold);both=na==[p['gold_a']] and nb==[p['gold_b']]
            assert c.decoded(replay[j],data,p,threshold)==na
            assert c.decoded(z[0,2,j],data,p,threshold)==nb
            assert c.decoded(z[2,2,j],data,p,threshold)==na
            for li,l in enumerate(layers):
                assert c.decoded(z[li,3,j],data,p,threshold)==na
                assert c.decoded(restores[li,j],data,p,threshold)==na
                for ci,name in enumerate(c.CONDITIONS):
                    zz=z[li,ci,j];pred=c.decoded(zz,data,p,threshold);sa=c.span_score(zz,p['tokens_a']);sb=c.span_score(zz,p['tokens_b'])
                    rows.append(dict(pair_index=idx,id=p['id'],seed=seed,layer=l,condition=name,source_url=p['source_url'],
                        overlap_flag=p['doc_key'] in flagged,both_correct=both,score_a=sa,score_b=sb,margin=sb-sa,prediction=pred,
                        donor_exact=pred==[p['gold_b']],recipient_exact=pred==[p['gold_a']],donor_inclusion=p['gold_b'] in pred,
                        null_prediction=not pred,extra_or_wrong=bool(pred) and pred!=[p['gold_b']],donor_natural_match=pred==nb,delta_norm=float(norms[li,ci,j])))
    assert sorted(seen)==list(range(len(pairs)))
    dump_lines(directory/'per_pair_metrics.jsonl',rows);by=defaultdict(dict)
    for r in rows:by[(r['layer'],r['pair_index'])][r['condition']]=r
    summaries=[]
    for l in layers:
        rr=[by[(l,i)] for i in range(len(pairs))];both=[r for r in rr if r['natural_a']['both_correct']];clean=[r for r in rr if not r['natural_a']['overlap_flag']]
        summaries.append(dict(layer=l,all_eligible=population_summary(rr),both_correct=population_summary(both),
            overlap_excluded_all=population_summary(clean),overlap_excluded_both=population_summary([r for r in clean if r['natural_a']['both_correct']])))
    main=summaries[1];a=main['all_eligible'];b=main['both_correct']
    gates=dict(all_primary_ci_positive=a['ci95']['query_minus_random_margin'][0]>0,
        sufficient_both_count=b is not None and b['count']>=100,sufficient_both_sources=b is not None and b['source_urls']>=50,
        actual_B_gain=b is not None and b['means']['query_minus_natural_B_rate']>=.10,
        actual_B_random_gap=b is not None and b['means']['query_minus_random_B_rate']>=.05,
        actual_B_random_ci_positive=b is not None and b['ci95']['query_minus_random_B_rate'][0]>0)
    result=dict(status='TEST_ANALYSIS_PENDING_INDEPENDENT_AUDIT',seed=seed,frozen_layer=layers[1],layers=summaries,gates=gates,
        native_claim_passed=all(gates.values()),coverage=read_json(OUT/'preparation.json')['coverage'],selection_on_test=False)
    dump(directory/'summary.json',result);print(json.dumps(dict(seed=seed,passed=all(gates.values()),primary=a['means'],both=b['means'] if b else None)),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=('prepare','run','analyze'));ap.add_argument('--seed',type=int,choices=(17,29,43));args=ap.parse_args()
    if args.phase=='prepare':prepare()
    else:
        for seed in ([args.seed] if args.seed is not None else (17,29,43)):
            {'run':run,'analyze':analyze}[args.phase](seed)
