"""Parameterized cross-story execution/analysis helpers; frozen DEV files stay unchanged."""
from collections import defaultdict
import hashlib
import json
import time
import numpy as np
import torch
from safetensors.torch import load_file
import cross_story_runner as dev
from cross_story_coverage import surface
from prepare_data import ROOT,dump,dump_lines,read_json,sha
from training_runner import SpanModel,state_hash
from causal_runner import endpoint_tokens,tensor_inputs,patch_output,decoded,span_score

CONDITIONS=dev.CONDITIONS
LAYERS=(0,2,6)

def eligible_from_data(data,split):
    events={e['doc_key']:e for e in data['events']};qs=data['queries'];rows=data['rows'];a=data['arrays'];bydoc=defaultdict(list)
    slots=read_json(ROOT/'data/prepared_manifest.json')['configuration']['query_field_positions']['role']
    for qi,q in enumerate(qs):
        if len(q['gold_spans'])==1:bydoc[q['doc_key']].append(qi)
    out=[]
    for doc in sorted(bydoc):
        ids=sorted(bydoc[doc],key=lambda i:(qs[i]['role'],i));words=[w for s in events[doc]['sentences'] for w in s]
        for j,ai in enumerate(ids):
            for bi in ids[j+1:]:
                qa,qb=qs[ai],qs[bi];ga,gb=qa['gold_spans'][0],qb['gold_spans'][0]
                if not(ga[1]<gb[0] or gb[1]<ga[0]) or qa['capacity']!=qb['capacity']:continue
                ar={rows[r]['window_index']:r for r in qa['window_rows']};br={rows[r]['window_index']:r for r in qb['window_rows']};chosen=None
                for wi in sorted(set(ar)&set(br)):
                    ra,rb=ar[wi],br[wi]
                    if endpoint_tokens(a,ra,ga) is not None and endpoint_tokens(a,ra,gb) is not None:chosen=(wi,ra,rb);break
                if chosen is None:continue
                wi,ra,rb=chosen
                if not np.array_equal(a['input_mask'][ra],a['input_mask'][rb]):continue
                pos=[p for p in slots if a['input_mask'][ra,p]];outside=np.ones(512,dtype=bool);outside[pos]=False
                assert np.array_equal(a['input_ids'][ra,outside],a['input_ids'][rb,outside]) and np.any(a['input_ids'][ra,pos]!=a['input_ids'][rb,pos])
                out.append(dict(id=f'{split}:{doc}::{qa["role"]}|{qb["role"]}::w{wi}',split=split,doc_key=doc,source_url=qa['source_url'],event_type=qa['event_type'],
                    roles=[qa['role'],qb['role']],capacity=qa['capacity'],role_positions=pos,query_indices=[ai,bi],row_indices=[ra,rb],window_index=wi,
                    gold_spans=[ga,gb],surfaces=[surface(words,ga),surface(words,gb)],order=1 if ga[0]<gb[0] else -1,
                    text_digest=hashlib.sha256(' '.join(words).casefold().encode()).hexdigest()))
    return out

def compile_cases(recipients,bank,selected,rdata,ddata):
    rmap={r['id']:r for r in recipients};dmap={d['id']:d for d in bank};events={e['doc_key']:e for e in rdata['events']}
    for p in recipients:dev.check_pair(p,rdata)
    for p in bank:dev.check_pair(p,ddata)
    assert not {dev.canonical_url(e['source_url']) for e in rdata['events']}&{dev.canonical_url(e['source_url']) for e in ddata['events']}
    out=[]
    for s in selected:
        r,d=rmap[s['recipient_id']],dmap[s['donor_id']]
        assert dev.canonical_url(r['source_url'])!=dev.canonical_url(d['source_url']) and r['text_digest']!=d['text_digest']
        assert not(set(r['surfaces'])&set(d['surfaces']))
        assert (r['event_type'],r['roles'],r['capacity'],r['role_positions'])==(d['event_type'],d['roles'],d['capacity'],d['role_positions'])
        assert (r['order']!=d['order'])==(s['stratum']=='opposite_order')
        words=[w for sent in events[r['doc_key']]['sentences'] for w in sent];win=rdata['rows'][r['row_indices'][0]]
        visible=' '+' '.join(words[win['start_word']:win['end_word_exclusive']]).casefold()+' '
        for ai,bi in ((0,1),(1,0)):
            directed=f'{r["id"]}::{r["roles"][ai]}=>{r["roles"][bi]}'
            out.append(dict(id=directed+f'::stratum={s["stratum"]}::donor={d["id"]}',directed_recipient_id=directed,recipient_pair_id=r['id'],donor_pair_id=d['id'],
                stratum=s['stratum'],source_url=r['source_url'],canonical_source_url=dev.canonical_url(r['source_url']),donor_source_url=d['source_url'],
                donor_canonical_source_url=dev.canonical_url(d['source_url']),doc_key=r['doc_key'],donor_doc_key=d['doc_key'],event_type=r['event_type'],
                role_a=r['roles'][ai],role_b=r['roles'][bi],role_pair=r['roles'],capacity=r['capacity'],row_a=r['row_indices'][ai],row_b=r['row_indices'][bi],
                donor_row_a=d['row_indices'][ai],donor_row_b=d['row_indices'][bi],window_index=r['window_index'],donor_window_index=d['window_index'],
                role_positions=r['role_positions'],gold_a=r['gold_spans'][ai],gold_b=r['gold_spans'][bi],donor_gold_a=d['gold_spans'][ai],donor_gold_b=d['gold_spans'][bi],
                tokens_a=endpoint_tokens(rdata['arrays'],r['row_indices'][ai],r['gold_spans'][ai]),tokens_b=endpoint_tokens(rdata['arrays'],r['row_indices'][ai],r['gold_spans'][bi]),
                donor_surfaces=[d['surfaces'][ai],d['surfaces'][bi]],donor_copy_opportunities=[(' '+d['surfaces'][ai]+' ') in visible,(' '+d['surfaces'][bi]+' ') in visible],
                available_donors=s['available_donors'],recipient_order=r['order'],donor_order=d['order']))
    assert len({p['id'] for p in out})==len(out)
    return out

@torch.inference_mode()
def execute_cases(recipient_data,donor_data,pairs,selected,out,metadata):
    """Caller must run the full frozen-TEST guard before calling this function."""
    if (out/'execution.json').exists():raise RuntimeError('Existing execution; no silent rerun')
    checkpoint=selected['checkpoint'];assert sha(checkpoint['path'])==checkpoint['sha256']
    model=SpanModel(read_json(ROOT/'protocol.json')['models']['pretrained_path']).to('cuda').eval();model.load_state_dict(load_file(checkpoint['path']))
    before=state_hash(model);assert before==checkpoint['state_hash']
    dump(out/'execution.json',dict(started_epoch=time.time(),checkpoint=checkpoint,threshold=selected['threshold'],layers=list(LAYERS),conditions=list(CONDITIONS),
        batch_size=dev.BATCH_SIZE,precision='FP32',model_state_before=before,**metadata))
    (out/'raw').mkdir(parents=True,exist_ok=True);rcache={};dcache={};errors=[]
    def close(actual,expected,label,allowed=None):
        aa=actual if allowed is None else actual[allowed];ee=expected if allowed is None else expected[allowed]
        error=float(torch.max(torch.abs(aa-ee)))
        if error>1e-5:
            np.savez_compressed(out/'sanity_failure.npz',actual=actual.cpu().numpy(),expected=expected.cpu().numpy());dump(out/'sanity_failure.json',dict(label=label,error=error));raise AssertionError((label,error))
        errors.append(error)
    for begin in range(0,len(pairs),dev.BATCH_SIZE):
        real=pairs[begin:begin+dev.BATCH_SIZE];n=len(real);ps=real+[real[-1]]*(dev.BATCH_SIZE-n)
        dev.ensure_cache(model,recipient_data,[p[k] for p in ps for k in ('row_a','row_b')],rcache,LAYERS)
        dev.ensure_cache(model,donor_data,[p[k] for p in ps for k in ('donor_row_a','donor_row_b')],dcache,LAYERS)
        ia=tensor_inputs(recipient_data,[p['row_a'] for p in ps]);positions=[p['role_positions'] for p in ps]
        za=torch.as_tensor(np.stack([rcache[p['row_a']]['logits'] for p in ps]),device='cuda');zb=torch.as_tensor(np.stack([rcache[p['row_b']]['logits'] for p in ps]),device='cuda')
        hook=model.encoder.embeddings.register_forward_hook(lambda m,args,out:out)
        try:replay=model(**ia)
        finally:hook.remove()
        close(replay,za,'identity_replay')
        zall=np.empty((3,len(CONDITIONS),n,512,4),dtype=np.float32);norms=np.zeros((3,len(CONDITIONS),n),dtype=np.float32);increments=norms.copy()
        pertoken=np.zeros((3,len(CONDITIONS),n,8),dtype=np.float32);paired=np.zeros((3,n),dtype=np.float32);restores=[]
        for li,layer in enumerate(LAYERS):
            zall[li,0]=za[:n].cpu().numpy();zall[li,1]=zb[:n].cpu().numpy();module=model.encoder.embeddings if layer==0 else model.encoder.transformer.layer[layer-1]
            for ci,condition in enumerate(CONDITIONS[2:],2):
                values,nn,inc,dd,tn=dev.values_for(ps,rcache,dcache,layer,condition)
                hook=module.register_forward_hook(lambda m,args,out,p=positions,v=values:patch_output(out,p,v))
                try:z=model(**ia)
                finally:hook.remove()
                zall[li,ci]=z[:n].cpu().numpy();norms[li,ci]=nn[:n];increments[li,ci]=inc[:n];paired[li]=dd[:n];pertoken[li,ci]=tn[:n]
                if condition=='self':close(z,za,f'self_{layer}')
                if layer==0 and condition in ('same_role','cross_role'):close(z,za if condition=='same_role' else zb,f'embedding_{condition}')
                if layer==6:
                    a=recipient_data['arrays'];rows=[p['row_a'] for p in ps];allowed=torch.as_tensor(a['start_valid'][rows]|a['end_valid'][rows],device='cuda').bool();close(z,za,f'last_{condition}',allowed)
            restored=model(**ia);close(restored,za,f'restore_{layer}');restores.append(restored[:n].cpu().numpy())
        raw=out/'raw'/f'batch_{begin:05d}.npz';donorz=np.stack([[dcache[p['donor_row_a']]['logits'],dcache[p['donor_row_b']]['logits']] for p in real])
        np.savez_compressed(raw,logits=zall,replacement_norms=norms,increment_from_da_norms=increments,paired_role_delta_norms=paired,
            per_token_replacement_norms=pertoken,replay=replay[:n].cpu().numpy(),restores=np.stack(restores),donor_natural_logits=donorz,pair_indices=np.arange(begin,begin+n))
        dump(raw.with_suffix('.json'),dict(ids=[p['id'] for p in real],sha256=sha(raw)))
        if begin%320==0:print(json.dumps(dict(event='cross_story_confirmation_progress',seed=metadata['seed'],completed=begin+n,total=len(pairs))),flush=True)
    after=state_hash(model);assert after==before
    dump(out/'completion.json',dict(status='RAW_COMPLETE_PENDING_INDEPENDENT_ANALYSIS',completed_epoch=time.time(),cases=len(pairs),max_sanity_logit_error=max(errors),
        model_state_before=before,model_state_after=after,cached_recipient_rows=len(rcache),cached_donor_rows=len(dcache)))
    del model,rcache,dcache;torch.cuda.empty_cache()

def records_from_raw(out,pairs,rdata,ddata,threshold,flagged):
    events={e['doc_key']:e for e in rdata['events']};records=[];seen=[];checks=0
    for path in sorted((out/'raw').glob('batch_*.npz')):
        meta=read_json(path.with_suffix('.json'));assert sha(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as f:raw={key:f[key] for key in f.files}
        seen.extend(map(int,raw['pair_indices']));z=raw['logits']
        for j,idx in enumerate(raw['pair_indices']):
            p=pairs[int(idx)];assert p['id']==meta['ids'][j]
            na=decoded(z[0,0,j],rdata,p,threshold);nb=decoded(z[0,1,j],rdata,p,threshold)
            both=dev.counter_equal(na,[p['gold_a']]) and dev.counter_equal(nb,[p['gold_b']])
            dp=dict(row_a=p['donor_row_a'],capacity=p['capacity']);da=decoded(raw['donor_natural_logits'][j,0],ddata,dp,threshold)
            dp['row_a']=p['donor_row_b'];db=decoded(raw['donor_natural_logits'][j,1],ddata,dp,threshold)
            donor_both=dev.counter_equal(da,[p['donor_gold_a']]) and dev.counter_equal(db,[p['donor_gold_b']])
            assert dev.counter_equal(decoded(raw['replay'][j],rdata,p,threshold),na);checks+=1
            words=[w for sent in events[p['doc_key']]['sentences'] for w in sent]
            for li,layer in enumerate(LAYERS):
                assert dev.counter_equal(decoded(raw['restores'][li,j],rdata,p,threshold),na);checks+=1;conditions={}
                for ci,c in enumerate(CONDITIONS):
                    pred=decoded(z[li,ci,j],rdata,p,threshold);sa=span_score(z[li,ci,j],p['tokens_a']);sb=span_score(z[li,ci,j],p['tokens_b'])
                    if c=='self' or (layer==6 and ci>=2) or (layer==0 and c=='same_role'):assert dev.counter_equal(pred,na);checks+=1
                    if layer==0 and c=='cross_role':assert dev.counter_equal(pred,nb);checks+=1
                    conditions[c]=dict(score_a=sa,score_b=sb,margin=sb-sa,prediction=pred,A_exact=dev.counter_equal(pred,[p['gold_a']]),B_exact=dev.counter_equal(pred,[p['gold_b']]),
                        B_inclusion=p['gold_b'] in pred,null_prediction=not pred,not_target_nonempty=bool(pred) and not dev.counter_equal(pred,[p['gold_b']]),
                        donor_surface_copy=any(surface(words,s) in p['donor_surfaces'] for s in pred),replacement_norm=float(raw['replacement_norms'][li,ci,j]),
                        increment_from_da_norm=float(raw['increment_from_da_norms'][li,ci,j]))
                records.append(dict(pair_index=int(idx),id=p['id'],directed_recipient_id=p['directed_recipient_id'],stratum=p['stratum'],layer=layer,
                    source_url=p['canonical_source_url'],donor_source_url=p['donor_canonical_source_url'],role_pair=p['role_pair'],event_type=p['event_type'],role_a=p['role_a'],role_b=p['role_b'],
                    natural_both_correct=both,donor_both_correct=donor_both,donor_natural_predictions=[da,db],copy_opportunities=p['donor_copy_opportunities'],
                    paired_role_delta_norm=float(raw['paired_role_delta_norms'][li,j]),overlap_flag=p['doc_key'] in flagged,conditions=conditions))
    assert sorted(seen)==list(range(len(pairs))),'Missing or duplicated raw pair index'
    return records,checks

def describe(records,out,name,bootstrap):
    result=dev.describe(records,bootstrap=False)
    if records and bootstrap:
        samples=dev.grouped_bootstrap(np.stack([dev.vector(r) for r in records]),[r['source_url'] for r in records])
        result['conditional_ci95']={k:np.quantile(samples[:,j],[.025,.975]).tolist() for j,k in enumerate(dev.STAT_NAMES)}
        result['bootstrap_replicates']=2000;result['conditional_on_fixed_train_bank']=True
        np.savez_compressed(out/f'bootstrap_{name}.npz',samples=samples,metric_names=np.array(dev.STAT_NAMES))
    return result

def summarize(records,out):
    summaries={}
    for layer in LAYERS:
        summaries[str(layer)]={}
        for stratum in ('opposite_order','same_order'):
            sub=[r for r in records if r['layer']==layer and r['stratum']==stratum];both=[r for r in sub if r['natural_both_correct']];clean=[r for r in sub if not r['overlap_flag']]
            populations={'all_eligible':sub,'recipient_both_correct':both,'overlap_excluded_all':clean,'overlap_excluded_both':[r for r in clean if r['natural_both_correct']]}
            summaries[str(layer)][stratum]={key:describe(value,out,f'{layer}_{stratum}_{key}',layer==2) for key,value in populations.items()}
            summaries[str(layer)][stratum]['both_correct_fraction']=len(both)/len(sub) if sub else None
    internal=[r for r in records if r['layer']==2];strata={}
    for field in ('role_pair','event_type','role_a'):
        groups=defaultdict(list)
        for r in internal:groups[(r['stratum'],json.dumps(r[field],ensure_ascii=False))].append(r)
        strata[field]={f'{key[0]}::{key[1]}':dict(all_eligible=describe(rr,out,'unused',False),recipient_both_correct=describe([r for r in rr if r['natural_both_correct']],out,'unused',False)) for key,rr in groups.items()}
    strata['fixed_descriptive_role_pairs']={'|'.join(sorted(roles)):{s:describe([r for r in internal if set(r['role_pair'])==set(roles) and r['stratum']==s],out,'unused',False) for s in ('opposite_order','same_order')}
        for roles in (('origin','destination'),('giver','recipient'),('communicator','recipient'))}
    dump(out/'descriptive_strata.json',strata)
    match=defaultdict(dict)
    for r in internal:match[r['directed_recipient_id']][r['stratum']]=r
    match=[v for v in match.values() if len(v)==2];comparison=dict(count=len(match),metrics=None)
    if match:
        values=np.stack([dev.vector(v['opposite_order'])-dev.vector(v['same_order']) for v in match]);urls=[v['opposite_order']['source_url'] for v in match]
        samples=dev.grouped_bootstrap(values,urls);comparison.update(recipient_source_urls=len(set(urls)),metrics=dict(zip(dev.STAT_NAMES,map(float,values.mean(0)))),
            conditional_ci95={k:np.quantile(samples[:,j],[.025,.975]).tolist() for j,k in enumerate(dev.STAT_NAMES)})
        np.savez_compressed(out/'bootstrap_matched_order_difference.npz',samples=samples,metric_names=np.array(dev.STAT_NAMES))
    return summaries,comparison
