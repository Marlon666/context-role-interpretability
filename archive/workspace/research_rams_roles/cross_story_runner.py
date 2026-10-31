"""Fixed TRAIN donor-bank / DEV recipient role-state transfer. No TEST interface."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlsplit, parse_qsl, urlencode
import numpy as np
import torch
from safetensors.torch import load_file
from prepare_data import ROOT, dump, dump_lines, read_json, read_lines, sha
from training_runner import SpanModel, load_data, state_hash
from causal_runner import patch_output, tensor_inputs, endpoint_tokens, decoded, span_score
from cross_story_coverage import eligible, analyze as annotation_selection, surface

OUT = ROOT/'results/cross_story_dev'
PROTOCOL = ROOT/'cross_story_protocol.json'
SEEDS = (103,211,307,401)
CONDITIONS = ('natural_a','natural_b','same_role','cross_role','self') + tuple(f'random_{s}' for s in SEEDS)
LAYERS = (0,2,6)
BATCH_SIZE = 16

def assert_close(actual,expected,label,allowed=None):
    aa=actual if allowed is None else actual[allowed]
    ee=expected if allowed is None else expected[allowed]
    error=float(torch.max(torch.abs(aa-ee)))
    if error>1e-5:
        np.savez_compressed(OUT/'sanity_failure.npz',actual=actual.cpu().numpy(),expected=expected.cpu().numpy())
        dump(OUT/'sanity_failure.json',dict(label=label,error=error,epoch=time.time()))
        raise AssertionError((label,error))
    return error

def stable_seed(*items):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,items)).encode()).digest()[:8],'little')

def canonical_url(url):
    # Exact normalization from research_scope_review/audit_rams_independent.py:url_key.
    p=urlsplit(url); host=(p.hostname or '').casefold();host=host[4:] if host.startswith('www.') else host
    params=sorted((k,v) for k,v in parse_qsl(p.query,keep_blank_values=True)
        if not k.casefold().startswith('utm_') and k.casefold() not in ('fbclid','gclid'))
    return host+p.path.rstrip('/')+('?' + urlencode(params) if params else '')

def check_pair(p,data):
    a=data['arrays'];ra,rb=p['row_indices'];pos=p['role_positions']
    assert p['roles']==sorted(p['roles']) and len(p['gold_spans'])==2
    assert data['queries'][p['query_indices'][0]]['window_rows'].count(ra)==1
    assert data['queries'][p['query_indices'][1]]['window_rows'].count(rb)==1
    assert np.array_equal(a['input_mask'][ra],a['input_mask'][rb])
    outside=np.ones(512,dtype=bool);outside[pos]=False
    assert np.array_equal(a['input_ids'][ra,outside],a['input_ids'][rb,outside])
    assert np.any(a['input_ids'][ra,pos]!=a['input_ids'][rb,pos])
    for field in ('start_word','end_word','word_sentence','start_valid','end_valid'):
        assert np.array_equal(a[field][ra],a[field][rb])
    for span in p['gold_spans']:assert endpoint_tokens(a,ra,span) is not None

def prepare():
    if (OUT/'preparation.json').exists():raise RuntimeError('Already prepared; no silent replacement')
    protocol=read_json(PROTOCOL);dep=protocol['dependencies']
    for name in ('training_protocol','native_screen_protocol','annotation_coverage','annotation_code','train_bank','selected_annotation_pairs'):
        path=ROOT.parent/dep[name];assert sha(path)==dep[name+'_sha256'],name
    # Recompute annotation-only selection instead of trusting a preselected donor file.
    bank=eligible('train');recipients=eligible('dev')
    assert bank==read_lines(ROOT/'cross_story_annotation_bank_train.jsonl')
    stats,selected=annotation_selection(recipients,bank,True)
    assert selected==read_lines(ROOT/'cross_story_annotation_pairs_train_donors_cross_story_answer_surfaces_disjoint.jsonl')
    bmap={x['id']:x for x in bank};rmap={x['id']:x for x in recipients}
    train=load_data('train');dev=load_data('dev');events={x['doc_key']:x for x in dev['events']}
    for p in bank:check_pair(p,train)
    for p in recipients:check_pair(p,dev)
    # If this fails, the existing annotation manifest must be repaired before outputs.
    train_sources={canonical_url(x['source_url']) for x in train['events']}
    dev_sources={canonical_url(x['source_url']) for x in dev['events']}
    assert not train_sources&dev_sources,'Unexpected canonical TRAIN/DEV source overlap'
    pairs=[]
    for s in selected:
        r,d=rmap[s['recipient_id']],bmap[s['donor_id']]
        assert canonical_url(r['source_url'])!=canonical_url(d['source_url'])
        assert r['text_digest']!=d['text_digest'] and not(set(r['surfaces'])&set(d['surfaces']))
        assert (r['event_type'],r['roles'],r['capacity'],r['role_positions'])==(d['event_type'],d['roles'],d['capacity'],d['role_positions'])
        assert (r['order']!=d['order'])==(s['stratum']=='opposite_order')
        words=[w for sent in events[r['doc_key']]['sentences'] for w in sent]
        win=dev['rows'][r['row_indices'][0]]
        visible=' '+' '.join(words[win['start_word']:win['end_word_exclusive']]).casefold()+' '
        for ai,bi in ((0,1),(1,0)):
            directed=f'{r["id"]}::{r["roles"][ai]}=>{r["roles"][bi]}'
            pairs.append(dict(id=directed+f'::stratum={s["stratum"]}::donor={d["id"]}',
                directed_recipient_id=directed,recipient_pair_id=r['id'],donor_pair_id=d['id'],
                stratum=s['stratum'],source_url=r['source_url'],canonical_source_url=canonical_url(r['source_url']),
                donor_source_url=d['source_url'],donor_canonical_source_url=canonical_url(d['source_url']),
                doc_key=r['doc_key'],donor_doc_key=d['doc_key'],event_type=r['event_type'],
                role_a=r['roles'][ai],role_b=r['roles'][bi],role_pair=r['roles'],capacity=r['capacity'],
                row_a=r['row_indices'][ai],row_b=r['row_indices'][bi],
                donor_row_a=d['row_indices'][ai],donor_row_b=d['row_indices'][bi],
                window_index=r['window_index'],donor_window_index=d['window_index'],role_positions=r['role_positions'],
                gold_a=r['gold_spans'][ai],gold_b=r['gold_spans'][bi],
                donor_gold_a=d['gold_spans'][ai],donor_gold_b=d['gold_spans'][bi],
                tokens_a=endpoint_tokens(dev['arrays'],r['row_indices'][ai],r['gold_spans'][ai]),
                tokens_b=endpoint_tokens(dev['arrays'],r['row_indices'][ai],r['gold_spans'][bi]),
                donor_surfaces=[d['surfaces'][ai],d['surfaces'][bi]],
                donor_copy_opportunities=[(' '+d['surfaces'][ai]+' ') in visible,(' '+d['surfaces'][bi]+' ') in visible],
                available_donors=s['available_donors'],recipient_order=r['order'],donor_order=d['order']))
    assert len({p['id'] for p in pairs})==len(pairs)
    present={(s['recipient_id'],s['stratum']) for s in selected}
    excluded=[dict(recipient_pair_id=r['id'],stratum=s,reason='no_eligible_fixed_train_donor')
        for r in recipients for s in ('opposite_order','same_order') if (r['id'],s) not in present]
    dump_lines(OUT/'pairs.jsonl',pairs);dump_lines(OUT/'exclusions.jsonl',excluded)
    coverage=dict(annotation_selected=stats,directed_cases=len(pairs),excluded_unordered_strata=len(excluded),
        fixed_train_bank_unordered_pairs=len(bank),dev_base_unordered_pairs=len(recipients),
        canonical_source_overlap=0,selection_uses_predictions=False,source_split='train',recipient_split='dev')
    files={str(p.relative_to(ROOT)):sha(p) for p in (PROTOCOL,Path(__file__),ROOT/'causal_runner.py',ROOT/'training_runner.py',ROOT/'data/prepared_manifest.json',OUT/'pairs.jsonl',OUT/'exclusions.jsonl')}
    dump(OUT/'preparation.json',dict(created_epoch=time.time(),status='CPU_PREPARED_PENDING_INDEPENDENT_AUDIT',
        hashes=files,coverage=coverage,split='dev',test_neural_inference=False,no_neural_inference=True))
    print(json.dumps(coverage),flush=True)

def padded_rows(rows):return list(rows)+[rows[-1]]*(BATCH_SIZE-len(rows))

@torch.inference_mode()
def ensure_cache(model,data,rows,cache,layers):
    """Cache native query-site states/logits, never choose donors from these outputs."""
    missing=sorted(set(rows)-set(cache))
    role_slots=read_json(ROOT/'data/prepared_manifest.json')['configuration']['query_field_positions']['role']
    for begin in range(0,len(missing),BATCH_SIZE):
        chosen=missing[begin:begin+BATCH_SIZE]
        h=model.encoder(**tensor_inputs(data,padded_rows(chosen)),output_hidden_states=True,return_dict=True)
        z=model.span_head(h.last_hidden_state)
        for i,row in enumerate(chosen):
            pos=[p for p in role_slots if data['arrays']['input_mask'][row,p]]
            cache[row]=dict(logits=z[i].cpu().numpy().copy(),positions=pos,
                states={l:h.hidden_states[l][i,pos].cpu().numpy().copy() for l in layers})

def values_for(ps,rcache,dcache,layer,condition,device='cuda'):
    values=[];norms=[];increments=[];paired=[];token_norms=[]
    for p in ps:
        ra=torch.as_tensor(rcache[p['row_a']]['states'][layer],device=device)
        da=torch.as_tensor(dcache[p['donor_row_a']]['states'][layer],device=device)
        db=torch.as_tensor(dcache[p['donor_row_b']]['states'][layer],device=device)
        delta=db-da;dn=torch.linalg.vector_norm(delta)
        if condition=='same_role':v=da
        elif condition=='cross_role':v=db
        elif condition=='self':v=ra
        elif condition.startswith('random_'):
            seed=int(condition.split('_')[1]);rng=np.random.default_rng(stable_seed(p['directed_recipient_id'],p['donor_pair_id'],p['stratum'],layer,seed))
            noise=torch.from_numpy(rng.standard_normal(tuple(da.shape)).astype(np.float32)).to(device)
            noise=noise*(dn/torch.linalg.vector_norm(noise).clamp_min(1e-30));v=da+noise
            assert torch.allclose(torch.linalg.vector_norm(noise),dn,rtol=2e-5,atol=2e-5)
        else:raise ValueError(condition)
        values.append(v);norms.append(float(torch.linalg.vector_norm(v-ra)))
        increments.append(float(torch.linalg.vector_norm(v-da)));paired.append(float(dn))
        per=np.zeros(8,dtype=np.float32);per[:len(v)]=torch.linalg.vector_norm(v-ra,dim=-1).cpu().numpy();token_norms.append(per)
    return values,np.asarray(norms),np.asarray(increments),np.asarray(paired),np.stack(token_norms)

@torch.inference_mode()
def run():
    if (OUT/'execution.json').exists():raise RuntimeError('Already started; preserve outputs before a documented rerun')
    prep=read_json(OUT/'preparation.json')
    for relative,digest in prep['hashes'].items():assert sha(ROOT/relative)==digest,relative
    protocol=read_json(PROTOCOL);summary=read_json(ROOT/'results/summary.json');assert summary['pilot_gate']['passed']
    native=read_json(ROOT/'results/causal_dev/summary.json')
    assert native['passed_development_gate'] and native['selected_internal_layer']==protocol['entry_conditions']['inherited_internal_layer']==2
    assert tuple(protocol['entry_conditions']['execution_layers'])==LAYERS
    selected=summary['selected']['full'];path=selected['checkpoint']['path'];assert sha(path)==selected['checkpoint']['sha256']
    dev,train=load_data('dev'),load_data('train');pairs=read_lines(OUT/'pairs.jsonl')
    model=SpanModel(read_json(ROOT/'protocol.json')['models']['pretrained_path']).to('cuda').eval()
    model.load_state_dict(load_file(path));before=state_hash(model)
    dump(OUT/'execution.json',dict(started_epoch=time.time(),preparation_sha256=sha(OUT/'preparation.json'),
        checkpoint=selected['checkpoint'],threshold=selected['threshold'],inherited_layer=2,layers=list(LAYERS),
        native_selection_sha256=sha(ROOT/'results/causal_dev/summary.json'),protocol_sha256=sha(PROTOCOL),
        conditions=list(CONDITIONS),random_seeds=list(SEEDS),batch_size=BATCH_SIZE,precision='FP32',
        fixed_train_donor_bank=True,recipient_split='dev',test_inference=False,model_state_before=before))
    (OUT/'raw').mkdir(parents=True,exist_ok=True);rcache={};dcache={};errors=[]
    for begin in range(0,len(pairs),BATCH_SIZE):
        real=pairs[begin:begin+BATCH_SIZE];n=len(real);ps=real+[real[-1]]*(BATCH_SIZE-n)
        ensure_cache(model,dev,[p[x] for p in ps for x in ('row_a','row_b')],rcache,LAYERS)
        ensure_cache(model,train,[p[x] for p in ps for x in ('donor_row_a','donor_row_b')],dcache,LAYERS)
        ia=tensor_inputs(dev,[p['row_a'] for p in ps]);pos=[p['role_positions'] for p in ps]
        za=torch.as_tensor(np.stack([rcache[p['row_a']]['logits'] for p in ps]),device='cuda')
        zb=torch.as_tensor(np.stack([rcache[p['row_b']]['logits'] for p in ps]),device='cuda')
        hook=model.encoder.embeddings.register_forward_hook(lambda m,args,out:out)
        try:replay=model(**ia)
        finally:hook.remove()
        errors.append(assert_close(replay,za,'identity_replay'))
        logits=np.empty((len(LAYERS),len(CONDITIONS),n,512,4),dtype=np.float32)
        norms=np.zeros((len(LAYERS),len(CONDITIONS),n),dtype=np.float32);increments=norms.copy()
        token_norms=np.zeros((len(LAYERS),len(CONDITIONS),n,8),dtype=np.float32)
        paired=np.zeros((len(LAYERS),n),dtype=np.float32);restores=[]
        for li,layer in enumerate(LAYERS):
            logits[li,0]=za[:n].cpu().numpy();logits[li,1]=zb[:n].cpu().numpy()
            module=model.encoder.embeddings if layer==0 else model.encoder.transformer.layer[layer-1]
            for ci,condition in enumerate(CONDITIONS[2:],2):
                values,nn,inc,dd,tn=values_for(ps,rcache,dcache,layer,condition)
                hook=module.register_forward_hook(lambda m,args,out,p=pos,v=values:patch_output(out,p,v))
                try:z=model(**ia)
                finally:hook.remove()
                logits[li,ci]=z[:n].cpu().numpy();norms[li,ci]=nn[:n];increments[li,ci]=inc[:n]
                paired[li]=dd[:n];token_norms[li,ci]=tn[:n]
                if condition=='self':errors.append(assert_close(z,za,f'self_{layer}'))
                if layer==0 and condition in ('same_role','cross_role'):
                    errors.append(assert_close(z,za if condition=='same_role' else zb,f'embedding_{condition}'))
                if layer==6:
                    allowed=torch.as_tensor(dev['arrays']['start_valid'][[p['row_a'] for p in ps]]|dev['arrays']['end_valid'][[p['row_a'] for p in ps]],device='cuda').bool()
                    errors.append(assert_close(z,za,f'last_layer_{condition}',allowed))
            restore=model(**ia);errors.append(assert_close(restore,za,f'restore_{layer}'));restores.append(restore[:n].cpu().numpy())
        donor_logits=np.stack([[dcache[p['donor_row_a']]['logits'],dcache[p['donor_row_b']]['logits']] for p in real])
        raw=OUT/'raw'/f'batch_{begin:05d}.npz'
        np.savez_compressed(raw,logits=logits,replacement_norms=norms,increment_from_da_norms=increments,
            paired_role_delta_norms=paired,per_token_replacement_norms=token_norms,
            replay=replay[:n].cpu().numpy(),restores=np.stack(restores),donor_natural_logits=donor_logits,
            pair_indices=np.arange(begin,begin+n))
        dump(raw.with_suffix('.json'),dict(ids=[p['id'] for p in real],sha256=sha(raw)))
        if begin%160==0:
            status=dict(event='cross_story_progress',completed=begin+n,total=len(pairs),cached_recipient_rows=len(rcache),cached_donor_rows=len(dcache),epoch=time.time())
            dump(OUT/'status.json',status);print(json.dumps(status),flush=True)
    after=state_hash(model);assert after==before
    dump(OUT/'completion.json',dict(status='RAW_COMPLETE_PENDING_ANALYSIS_AND_INDEPENDENT_AUDIT',completed_epoch=time.time(),
        cases=len(pairs),max_sanity_logit_error=max(errors),model_state_before=before,model_state_after=after,
        cached_recipient_rows=len(rcache),cached_donor_rows=len(dcache),test_inference=False))

def counter_equal(a,b):return Counter(map(tuple,a))==Counter(map(tuple,b))

STAT_NAMES=('role_margin','specificity_margin','same_role_A_retention','cross_B_rate','same_B_rate','random_B_rate','cross_minus_same_B','cross_minus_random_B','cross_A_retention','natural_A_B_rate','cross_minus_natural_B')

def vector(record):
    c=record['conditions'];m=lambda name:c[name]['margin'];randm=np.mean([m(f'random_{s}') for s in SEEDS]);randb=np.mean([c[f'random_{s}']['B_exact'] for s in SEEDS])
    cb=c['cross_role']['B_exact'];sb=c['same_role']['B_exact'];nb=c['natural_a']['B_exact']
    return np.array([m('cross_role')-m('same_role'),m('cross_role')-randm,c['same_role']['A_exact'],cb,sb,randb,cb-sb,cb-randb,c['cross_role']['A_exact'],nb,cb-nb],dtype=float)

def grouped_bootstrap(values,urls):
    groups=sorted(set(urls));lookup={u:i for i,u in enumerate(groups)};gi=np.array([lookup[u] for u in urls])
    sums=np.zeros((len(groups),values.shape[1]));counts=np.bincount(gi,minlength=len(groups));np.add.at(sums,gi,values)
    rng=np.random.default_rng(1729);draws=rng.integers(len(groups),size=(2000,len(groups)))
    return sums[draws].sum(1)/counts[draws].sum(1)[:,None]

def describe(records,name=None,bootstrap=False):
    if not records:return dict(count=0,recipient_source_urls=0,metrics=None)
    v=np.stack([vector(r) for r in records]);m=v.mean(0)
    out=dict(count=len(records),recipient_source_urls=len({r['source_url'] for r in records}),
        donor_source_urls=len({r['donor_source_url'] for r in records}),metrics=dict(zip(STAT_NAMES,map(float,m))))
    out['conditions']={c:{field:float(np.mean([r['conditions'][c][field] for r in records])) for field in
        ('A_exact','B_exact','B_inclusion','null_prediction','not_target_nonempty','replacement_norm','increment_from_da_norm','donor_surface_copy')}
        for c in CONDITIONS}
    out['donor_both_naturally_correct_fraction']=float(np.mean([r['donor_both_correct'] for r in records]))
    out['copy_opportunity_cases']=sum(any(r['copy_opportunities']) for r in records)
    if bootstrap:
        samples=grouped_bootstrap(v,[r['source_url'] for r in records]);out['conditional_ci95']={k:np.quantile(samples[:,j],[.025,.975]).tolist() for j,k in enumerate(STAT_NAMES)}
        out['bootstrap_replicates']=2000;out['conditional_on_fixed_train_bank']=True
        np.savez_compressed(OUT/f'bootstrap_{name}.npz',samples=samples,metric_names=np.array(STAT_NAMES))
    return out

def analyze():
    assert (OUT/'completion.json').exists()
    execution=read_json(OUT/'execution.json');threshold=execution['threshold'];pairs=read_lines(OUT/'pairs.jsonl')
    dev,train=load_data('dev'),load_data('train');events={e['doc_key']:e for e in dev['events']};records=[];sanity_decodes=0;seen=[]
    for path in sorted((OUT/'raw').glob('batch_*.npz')):
        meta=read_json(path.with_suffix('.json'));assert sha(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as f:raw={key:f[key] for key in f.files}
        seen.extend(map(int,raw['pair_indices']))
        z=raw['logits']
        for j,idx in enumerate(raw['pair_indices']):
            p=pairs[int(idx)];assert p['id']==meta['ids'][j]
            na=decoded(z[0,0,j],dev,p,threshold);nb=decoded(z[0,1,j],dev,p,threshold)
            both=counter_equal(na,[p['gold_a']]) and counter_equal(nb,[p['gold_b']])
            dp=dict(row_a=p['donor_row_a'],capacity=p['capacity']);da=decoded(raw['donor_natural_logits'][j,0],train,dp,threshold)
            dp['row_a']=p['donor_row_b'];db=decoded(raw['donor_natural_logits'][j,1],train,dp,threshold)
            donor_both=counter_equal(da,[p['donor_gold_a']]) and counter_equal(db,[p['donor_gold_b']])
            assert counter_equal(decoded(raw['replay'][j],dev,p,threshold),na);sanity_decodes+=1
            words=[w for sent in events[p['doc_key']]['sentences'] for w in sent]
            for li,layer in enumerate(LAYERS):
                assert counter_equal(decoded(raw['restores'][li,j],dev,p,threshold),na);sanity_decodes+=1
                conditions={}
                for ci,c in enumerate(CONDITIONS):
                    pred=decoded(z[li,ci,j],dev,p,threshold);sa=span_score(z[li,ci,j],p['tokens_a']);sb=span_score(z[li,ci,j],p['tokens_b'])
                    if c=='self' or (layer==6 and ci>=2) or (layer==0 and c=='same_role'):
                        assert counter_equal(pred,na);sanity_decodes+=1
                    if layer==0 and c=='cross_role':assert counter_equal(pred,nb);sanity_decodes+=1
                    conditions[c]=dict(score_a=sa,score_b=sb,margin=sb-sa,prediction=pred,
                        A_exact=counter_equal(pred,[p['gold_a']]),B_exact=counter_equal(pred,[p['gold_b']]),
                        B_inclusion=p['gold_b'] in pred,null_prediction=len(pred)==0,
                        not_target_nonempty=bool(pred) and not counter_equal(pred,[p['gold_b']]),
                        donor_surface_copy=any(surface(words,span) in p['donor_surfaces'] for span in pred),
                        replacement_norm=float(raw['replacement_norms'][li,ci,j]),increment_from_da_norm=float(raw['increment_from_da_norms'][li,ci,j]))
                records.append(dict(pair_index=int(idx),id=p['id'],directed_recipient_id=p['directed_recipient_id'],stratum=p['stratum'],layer=layer,
                    source_url=p['canonical_source_url'],donor_source_url=p['donor_canonical_source_url'],role_pair=p['role_pair'],
                    event_type=p['event_type'],role_a=p['role_a'],role_b=p['role_b'],natural_both_correct=both,donor_both_correct=donor_both,
                    donor_natural_predictions=[da,db],copy_opportunities=p['donor_copy_opportunities'],
                    paired_role_delta_norm=float(raw['paired_role_delta_norms'][li,j]),conditions=conditions))
    assert sorted(seen)==list(range(len(pairs))),'Raw batches must contain each prepared pair index exactly once'
    dump_lines(OUT/'per_case_metrics.jsonl',records)
    summaries={}
    for layer in LAYERS:
        summaries[str(layer)]={}
        for stratum in ('opposite_order','same_order'):
            sub=[r for r in records if r['layer']==layer and r['stratum']==stratum];both=[r for r in sub if r['natural_both_correct']]
            summaries[str(layer)][stratum]=dict(all_eligible=describe(sub,f'{layer}_{stratum}_all',layer==2),
                recipient_both_correct=describe(both,f'{layer}_{stratum}_both',layer==2),
                both_correct_fraction=len(both)/len(sub) if sub else None)
    internal=[r for r in records if r['layer']==2];strata={}
    for field in ('role_pair','event_type','role_a'):
        groups=defaultdict(list)
        for r in internal:groups[(r['stratum'],json.dumps(r[field],ensure_ascii=False))].append(r)
        strata[field]={f'{key[0]}::{key[1]}':dict(all_eligible=describe(rows),recipient_both_correct=describe([r for r in rows if r['natural_both_correct']])) for key,rows in groups.items()}
    fixed={}
    for roles in (('origin','destination'),('giver','recipient'),('communicator','recipient')):
        fixed['|'.join(sorted(roles))]={s:describe([r for r in internal if set(r['role_pair'])==set(roles) and r['stratum']==s]) for s in ('opposite_order','same_order')}
    strata['fixed_descriptive_role_pairs']=fixed;dump(OUT/'descriptive_strata.json',strata)
    matched=defaultdict(dict)
    for r in internal:matched[r['directed_recipient_id']][r['stratum']]=r
    matched=[v for v in matched.values() if len(v)==2]
    order_comparison=dict(count=len(matched),metrics=None)
    if matched:
        values=np.stack([vector(v['opposite_order'])-vector(v['same_order']) for v in matched]);urls=[v['opposite_order']['source_url'] for v in matched]
        samples=grouped_bootstrap(values,urls);order_comparison.update(recipient_source_urls=len(set(urls)),
            metrics=dict(zip(STAT_NAMES,map(float,values.mean(0)))),conditional_ci95={k:np.quantile(samples[:,j],[.025,.975]).tolist() for j,k in enumerate(STAT_NAMES)})
        np.savez_compressed(OUT/'bootstrap_matched_order_difference.npz',samples=samples,metric_names=np.array(STAT_NAMES))
    policy=read_json(PROTOCOL)['decision'];primary=summaries['2']['opposite_order'];a=primary['all_eligible'];b=primary['recipient_both_correct'];bm=b['metrics'];am=a['metrics']
    gates=dict(support_directions=b['count']>=policy['minimum_both_correct_directed_cases'],
        support_recipient_urls=b['recipient_source_urls']>=policy['minimum_both_correct_recipient_source_urls'],
        same_role_retains_A=bm is not None and bm['same_role_A_retention']>=policy['minimum_same_role_A_retention'],
        B_gain_vs_same_role=bm is not None and bm['cross_minus_same_B']>=policy['minimum_exact_B_gain_cross_role_minus_same_role'],
        B_gain_vs_random=bm is not None and bm['cross_minus_random_B']>=policy['minimum_exact_B_gain_cross_role_minus_random'],
        all_role_margin_positive=am is not None and am['role_margin']>0,
        all_specificity_margin_positive=am is not None and am['specificity_margin']>0)
    donor_reuse=Counter(p['donor_pair_id'] for p in pairs)
    result=dict(status='DEV_ANALYSIS_PENDING_INDEPENDENT_AUDIT',layers=summaries,inherited_layer=2,
        coverage=read_json(OUT/'preparation.json')['coverage'],matched_order_difference=order_comparison,
        decision=dict(passed=all(gates.values()),gates=gates),decoded_sanity_checks=sanity_decodes,
        donor_reuse_histogram=dict(sorted(Counter(donor_reuse.values()).items())),maximum_donor_reuse_directions=max(donor_reuse.values(),default=0),
        test_inference=False,confirmatory=False,conditional_on_fixed_train_bank=True,
        limitations=['TRAIN donors were seen in training; uncertainty is conditional on the fixed bank and assignment.',
            'Role-word, answer-type and event-schema cues remain possible; opposite answer order does not remove NER shortcuts.',
            'Conditional both-correct success is not overall extraction accuracy; all eligible results remain primary.',
            'Same-role retention and paired donor controls limit disruption explanations without isolating a unique abstract role variable.'])
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)

def self_check():
    assert canonical_url('https://www.Example.com/a/?utm_x=1&b=2')=='example.com/a?b=2'
    assert counter_equal([[1,2],[1,2]],[[1,2],[1,2]]) and not counter_equal([[1,2]],[[1,2],[1,2]])
    v=np.array([[1.,2.],[3.,4.],[5.,6.]])
    samples=grouped_bootstrap(v,['one','one','two']);assert samples.shape==(2000,2) and np.isfinite(samples).all()
    # CPU tensor control verifies norm is D_B-D_A, not D_B-recipient.
    p=dict(row_a=0,donor_row_a=0,donor_row_b=1,directed_recipient_id='R:A>B',donor_pair_id='D',stratum='opposite_order')
    r={0:dict(states={2:np.zeros((2,7),dtype=np.float32)})}
    d={0:dict(states={2:np.ones((2,7),dtype=np.float32)*10}),1:dict(states={2:np.ones((2,7),dtype=np.float32)*11})}
    vals,_,inc,pair,_=values_for([p],r,d,2,'random_103',device='cpu')
    assert np.allclose(inc,pair,rtol=2e-5,atol=2e-5) and np.isclose(pair[0],np.sqrt(14))
    print(json.dumps(dict(status='CPU_SELF_CHECK_PASS',no_neural_inference=True)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run','analyze','self-check'))
    args=parser.parse_args();{'prepare':prepare,'run':run,'analyze':analyze,'self-check':self_check}[args.stage]()
