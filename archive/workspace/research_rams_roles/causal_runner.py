"""Native-state role-query interventions. DEV selection only; no weight training."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import json
import time
import numpy as np
import torch
from safetensors.torch import load_file
from prepare_data import ROOT, dump, dump_lines, read_json, read_lines, sha
from training_runner import SpanModel, load_data, best_span, state_hash

OUT = ROOT / 'results/causal_dev'
RANDOM_SEEDS = (103, 211, 307, 401)
CONDITIONS = ('natural_a', 'natural_b', 'query', 'self', 'context') + tuple(f'random_{s}' for s in RANDOM_SEEDS)

def stable_seed(*items):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, items)).encode()).digest()[:8], 'little')

def endpoint_tokens(arrays, row, span):
    starts = np.flatnonzero(arrays['start_word'][row] == span[0])
    ends = np.flatnonzero(arrays['end_word'][row] == span[1])
    if len(starts) != 1 or len(ends) != 1: return None
    return [int(starts[0]), int(ends[0])]

def build_pairs(data):
    arrays = data['arrays']; qs = data['queries']; events = {e['doc_key']: e for e in data['events']}
    role_positions = read_json(ROOT/'data/prepared_manifest.json')['configuration']['query_field_positions']['role']
    bydoc = defaultdict(list)
    for qi, q in enumerate(qs):
        if len(q['gold_spans']) == 1: bydoc[q['doc_key']].append(qi)
    pairs = []; exclusions = Counter(); excluded_records=[]; candidates = 0
    for doc in sorted(bydoc):
        bydoc[doc].sort(key=lambda qi:qs[qi]['role'])
        for ai in bydoc[doc]:
            for bi in bydoc[doc]:
                if ai == bi: continue
                qa, qb = qs[ai], qs[bi]; ga, gb = qa['gold_spans'][0], qb['gold_spans'][0]
                if not (ga[1] < gb[0] or gb[1] < ga[0]): continue
                candidates += 1
                def exclude(reason):
                    exclusions[reason]+=1
                    excluded_records.append(dict(query_a=qa['id'],query_b=qb['id'],reason=reason))
                if qa['capacity'] != qb['capacity']:
                    exclude('different_capacity'); continue
                ar = {data['rows'][r]['window_index']: r for r in qa['window_rows']}
                br = {data['rows'][r]['window_index']: r for r in qb['window_rows']}
                chosen = None
                for wi in sorted(set(ar) & set(br)):
                    ra, rb = ar[wi], br[wi]
                    ta, tb = endpoint_tokens(arrays, ra, ga), endpoint_tokens(arrays, ra, gb)
                    if ta is not None and tb is not None:
                        chosen = (wi, ra, rb, ta, tb); break
                if chosen is None:
                    exclude('no_common_full_gold_window'); continue
                wi, ra, rb, ta, tb = chosen
                if not np.array_equal(arrays['input_mask'][ra], arrays['input_mask'][rb]):
                    exclude('different_role_length_or_mask'); continue
                outside = np.ones(512, dtype=bool); outside[role_positions] = False
                assert np.array_equal(arrays['input_ids'][ra][outside], arrays['input_ids'][rb][outside])
                for field in ('start_word','end_word','word_sentence','start_valid','end_valid'):
                    assert np.array_equal(arrays[field][ra], arrays[field][rb]), field
                pos = [p for p in role_positions if arrays['input_mask'][ra,p]]
                assert pos and np.any(arrays['input_ids'][ra,pos] != arrays['input_ids'][rb,pos])
                forbidden = set(range(ta[0],ta[1]+1)) | set(range(tb[0],tb[1]+1))
                trigger=events[doc]['trigger']
                for word in range(trigger[0],trigger[1]+1):
                    tt=endpoint_tokens(arrays,ra,[word,word])
                    if tt: forbidden.update(range(tt[0],tt[1]+1))
                candidates_pos = [p for p in range(64,512) if arrays['word_sentence'][ra,p] >= 0 and p not in forbidden]
                candidates_pos.sort(key=lambda p: (stable_seed(doc,wi,min(ai,bi),max(ai,bi),'control',p),p))
                if len(candidates_pos) < len(pos):
                    exclude('insufficient_control_tokens'); continue
                controls = sorted(candidates_pos[:len(pos)])
                pairs.append(dict(id=f'{qa["id"]}=>{qb["role"]}::window={wi}',doc_key=doc,source_url=qa['source_url'],
                    event_type=qa['event_type'],query_a=ai,query_b=bi,row_a=ra,row_b=rb,role_a=qa['role'],role_b=qb['role'],
                    capacity=qa['capacity'],window_index=wi,gold_a=ga,gold_b=gb,tokens_a=ta,tokens_b=tb,
                    role_positions=pos,control_positions=controls))
    assert len({p['id'] for p in pairs})==len(pairs)
    return pairs,dict(original_directed_nonoverlap_single_gold_pairs=candidates,eligible_directed_pairs=len(pairs),
        eligible_events=len({p['doc_key'] for p in pairs}),eligible_urls=len({p['source_url'] for p in pairs}),
        excluded=dict(exclusions),excluded_records=excluded_records,eligibility_uses_predictions=False)

def prepare():
    if (OUT/'preparation.json').exists(): raise RuntimeError('Causal preparation already exists')
    read_json(ROOT/'causal_protocol.json')
    data=load_data('dev'); pairs,coverage=build_pairs(data)
    excluded=coverage.pop('excluded_records');dump_lines(OUT/'excluded_pairs.jsonl',excluded)
    dump_lines(OUT/'pairs.jsonl',pairs)
    dump(OUT/'preparation.json',dict(created_epoch=time.time(),protocol_sha256=sha(ROOT/'causal_protocol.json'),
        runner_sha256=sha(Path(__file__)),training_runner_sha256=sha(ROOT/'training_runner.py'),
        prepared_data_sha256=sha(ROOT/'data/prepared_manifest.json'),pairs_sha256=sha(OUT/'pairs.jsonl'),
        excluded_pairs_sha256=sha(OUT/'excluded_pairs.jsonl'),
        coverage=coverage,split='dev',no_neural_inference=True))
    print(json.dumps(coverage),flush=True)

def patch_output(output, positions, values):
    h=output if isinstance(output,torch.Tensor) else output[0]
    new=h.clone()
    for i,pos in enumerate(positions): new[i,pos,:]=values[i]
    return new if isinstance(output,torch.Tensor) else (new,)+output[1:]

def tensor_inputs(data, rows, device='cuda'):
    return dict(input_ids=torch.as_tensor(data['arrays']['input_ids'][rows],device=device,dtype=torch.long),
        attention_mask=torch.as_tensor(data['arrays']['input_mask'][rows],device=device,dtype=torch.long))

def intervention_values(ha,hb,pairs,layer,condition):
    positions=[p['control_positions'] if condition=='context' else p['role_positions'] for p in pairs]
    values=[];norms=[];target_norms=[]
    for i,(pair,pos) in enumerate(zip(pairs,positions)):
        rp=pair['role_positions']; qdelta=hb[i,rp,:]-ha[i,rp,:]
        target_norm=float(torch.linalg.vector_norm(qdelta))
        if condition in ('query','context'): value=hb[i,pos,:]
        elif condition=='self': value=ha[i,pos,:]
        elif condition.startswith('random_'):
            rng=np.random.default_rng(stable_seed(pair['id'],layer,int(condition.split('_')[1])))
            noise=torch.from_numpy(rng.standard_normal((len(pos),ha.shape[-1])).astype(np.float32)).to(ha.device)
            noise=noise*(target_norm/torch.linalg.vector_norm(noise).clamp_min(1e-30))
            value=ha[i,pos,:]+noise
        else: raise ValueError(condition)
        norms.append(float(torch.linalg.vector_norm(value-ha[i,pos,:])));target_norms.append(target_norm);values.append(value)
    return positions,values,norms,target_norms

def assert_close(actual,expected,label,allowed=None):
    aa=actual if allowed is None else actual[allowed]
    ee=expected if allowed is None else expected[allowed]
    error=float(torch.max(torch.abs(aa-ee)))
    if error>1e-5:
        np.savez_compressed(OUT/'sanity_failure.npz',actual=actual.cpu().numpy(),expected=expected.cpu().numpy())
        dump(OUT/'sanity_failure.json',dict(label=label,error=error,epoch=time.time()))
        raise AssertionError((label,error))
    return error

@torch.inference_mode()
def run():
    if (OUT/'execution.json').exists(): raise RuntimeError('Causal screen already started; no silent rerun')
    prep=read_json(OUT/'preparation.json')
    assert sha(ROOT/'causal_protocol.json')==prep['protocol_sha256']
    assert sha(Path(__file__))==prep['runner_sha256']
    assert sha(OUT/'pairs.jsonl')==prep['pairs_sha256']
    assert sha(ROOT/'training_runner.py')==prep['training_runner_sha256']
    assert sha(ROOT/'data/prepared_manifest.json')==prep['prepared_data_sha256']
    summary=read_json(ROOT/'results/summary.json'); assert summary['pilot_gate']['passed']
    selected=summary['selected']['full']; data=load_data('dev');pairs=read_lines(OUT/'pairs.jsonl')
    path=selected['checkpoint']['path'];assert sha(path)==selected['checkpoint']['sha256']
    model=SpanModel(read_json(ROOT/'protocol.json')['models']['pretrained_path']).to('cuda').eval()
    model.load_state_dict(load_file(path));before=state_hash(model)
    dump(OUT/'execution.json',dict(started_epoch=time.time(),preparation_sha256=sha(OUT/'preparation.json'),
        checkpoint=selected['checkpoint'],threshold=selected['threshold'],conditions=list(CONDITIONS),layers=list(range(7)),
        batch_size=16,precision='FP32',seed=17,split='dev',test_inference=False,model_state_before=before,
        modules=['encoder.embeddings']+[f'encoder.transformer.layer.{i}' for i in range(6)],
        hidden_states_retained=False,hidden_states_recomputable=True))
    (OUT/'raw').mkdir(exist_ok=True,parents=True); sanity=[]
    for start in range(0,len(pairs),16):
        ps=pairs[start:start+16]; ia=tensor_inputs(data,[p['row_a'] for p in ps]);ib=tensor_inputs(data,[p['row_b'] for p in ps])
        a=model.encoder(**ia,output_hidden_states=True,return_dict=True)
        b=model.encoder(**ib,output_hidden_states=True,return_dict=True)
        za=model.span_head(a.last_hidden_state);zb=model.span_head(b.last_hidden_state)
        identity=model.encoder.embeddings.register_forward_hook(lambda m,args,out:out)
        try: replay=model(**ia)
        finally: identity.remove()
        sanity.append(assert_close(replay,za,'identity_hook_replay'))
        logs=np.empty((7,len(CONDITIONS),len(ps),512,4),dtype=np.float32)
        changes=np.zeros((7,len(CONDITIONS),len(ps)),dtype=np.float32)
        per_token_norms=np.zeros((7,len(CONDITIONS),len(ps),8),dtype=np.float32)
        targets=np.zeros((7,len(ps)),dtype=np.float32)
        restores=[]
        for layer in range(7):
            logs[layer,0]=za.cpu().numpy();logs[layer,1]=zb.cpu().numpy()
            module=model.encoder.embeddings if layer==0 else model.encoder.transformer.layer[layer-1]
            for ci,condition in enumerate(CONDITIONS[2:],2):
                positions,values,norms,tn=intervention_values(a.hidden_states[layer],b.hidden_states[layer],ps,layer,condition)
                hook=module.register_forward_hook(lambda m,args,out,p=positions,v=values:patch_output(out,p,v))
                try: z=model(**ia)
                finally: hook.remove()
                logs[layer,ci]=z.cpu().numpy();changes[layer,ci]=norms;targets[layer]=tn
                for i,(pos,value) in enumerate(zip(positions,values)):
                    per_token_norms[layer,ci,i,:len(pos)]=torch.linalg.vector_norm(value-a.hidden_states[layer][i,pos,:],dim=-1).cpu().numpy()
                if condition=='self':
                    sanity.append(assert_close(z,za,f'self_{layer}'))
                if condition=='query' and layer==0:
                    sanity.append(assert_close(z,zb,'embedding_equivalence'))
                if condition=='query' and layer==6:
                    allowed=torch.as_tensor(data['arrays']['start_valid'][[p['row_a'] for p in ps]] | data['arrays']['end_valid'][[p['row_a'] for p in ps]],device=z.device).bool()
                    sanity.append(assert_close(z,za,'last_query_no_output_path',allowed))
                if condition.startswith('random_'): assert np.allclose(norms,tn,rtol=2e-5,atol=2e-5)
            restore=model(**ia);sanity.append(assert_close(restore,za,f'restore_{layer}'));restores.append(restore.cpu().numpy())
        raw=OUT/'raw'/f'batch_{start:05d}.npz'
        np.savez_compressed(raw,logits=logs,delta_norms=changes,per_token_norms=per_token_norms,query_delta_norms=targets,
            replay=replay.cpu().numpy(),restores=np.stack(restores),pair_indices=np.arange(start,start+len(ps)))
        dump(raw.with_suffix('.json'),dict(ids=[p['id'] for p in ps],sha256=sha(raw)))
        if start%160==0:
            status=dict(event='causal_progress',completed=start+len(ps),total=len(pairs),epoch=time.time())
            dump(OUT/'status.json',status);print(json.dumps(status),flush=True)
    after=state_hash(model);assert after==before
    dump(OUT/'completion.json',dict(completed_epoch=time.time(),status='RAW_COMPLETE_PENDING_ANALYSIS_AND_INDEPENDENT_AUDIT',
        pairs=len(pairs),max_sanity_logit_error=max(sanity),model_state_before=before,model_state_after=after,test_inference=False))

def decoded(z,data,pair,threshold):
    row=pair['row_a'];a=data['arrays']
    candidates=[best_span(z,a['start_word'][row],a['end_word'][row],k,a['word_sentence'][row]) for k in (0,1)]
    candidates.sort(key=lambda c:(-c['score'],c['start_word'],c['end_word'],c['slot']))
    return [[c['start_word'],c['end_word']] for c in candidates if c['score']>threshold][:pair['capacity']]

def span_score(z,tokens):
    s,e=tokens
    return max(float(z[s,2*k])+float(z[e,2*k+1])-float(z[0,2*k])-float(z[0,2*k+1]) for k in (0,1))

def analyze():
    assert (OUT/'completion.json').exists()
    pairs=read_lines(OUT/'pairs.jsonl'); data=load_data('dev');execution=read_json(OUT/'execution.json');threshold=execution['threshold']
    rows=[];seen=[]
    for path in sorted((OUT/'raw').glob('batch_*.npz')):
        meta=read_json(path.with_suffix('.json'));assert sha(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as f:
            z=f['logits'];indices=f['pair_indices'];norms=f['delta_norms'];targetnorms=f['query_delta_norms'];replay=f['replay'];restores=f['restores']
        for j,idx in enumerate(indices):
            seen.append(int(idx))
            p=pairs[int(idx)]; assert p['id']==meta['ids'][j]
            na=decoded(z[0,0,j],data,p,threshold);nb=decoded(z[0,1,j],data,p,threshold)
            both=na==[p['gold_a']] and nb==[p['gold_b']]
            assert decoded(replay[j],data,p,threshold)==na
            assert decoded(z[0,2,j],data,p,threshold)==nb
            assert decoded(z[6,2,j],data,p,threshold)==na
            for layer in range(7):
                assert decoded(restores[layer,j],data,p,threshold)==na
                assert decoded(z[layer,3,j],data,p,threshold)==na
                for ci,condition in enumerate(CONDITIONS):
                    zz=z[layer,ci,j];pred=decoded(zz,data,p,threshold)
                    rows.append(dict(pair_index=int(idx),id=p['id'],source_url=p['source_url'],layer=layer,condition=condition,
                        score_a=span_score(zz,p['tokens_a']),score_b=span_score(zz,p['tokens_b']),prediction=pred,
                        donor_exact=pred==[p['gold_b']],recipient_exact=pred==[p['gold_a']],natural_both_correct=both,
                        donor_inclusion=p['gold_b'] in pred,null_prediction=not pred,
                        extra_or_wrong=bool(pred) and pred!=[p['gold_b']],
                        donor_natural_output_match=pred==nb,delta_norm=float(norms[layer,ci,j]),query_delta_norm=float(targetnorms[layer,j])))
    assert sorted(seen)==list(range(len(pairs))), 'Raw pair indices must cover exactly once'
    dump_lines(OUT/'per_pair_metrics.jsonl',rows)
    by=defaultdict(dict)
    for r in rows:by[(r['pair_index'],r['layer'])][r['condition']]=r
    layer_summaries=[]
    for layer in range(7):
        selected=[by[(i,layer)] for i in range(len(pairs))];both=[r for r in selected if r['natural_a']['natural_both_correct']]
        def describe(records,bootstrap=True):
            if not records:return None
            values=[]
            for r in records:
                margin=lambda k:r[k]['score_b']-r[k]['score_a']
                random_margin=np.mean([margin(f'random_{s}') for s in RANDOM_SEEDS])
                random_hit=np.mean([r[f'random_{s}']['donor_exact'] for s in RANDOM_SEEDS])
                values.append([margin('query')-margin('natural_a'),margin('query')-random_margin,
                    r['query']['donor_exact'],r['natural_a']['donor_exact'],random_hit,
                    r['context']['donor_exact'],margin('query')-margin('context')])
            v=np.asarray(values,dtype=float);m=v.mean(0)
            result=dict(count=len(v),query_delta_margin=float(m[0]),query_minus_random_margin=float(m[1]),
                query_donor_exact_rate=float(m[2]),natural_a_donor_exact_rate=float(m[3]),random_donor_exact_rate=float(m[4]),
                context_donor_exact_rate=float(m[5]),query_minus_context_margin=float(m[6]),
                query_minus_natural_donor_rate=float(m[2]-m[3]),query_minus_random_donor_rate=float(m[2]-m[4]))
            result['conditions']={c:{name:float(np.mean([r[c][name] for r in records])) for name in (
                'donor_exact','recipient_exact','donor_inclusion','null_prediction','extra_or_wrong','donor_natural_output_match','delta_norm')}
                for c in CONDITIONS}
            if bootstrap:
                urls=sorted({r['natural_a']['source_url'] for r in records});lookup={u:i for i,u in enumerate(urls)}
                gi=np.asarray([lookup[r['natural_a']['source_url']] for r in records]);gs=np.zeros((len(urls),7));gc=np.bincount(gi,minlength=len(urls))
                np.add.at(gs,gi,v);rng=np.random.default_rng(1729);draws=rng.integers(len(urls),size=(2000,len(urls)))
                means=gs[draws].sum(1)/gc[draws].sum(1)[:,None]
                stat={'query_delta_margin':means[:,0],'query_minus_random_margin':means[:,1],
                    'query_donor_exact_rate':means[:,2],'query_minus_natural_donor_rate':means[:,2]-means[:,3],
                    'query_minus_random_donor_rate':means[:,2]-means[:,4],'query_minus_context_margin':means[:,6]}
                result['source_url_bootstrap_ci95']={name:np.quantile(vals,[.025,.975]).tolist() for name,vals in stat.items()}
                result['bootstrap_groups']=len(urls);result['bootstrap_replicates']=2000
            return result
        a=describe(selected);b=describe(both)
        layer_summaries.append(dict(layer=layer,all_eligible=a,both_correct=b,
            both_correct_urls=len({r['natural_a']['source_url'] for r in both})))
        strata={}
        for key in ('role_direction','event_type','query_length','answer_order'):
            groups=defaultdict(list)
            for i,r in enumerate(selected):
                p=pairs[i]
                value={'role_direction':p['role_a']+'=>'+p['role_b'],'event_type':p['event_type'],
                    'query_length':str(len(p['role_positions'])),'answer_order':'A_before_B' if p['gold_a'][0]<p['gold_b'][0] else 'B_before_A'}[key]
                groups[value].append(r)
            strata[key]={name:describe(g,False) for name,g in groups.items()}
        dump(OUT/f'strata_layer{layer}.json',strata)
    candidates=[]
    for r in layer_summaries[1:6]:
        a,b=r['all_eligible'],r['both_correct']
        ok=(b is not None and b['count']>=100 and r['both_correct_urls']>=50 and a['query_minus_random_margin']>0
            and b['query_minus_natural_donor_rate']>=.10 and b['query_minus_random_donor_rate']>=.05)
        r['development_gate_passed']=ok
        if ok:candidates.append(r)
    chosen=min(candidates,key=lambda r:(-r['all_eligible']['query_minus_random_margin'],r['layer'])) if candidates else None
    result=dict(status='DEVELOPMENT_ANALYSIS_PENDING_INDEPENDENT_AUDIT',coverage=read_json(OUT/'preparation.json')['coverage'],
        layers=layer_summaries,selected_internal_layer=None if chosen is None else chosen['layer'],
        passed_development_gate=bool(chosen),test_inference=False,confirmatory=False,
        limitations=['Role-query-related states, not proof of abstract person/event understanding.','Same story switch cannot distinguish query identity from transferable relational representations.','Final-layer query patch has no path to context logits by construction.','DEV selection needs new-seed and untouched TEST confirmation.'])
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('prepare','run','analyze'));args=ap.parse_args()
    {'prepare':prepare,'run':run,'analyze':analyze}[args.stage]()
