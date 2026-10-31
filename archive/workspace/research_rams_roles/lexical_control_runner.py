"""DEV-only donor information-removal diagnostic; original studies are immutable."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
import cross_story_runner as old
from causal_runner import tensor_inputs,patch_output,decoded,span_score
from training_runner import load_data,SpanModel,state_hash
from prepare_data import ROOT,read_json,read_lines,dump,dump_lines,sha

OUT=ROOT/'results/lexical_control_dev'
PROTOCOL=ROOT/'lexical_control_protocol_draft.json'
MODES=('N','P','R')
CONDITIONS=old.CONDITIONS
LAYER=2

def mode_data(data,mode):
    if mode=='N':return data
    original=data['arrays']['input_mask'];mask=np.zeros_like(original)
    if mode=='P':mask[:,:64]=original[:,:64]
    elif mode=='R':
        keep=[0,1,2,*range(3,11),63];mask[:,keep]=original[:,keep]
    else:raise ValueError(mode)
    assert np.all(mask<=original)
    return dict(data,arrays=dict(data['arrays'],input_mask=mask))

def mask_checks(train):
    manifest=read_json(ROOT/'data/prepared_manifest.json');cfg=manifest['configuration']
    assert cfg['prefix_length']==64 and cfg['query_field_positions']['role']==list(range(3,11))
    tokenizer=AutoTokenizer.from_pretrained(read_json(ROOT/'protocol.json')['models']['pretrained_path'],local_files_only=True)
    a=train['arrays'];ids=a['input_ids'];mask=a['input_mask'];literal=tokenizer.encode('role:',add_special_tokens=False)
    assert len(literal)==2 and np.all(ids[:,0]==tokenizer.cls_token_id) and np.all(ids[:,63]==tokenizer.sep_token_id)
    assert np.all(ids[:,1:3]==literal) and np.all(mask[:,[0,1,2,63]]==1)
    assert np.all(ids[:,3:11][mask[:,3:11]==0]==tokenizer.pad_token_id)
    p,r=mode_data(train,'P'),mode_data(train,'R')
    assert p['arrays']['input_ids'] is ids and r['arrays']['input_ids'] is ids
    assert np.array_equal(p['arrays']['input_mask'][:,:64],mask[:,:64]) and not p['arrays']['input_mask'][:,64:].any()
    allowed=np.zeros(512,dtype=bool);allowed[[0,1,2,*range(3,11),63]]=True
    assert not r['arrays']['input_mask'][:,~allowed].any() and np.array_equal(r['arrays']['input_mask'][:,allowed],mask[:,allowed])
    return dict(status='CPU_MASK_CHECK_PASS',rows=len(ids),prefix_length=64,role_literal_ids=literal,cls_id=tokenizer.cls_token_id,sep_id=tokenizer.sep_token_id,
        no_newly_opened_padding=True,unchanged_input_ids=True,N_active_key_range=[int(mask.sum(1).min()),int(mask.sum(1).max())],
        P_active_key_range=[int(p['arrays']['input_mask'].sum(1).min()),int(p['arrays']['input_mask'].sum(1).max())],
        R_active_key_range=[int(r['arrays']['input_mask'].sum(1).min()),int(r['arrays']['input_mask'].sum(1).max())])

def prepare():
    if (OUT/'preparation.json').exists():raise RuntimeError('Existing preparation; no silent replacement')
    allpairs=read_lines(ROOT/'results/cross_story_dev/pairs.jsonl')
    pairs=[dict(p,original_pair_index=i) for i,p in enumerate(allpairs) if p['stratum']=='opposite_order']
    assert len(pairs)==1762 and len({p['id'] for p in pairs})==len(pairs)
    execution=read_json(ROOT/'results/cross_story_dev/execution.json');assert execution['inherited_layer']==2 and execution['threshold']==0
    assert tuple(execution['conditions'])==CONDITIONS and execution['batch_size']==16 and execution['layers']==[0,2,6]
    references={}
    for p in pairs:
        stem=f'batch_{16*(p["original_pair_index"]//16):05d}'
        if stem not in references:
            meta=ROOT/'results/cross_story_dev/raw'/f'{stem}.json';record=read_json(meta)
            references[stem]=dict(metadata_sha256=sha(meta),raw_sha256=record['sha256'])
    train=load_data('train');checks=mask_checks(train)
    for mode in MODES:
        md=mode_data(train,mode)
        for p in pairs:
            assert np.array_equal(md['arrays']['input_mask'][p['donor_row_a']],md['arrays']['input_mask'][p['donor_row_b']])
    dump_lines(OUT/'pairs.jsonl',pairs);dump(OUT/'mask_checks.json',checks)
    inputs=[PROTOCOL,Path(__file__),ROOT/'cross_story_runner.py',ROOT/'causal_runner.py',ROOT/'training_runner.py',ROOT/'prepare_data.py',
        ROOT/'data/prepared_manifest.json',ROOT/'results/cross_story_dev/pairs.jsonl',ROOT/'results/cross_story_dev/execution.json',ROOT/'results/cross_story_dev/summary.json']
    dump(OUT/'preparation.json',dict(status='CPU_PREPARED_PENDING_REVIEW',created_epoch=time.time(),sources={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        pairs_sha256=sha(OUT/'pairs.jsonl'),mask_check_sha256=sha(OUT/'mask_checks.json'),references=references,checkpoint=execution['checkpoint'],threshold=0,
        modes=list(MODES),layer=2,seed=17,population='DEV_OPPOSITE_ORDER_FIXED',directions=len(pairs),source_urls=len({p['canonical_source_url'] for p in pairs}),
        test_read=False,new_model_forward=False))
    print(json.dumps(dict(directions=len(pairs),mask_checks=checks,new_model_forward=False)),flush=True)

def validate():
    prep=read_json(OUT/'preparation.json')
    for path,digest in prep['sources'].items():assert sha(ROOT/path)==digest,path
    assert sha(OUT/'pairs.jsonl')==prep['pairs_sha256'] and sha(OUT/'mask_checks.json')==prep['mask_check_sha256']
    assert sha(prep['checkpoint']['path'])==prep['checkpoint']['sha256']
    for stem,record in prep['references'].items():
        meta=ROOT/'results/cross_story_dev/raw'/f'{stem}.json';assert sha(meta)==record['metadata_sha256']
    return prep

def reference_logits(pairs,prep):
    needed={p['original_pair_index'] for p in pairs};out={}
    for stem,record in prep['references'].items():
        raw=ROOT/'results/cross_story_dev/raw'/f'{stem}.npz';assert sha(raw)==record['raw_sha256']
        with np.load(raw,allow_pickle=False) as f:indices=f['pair_indices'];z=f['logits'][1]
        for j,idx in enumerate(indices):
            if int(idx) in needed:out[int(idx)]=z[:,j].copy()
    assert set(out)==needed
    return out

@torch.inference_mode()
def run():
    prep=validate()
    if (OUT/'execution.json').exists():raise RuntimeError('Existing execution; no silent rerun')
    pairs=read_lines(OUT/'pairs.jsonl');reference=reference_logits(pairs,prep);rdata=load_data('dev');train=load_data('train')
    datasets={m:mode_data(train,m) for m in MODES};model=SpanModel(read_json(ROOT/'protocol.json')['models']['pretrained_path']).to('cuda').eval()
    model.load_state_dict(load_file(prep['checkpoint']['path']));before=state_hash(model)
    dump(OUT/'execution.json',dict(started_epoch=time.time(),preparation_sha256=sha(OUT/'preparation.json'),checkpoint=prep['checkpoint'],threshold=0,
        modes=list(MODES),conditions=list(CONDITIONS),layer=2,precision='FP32',batch_size=16,seed=17,split='dev',test_inference=False,model_state_before=before))
    (OUT/'raw').mkdir(parents=True,exist_ok=True);rcache={};dcaches={m:{} for m in MODES};errors=[];reference_errors=[]
    visible_groups={m:{} for m in ('P','R')};checked_rows={m:set() for m in ('P','R')};invariance={m:dict(comparisons=0,max_error=0.) for m in ('P','R')}
    def close(actual,expected,label):
        aa=actual.detach().cpu().numpy() if isinstance(actual,torch.Tensor) else np.asarray(actual)
        ee=expected.detach().cpu().numpy() if isinstance(expected,torch.Tensor) else np.asarray(expected)
        err=float(np.max(np.abs(aa-ee)))
        if not np.isfinite(aa).all() or not np.isfinite(ee).all() or err>1e-5:
            np.savez_compressed(OUT/'sanity_failure.npz',actual=aa,expected=ee);dump(OUT/'sanity_failure.json',dict(label=label,error=err));raise AssertionError((label,err))
        errors.append(err);return err
    for begin in range(0,len(pairs),16):
        real=pairs[begin:begin+16];n=len(real);ps=real+[real[-1]]*(16-n)
        old.ensure_cache(model,rdata,[p[k] for p in ps for k in ('row_a','row_b')],rcache,(2,))
        donorrows=[p[k] for p in ps for k in ('donor_row_a','donor_row_b')]
        for mode in MODES:
            old.ensure_cache(model,datasets[mode],donorrows,dcaches[mode],(2,))
            for row in set(donorrows):
                assert np.isfinite(dcaches[mode][row]['logits']).all() and np.isfinite(dcaches[mode][row]['states'][2]).all()
            if mode!='N':
                for row in sorted(set(donorrows)-checked_rows[mode]):
                    a=datasets[mode]['arrays'];active=np.flatnonzero(a['input_mask'][row]);key=(tuple(map(int,active)),tuple(map(int,a['input_ids'][row,active])))
                    state=dcaches[mode][row]['states'][2];assert np.isfinite(state).all()
                    if key in visible_groups[mode]:
                        err=close(state,visible_groups[mode][key],f'visible_pattern_{mode}');invariance[mode]['comparisons']+=1;invariance[mode]['max_error']=max(invariance[mode]['max_error'],err)
                    else:visible_groups[mode][key]=state.copy()
                    checked_rows[mode].add(row)
        ia=tensor_inputs(rdata,[p['row_a'] for p in ps]);positions=[p['role_positions'] for p in ps]
        za=np.stack([rcache[p['row_a']]['logits'] for p in ps]);zb=np.stack([rcache[p['row_b']]['logits'] for p in ps])
        hook=model.encoder.embeddings.register_forward_hook(lambda m,args,out:out)
        try:replay=model(**ia)
        finally:hook.remove()
        close(replay,za,'replay')
        logits=np.empty((3,len(CONDITIONS),n,512,4),dtype=np.float32);norms=np.zeros((3,len(CONDITIONS),n),dtype=np.float32);increments=norms.copy()
        pertoken=np.zeros((3,len(CONDITIONS),n,8),dtype=np.float32);paired=np.zeros((3,n),dtype=np.float32);restores=[]
        states=np.zeros((3,n,2,8,model.encoder.config.dim),dtype=np.float32);donorz=np.empty((3,n,2,512,4),dtype=np.float32);keycounts=np.zeros((3,n),dtype=np.int32)
        for mi,mode in enumerate(MODES):
            cache=dcaches[mode];logits[mi,0]=za[:n];logits[mi,1]=zb[:n]
            for ci,condition in enumerate(CONDITIONS[2:],2):
                values,nn,inc,dd,tn=old.values_for(ps,rcache,cache,2,condition)
                hook=model.encoder.transformer.layer[1].register_forward_hook(lambda m,args,out,p=positions,v=values:patch_output(out,p,v))
                try:z=model(**ia)
                finally:hook.remove()
                assert torch.isfinite(z).all();logits[mi,ci]=z[:n].cpu().numpy();norms[mi,ci]=nn[:n];increments[mi,ci]=inc[:n];paired[mi]=dd[:n];pertoken[mi,ci]=tn[:n]
                if condition=='self':close(z,za,f'self_{mode}')
            restored=model(**ia);close(restored,za,f'restore_{mode}');restores.append(restored[:n].cpu().numpy())
            for j,p in enumerate(real):
                for di,field in enumerate(('donor_row_a','donor_row_b')):
                    state=cache[p[field]]['states'][2];assert np.isfinite(state).all();states[mi,j,di,:len(state)]=state;donorz[mi,j,di]=cache[p[field]]['logits']
                keycounts[mi,j]=datasets[mode]['arrays']['input_mask'][p['donor_row_a']].sum()
            if mode=='N':
                for j,p in enumerate(real):reference_errors.append(close(logits[mi,:,j],reference[p['original_pair_index']],f'old_N_reference_{p["original_pair_index"]}'))
        raw=OUT/'raw'/f'batch_{begin:05d}.npz'
        np.savez_compressed(raw,logits=logits,replacement_norms=norms,increment_from_da_norms=increments,paired_role_delta_norms=paired,per_token_replacement_norms=pertoken,
            donor_query_states=states,donor_logits=donorz,donor_active_key_counts=keycounts,replay=replay[:n].cpu().numpy(),restores=np.stack(restores),pair_indices=np.arange(begin,begin+n))
        dump(raw.with_suffix('.json'),dict(ids=[p['id'] for p in real],sha256=sha(raw)))
        if begin%160==0:print(json.dumps(dict(event='lexical_control_progress',completed=begin+n,total=len(pairs))),flush=True)
    after=state_hash(model);assert before==after
    for mode in ('P','R'):invariance[mode].update(unique_visible_patterns=len(visible_groups[mode]),unique_donor_rows=len(checked_rows[mode]))
    dump(OUT/'completion.json',dict(status='RAW_COMPLETE_PENDING_INDEPENDENT_ANALYSIS',completed_epoch=time.time(),max_sanity_error=max(errors),max_N_reference_error=max(reference_errors),
        visible_pattern_invariance=invariance,model_state_before=before,model_state_after=after,all_modes_completed=True,test_inference=False))

NAMES=('same_A_rate','cross_B_rate','same_B_rate','random_B_rate','role_margin','specificity_margin','B_minus_random','B_difference_from_N','A_difference_from_N','agreement_N_cross','agreement_natural_B')

def vector(record):
    c=record['conditions'];margin=lambda k:c[k]['margin'];randb=np.mean([c[f'random_{s}']['B_exact'] for s in old.SEEDS]);randm=np.mean([margin(f'random_{s}') for s in old.SEEDS])
    return np.array([c['same_role']['A_exact'],c['cross_role']['B_exact'],c['same_role']['B_exact'],randb,margin('cross_role')-margin('same_role'),margin('cross_role')-randm,
        c['cross_role']['B_exact']-randb,c['cross_role']['B_exact']-record['N_cross_B'],c['same_role']['A_exact']-record['N_same_A'],record['agreement_N_cross'],record['agreement_natural_B']],dtype=float)

def describe(records,name):
    if not records:return dict(count=0,source_urls=0,metrics=None)
    values=np.stack([vector(r) for r in records]);samples=old.grouped_bootstrap(values,[r['source_url'] for r in records])
    np.savez_compressed(OUT/f'bootstrap_{name}.npz',samples=samples,metric_names=np.array(NAMES))
    return dict(count=len(records),source_urls=len({r['source_url'] for r in records}),metrics=dict(zip(NAMES,map(float,values.mean(0)))),
        ci95={k:np.quantile(samples[:,j],[.025,.975]).tolist() for j,k in enumerate(NAMES)},conditional_on_fixed_train_bank=True,bootstrap_replicates=2000)

def analyze():
    prep=validate();assert (OUT/'completion.json').exists();pairs=read_lines(OUT/'pairs.jsonl');data=load_data('dev');records=[];seen=[];checks=0
    norm_rows={m:[] for m in MODES}
    for path in sorted((OUT/'raw').glob('batch_*.npz')):
        meta=read_json(path.with_suffix('.json'));assert sha(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as f:raw={k:f[k] for k in f.files}
        seen.extend(map(int,raw['pair_indices']));z=raw['logits'];assert np.isfinite(z).all()
        for j,idx in enumerate(raw['pair_indices']):
            p=pairs[int(idx)];assert p['id']==meta['ids'][j];na=decoded(z[0,0,j],data,p,0);nb=decoded(z[0,1,j],data,p,0)
            n_cross=decoded(z[0,CONDITIONS.index('cross_role'),j],data,p,0);n_same=decoded(z[0,CONDITIONS.index('same_role'),j],data,p,0)
            both=old.counter_equal(na,[p['gold_a']]) and old.counter_equal(nb,[p['gold_b']]);assert old.counter_equal(decoded(raw['replay'][j],data,p,0),na);checks+=1
            for mi,mode in enumerate(MODES):
                assert old.counter_equal(decoded(raw['restores'][mi,j],data,p,0),na);checks+=1;conditions={}
                for ci,c in enumerate(CONDITIONS):
                    pred=decoded(z[mi,ci,j],data,p,0);sa=span_score(z[mi,ci,j],p['tokens_a']);sb=span_score(z[mi,ci,j],p['tokens_b'])
                    if c=='self':assert old.counter_equal(pred,na);checks+=1
                    conditions[c]=dict(score_a=sa,score_b=sb,margin=sb-sa,prediction=pred,A_exact=old.counter_equal(pred,[p['gold_a']]),B_exact=old.counter_equal(pred,[p['gold_b']]))
                pred=conditions['cross_role']['prediction'];active=len(p['role_positions']);states=raw['donor_query_states'][mi,j,:,:active]
                norm_rows[mode].append(dict(pair_index=int(idx),active_keys=int(raw['donor_active_key_counts'][mi,j]),state_A_RMS=float(np.sqrt(np.mean(states[0]**2))),
                    state_B_RMS=float(np.sqrt(np.mean(states[1]**2))),paired_delta_norm=float(raw['paired_role_delta_norms'][mi,j]),
                    same_replacement_norm=float(raw['replacement_norms'][mi,CONDITIONS.index('same_role'),j]),cross_replacement_norm=float(raw['replacement_norms'][mi,CONDITIONS.index('cross_role'),j])))
                records.append(dict(pair_index=int(idx),id=p['id'],mode=mode,source_url=p['canonical_source_url'],natural_both_correct=both,
                    natural_B_correct=old.counter_equal(nb,[p['gold_b']]),natural_B_nonempty=bool(nb),natural_B_prediction=nb,
                    N_cross_B=old.counter_equal(n_cross,[p['gold_b']]),N_same_A=old.counter_equal(n_same,[p['gold_a']]),
                    agreement_N_cross=old.counter_equal(pred,n_cross),agreement_natural_B=old.counter_equal(pred,nb),conditions=conditions))
    assert sorted(seen)==list(range(len(pairs))),'Missing or duplicated raw pair indices'
    dump_lines(OUT/'per_case_metrics.jsonl',records);dump(OUT/'norm_diagnostics.json',norm_rows)
    summaries={};policy=read_json(PROTOCOL)['statistics_and_decision'];decisions={}
    for mode in MODES:
        rr=[r for r in records if r['mode']==mode];both=[r for r in rr if r['natural_both_correct']];wrong=[r for r in rr if not r['natural_B_correct']]
        summaries[mode]=dict(all_eligible=describe(rr,f'{mode}_all'),fixed_both_correct=describe(both,f'{mode}_both'),natural_B_wrong=describe(wrong,f'{mode}_wrong'),
            natural_B_wrong_nonempty=describe([r for r in wrong if r['natural_B_nonempty']],f'{mode}_wrong_nonempty'),both_correct_fraction=len(both)/len(rr))
        if mode!='N':
            a=summaries[mode]['all_eligible'];b=summaries[mode]['fixed_both_correct'];bm=b['metrics'];ci=b.get('ci95',{});aci=a.get('ci95',{})
            gates=dict(support_directions=b['count']>=policy['minimum_fixed_both_correct_directions'],support_urls=b['source_urls']>=policy['minimum_fixed_both_correct_urls'],
                A_retention=bm is not None and bm['same_A_rate']>=policy['minimum_same_role_A_retention'],
                B_noninferiority=ci.get('B_difference_from_N',[-np.inf])[0]>-policy['noninferiority_margin'],A_noninferiority=ci.get('A_difference_from_N',[-np.inf])[0]>-policy['noninferiority_margin'],
                all_margin_specificity=aci.get('specificity_margin',[-np.inf])[0]>0,both_B_specificity=ci.get('B_minus_random',[-np.inf])[0]>0)
            decisions[mode]=dict(retained_control_effect=all(gates.values()),gates=gates)
    previous=read_json(ROOT/'results/cross_story_dev/summary.json')['layers']['2']['opposite_order']['recipient_both_correct']
    assert summaries['N']['fixed_both_correct']['count']==previous['count'] and summaries['N']['fixed_both_correct']['source_urls']==previous['recipient_source_urls']
    result=dict(status='DEV_DIAGNOSTIC_PENDING_INDEPENDENT_AUDIT',summaries=summaries,decisions=decisions,decoded_sanity_checks=checks,
        current_interpretation='Specific donor inputs are unnecessary for this retained transfer procedure only when the corresponding mode passes; no inference of natural non-use or abstract relational understanding.',
        no_test_selection=True,test_inference=False,seed=17,layer=2,limitations=read_json(PROTOCOL)['critical_limits'])
    dump(OUT/'summary.json',result);print(json.dumps(dict(decisions=decisions,summaries=summaries)),flush=True)

def self_check():
    checks=mask_checks(load_data('train'));assert MODES==('N','P','R') and len(CONDITIONS)==9
    old.self_check();print(json.dumps(dict(status='LEXICAL_CONTROL_CPU_SELF_CHECK_PASS',mask_checks=checks,new_neural_forward=False)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('prepare','run','analyze','self-check'));args=parser.parse_args()
    {'prepare':prepare,'run':run,'analyze':analyze,'self-check':self_check}[args.phase]()
