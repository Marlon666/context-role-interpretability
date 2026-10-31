"""Separate repeated runs and a guarded TEST evaluator; pilot artifacts remain immutable."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import gc
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer,get_linear_schedule_with_warmup
import prepare_data as prepcode
import training_runner as base
ROOT=Path(__file__).resolve().parent
REPEATED=ROOT/'results/repeated'
ARMS=('full','frozen_encoder','roleblind')
SEEDS=(29,43)
THRESHOLDS=(-3,-2,-1,0,1,2,3)
sha,dump,read_json,read_lines,dump_lines=prepcode.sha,prepcode.dump,prepcode.read_json,prepcode.read_lines,prepcode.dump_lines


def config():return read_json(ROOT/'repetition_protocol.json')


def event(name,**values):
    value=dict(event=name,epoch=time.time(),**values);dump(REPEATED/'status.json',value)
    with (REPEATED/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(value)+'\n')
    print(json.dumps(value),flush=True)


def prepare_repetition():
    if (REPEATED/'preparation_manifest.json').exists():raise RuntimeError('Repetition preparation exists; no overwrite')
    p=config();old=base.validate_preparation();assert sha(ROOT/'protocol.json')==p['base_protocol_sha256'];assert sha(ROOT/'data/prepared_manifest.json')==p['base_preparation_manifest_sha256']
    assert p['new_seeds']==list(SEEDS) and p['arms']==list(ARMS) and p['epochs']==3 and p['batch_size']==16
    original_training=read_json(ROOT/'protocol.json')['training']
    for key in ('epochs','batch_size','encoder_learning_rate','head_learning_rate','weight_decay','gradient_clip_norm','warmup_fraction'):assert p[key]==original_training[key],key
    n=old['statistics']['train']['model_window_rows'];outputs={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed);schedule=[]
        for epoch in (1,2,3):
            order=rng.permutation(n).tolist();schedule.append(dict(epoch=epoch,order=order,batches=[order[i:i+16] for i in range(0,n,16)]))
        path=ROOT/'data/repeated'/f'schedule_s{seed}.json';dump(path,schedule);outputs[str(path.resolve())]=sha(path)
    protected={str(path.resolve()):sha(path) for path in (ROOT/'protocol.json',ROOT/'data/prepared_manifest.json',ROOT/'prepare_data.py',ROOT/'training_runner.py',ROOT/'results/summary.json',ROOT/'results/execution_manifest.json')}
    for path in (ROOT/'results').rglob('*'):
        if path.is_file() and ('repeated' not in path.parts) and ('confirmation_test' not in path.parts) and path.suffix in ('.json','.jsonl','.npz'):
            # Source experiment outputs are locked, but independent review/proposed mechanism files are not training inputs.
            if path.relative_to(ROOT/'results').parts[0] in ('raw','training','evaluation','candidates','predictions'):protected[str(path.resolve())]=sha(path)
    dump(REPEATED/'preparation_manifest.json',dict(status='PREPARED_CPU_ONLY',created_epoch=time.time(),sources={name:sha(ROOT/name) for name in ('repeat_runner.py','repetition_protocol.json')},protected_pilot_hashes=protected,schedule_hashes=outputs,new_seeds=list(SEEDS),arms=list(ARMS),planned_updates_per_arm=sum(len(x['batches']) for x in schedule),test_neural_inference=False))
    print(json.dumps(dict(status='REPETITION_PREPARED_CPU_ONLY',seeds=list(SEEDS),updates_per_arm=sum(len(x['batches']) for x in schedule))))


def validate_repetition():
    m=read_json(REPEATED/'preparation_manifest.json');base.validate_preparation()
    for name,value in m['sources'].items():assert sha(ROOT/name)==value,name
    for family in ('protected_pilot_hashes','schedule_hashes'):
        for path,value in m[family].items():assert sha(path)==value,path
    return m


def official_score(prediction_path,split,ours):
    assert split in ('dev','test');sys.path.insert(0,str(prepcode.SOURCE/'scorer'))
    from scorer import Scorer
    args=argparse.Namespace(gold_file=str(prepcode.SOURCE/'data'/f'{split}.jsonlines'),pred_file=str(prediction_path),reuse_gold_format=False,ontology_file=str(prepcode.SOURCE/'scorer/event_role_multiplicities.txt'))
    result=Scorer(args).evaluate(constrained_decoding=False)['metrics']
    for key in ('precision','recall','f1'):assert math.isclose(result[key]/100,ours[key],abs_tol=1e-12),(key,result[key],ours[key])
    return dict(official_percent=result,independent_fraction=ours,matched=True,constrained_decoding=False,scorer_sha256=sha(prepcode.SOURCE/'scorer/scorer.py'))


@torch.inference_mode()
def evaluate(model,data,arm,seed,epoch,directory,split='dev',fixed_threshold=None):
    assert split in ('dev','test')
    if split=='test':assert fixed_threshold in THRESHOLDS
    else:assert fixed_threshold is None
    model.eval();before=base.state_hash(model);values=[];losses=[]
    for start in range(0,len(data['rows']),16):
        ix=slice(start,start+16);inputs,targets=base.batch(data,ix,arm);logits=model(**inputs).float();_,details=base.matching_loss(logits,**targets,return_details=True);values.append(logits.cpu().numpy());losses.extend(details['per_row'].cpu().tolist())
    logits=np.concatenate(values);assert np.isfinite(logits).all() and base.state_hash(model)==before
    tag=f'{arm}_s{seed}_epoch{epoch}';path=directory/'raw'/f'{tag}_{split}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise RuntimeError('Raw evaluation already exists: '+str(path))
    np.savez_compressed(path,logits=logits,per_row_loss=np.asarray(losses,np.float32));dump(path.with_suffix('.json'),dict(ids=[r['id'] for r in data['rows']],logit_order=['slot0_start','slot0_end','slot1_start','slot1_end'],checkpoint_state_hash=before,evaluation_precision='FP32',evaluation_batch_size=16,unmasked_logits=True,split=split,seed=seed))
    candidates=base.window_candidates(logits,data);aggregated=base.aggregate_candidates(candidates,data['queries']);cp=directory/'candidates'/f'{tag}_{split}_windows.jsonl';ap=directory/'candidates'/f'{tag}_{split}_aggregated.jsonl';dump_lines(cp,candidates);dump_lines(ap,aggregated)
    if split=='dev':
        grid={str(t):base.metrics(aggregated,data,t) for t in THRESHOLDS};threshold=min(THRESHOLDS,key=lambda t:(-grid[str(t)]['primary']['f1'],abs(t),t));metric=grid[str(threshold)]
    else:threshold=fixed_threshold;grid=None;metric=base.metrics(aggregated,data,threshold)
    pp=directory/'predictions'/f'{tag}_{split}_official.jsonl';dump_lines(pp,base.official_predictions(data,aggregated,threshold));reference=official_score(pp,split,metric['primary'])
    result=dict(arm=arm,seed=seed,epoch=epoch,split=split,threshold=threshold,loss=float(np.mean(losses)),metrics=metric,threshold_grid=grid,threshold_selected_on_dev=split=='dev',test_threshold_search=False,official_reconciliation=reference,raw_path=str(path.resolve()),raw_sha256=sha(path),candidates_sha256=sha(cp),aggregated_sha256=sha(ap),prediction_sha256=sha(pp),state_before=before,state_after=base.state_hash(model))
    dump(directory/'evaluation'/f'{tag}_{split}.json',result);return result


def train_seed(seed):
    assert seed in SEEDS;prepared=validate_repetition();p=config();old=read_json(ROOT/'protocol.json');directory=REPEATED/f'seed_{seed}';checkpointdir=ROOT/'checkpoints/repeated'/f'seed_{seed}'
    if (directory/'execution_manifest.json').exists():raise RuntimeError(f'Seed{seed} execution exists; no silent rerun')
    assert torch.cuda.is_available();train_data=base.load_data('train');dev_data=base.load_data('dev');schedule=read_json(ROOT/'data/repeated'/f'schedule_s{seed}.json');planned=sum(len(e['batches']) for e in schedule);warm=math.ceil(p['warmup_fraction']*planned)
    base.seed_all(seed);initial=base.SpanModel(old['models']['pretrained_path']);initial_record=base.save_checkpoint(initial,checkpointdir/f'initial_s{seed}.safetensors');del initial;gc.collect()
    dump(directory/'execution_manifest.json',dict(created_epoch=time.time(),seed=seed,preparation_manifest_sha256=sha(REPEATED/'preparation_manifest.json'),repetition_protocol_sha256=sha(ROOT/'repetition_protocol.json'),sources=prepared['sources'],initial_checkpoint=initial_record,planned_updates=planned,warmup_updates=warm,training_schedule_sha256=sha(ROOT/'data/repeated'/f'schedule_s{seed}.json'),device=torch.cuda.get_device_name(0),test_neural_inference=False))
    selected={};records={}
    for arm in ARMS:
        base.seed_all(seed);model=base.SpanModel(old['models']['pretrained_path'],frozen=arm=='frozen_encoder');model.load_state_dict(load_file(initial_record['path']));model.to('cuda');assert base.state_hash(model)==initial_record['state_hash'];base.seed_all(seed);enc_before=base.state_hash(model.encoder);head_before=base.state_hash(model.span_head)
        groups=[dict(params=[v for v in model.encoder.parameters() if v.requires_grad],lr=p['encoder_learning_rate']),dict(params=model.span_head.parameters(),lr=p['head_learning_rate'])];opt=torch.optim.AdamW(groups,weight_decay=p['weight_decay']);scheduler=get_linear_schedule_with_warmup(opt,warm,planned);logs=[];curve=[];step=0;event('training_start',seed=seed,arm=arm)
        for ep in schedule:
            epoch=ep['epoch'];model.train();started=time.time()
            for indices in ep['batches']:
                opt.zero_grad(set_to_none=True);inputs,targets=base.batch(train_data,indices,arm)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(**inputs);loss=base.matching_loss(logits,**targets)
                loss.backward()
                if arm=='frozen_encoder':assert not model.encoder.training and all(v.grad is None for v in model.encoder.parameters())
                grad=float(torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],p['gradient_clip_norm']));opt.step();scheduler.step();step+=1
                logs.append(dict(step=step,epoch=epoch,batch_count=len(indices),loss=float(loss.detach()),gradient_norm_before_clip=grad,learning_rates_after_step=scheduler.get_last_lr()))
                if step%200==0:dump(directory/'training'/f'{arm}_s{seed}.json',dict(complete=False,seed=seed,arm=arm,training=logs,dev_curve=curve));event('training_progress',seed=seed,arm=arm,epoch_number=epoch,step=step)
            cp=base.save_checkpoint(model,checkpointdir/f'{arm}_s{seed}_epoch{epoch}.safetensors')
            if arm=='frozen_encoder':assert cp['encoder_state_hash']==enc_before
            ev=evaluate(model,dev_data,arm,seed,epoch,directory);ev['checkpoint']=cp;ev['elapsed_seconds_epoch_including_dev']=time.time()-started;curve.append(ev);dump(directory/'training'/f'{arm}_s{seed}.json',dict(complete=False,seed=seed,arm=arm,training=logs,dev_curve=curve));event('epoch_complete',seed=seed,arm=arm,epoch_number=epoch,step=step,dev_f1=ev['metrics']['primary']['f1'],threshold=ev['threshold'])
        chosen=min(curve,key=lambda c:(-c['metrics']['primary']['f1'],c['epoch'],abs(c['threshold']),c['threshold']));enc_after=base.state_hash(model.encoder);head_after=base.state_hash(model.span_head);assert step==planned and head_before!=head_after;assert (enc_before==enc_after)==(arm=='frozen_encoder')
        record=dict(complete=True,seed=seed,arm=arm,epochs=3,steps=step,training=logs,dev_curve=curve,selected_epoch=chosen['epoch'],selected_threshold=chosen['threshold'],selection_only_dev=True,initial_state_hash=initial_record['state_hash'],initial_encoder_hash=enc_before,final_encoder_hash=enc_after,initial_head_hash=head_before,final_head_hash=head_after,test_neural_inference=False);dump(directory/'training'/f'{arm}_s{seed}.json',record)
        selected[arm]=dict(epoch=chosen['epoch'],threshold=chosen['threshold'],metrics=chosen['metrics'],checkpoint=chosen['checkpoint']);records[arm]=dict(steps=step,encoder_changed=enc_before!=enc_after,head_changed=head_before!=head_after,training_log_sha256=sha(directory/'training'/f'{arm}_s{seed}.json'));event('training_complete',seed=seed,arm=arm,selected_epoch=chosen['epoch'],selected_threshold=chosen['threshold'])
        del model,opt,scheduler,inputs,targets,logits,loss;gc.collect();torch.cuda.empty_cache()
    dump(directory/'summary.json',dict(status='TRAIN_DEV_COMPLETE_PENDING_CHECKS',seed=seed,selected=selected,training_records=records,test_neural_inference=False,completed_epoch=time.time()));event('seed_complete',seed=seed)


def lock_selected():
    validate_repetition();path=REPEATED/'selected_checkpoint_manifest.json'
    if path.exists():
        m=read_json(path)
        for record in m['selected'].values():assert sha(record['checkpoint']['path'])==record['checkpoint']['sha256']
        return m
    selected={};summary_hashes={}
    for seed in (17,29,43):
        source=ROOT/'results/summary.json' if seed==17 else REPEATED/f'seed_{seed}/summary.json';s=read_json(source);assert not s['test_neural_inference'];summary_hashes[str(source.resolve())]=sha(source)
        for arm in ARMS:
            rec=s['selected'][arm];assert sha(rec['checkpoint']['path'])==rec['checkpoint']['sha256'];selected[f'{arm}_s{seed}']=dict(seed=seed,arm=arm,epoch=rec['epoch'],threshold=rec['threshold'],checkpoint=rec['checkpoint'],dev_primary=rec['metrics']['primary'])
    m=dict(status='ALL9_DEV_SELECTIONS_LOCKED_BEFORE_TEST',created_epoch=time.time(),selected=selected,source_summary_hashes=summary_hashes,repetition_preparation_sha256=sha(REPEATED/'preparation_manifest.json'),test_neural_inference=False);dump(path,m);return m


def prepare_test():
    validate_repetition();directory=ROOT/'data/confirmation_test';manifest_path=directory/'prepared_manifest.json'
    if manifest_path.exists():raise RuntimeError('TEST preparation already exists')
    old=read_json(ROOT/'protocol.json');tokenizer=AutoTokenizer.from_pretrained(old['models']['pretrained_path'],local_files_only=True,use_fast=True);ontology=prepcode.ontology();source=read_lines(prepcode.SOURCE/'data/test.jsonlines');queries=[];rows=[];events=[];arrays=defaultdict(list);failures=[];window_counts=Counter();gold_count=0;covered=0;max_fields=Counter();empty_words=[]
    for item in source:
        assert item['split']=='test' and len(item['evt_triggers'])==1;key=item['doc_key'];tr=item['evt_triggers'][0];trigger=tuple(tr[:2]);etype=tr[2][0][0];words=[w for sentence in item['sentences'] for w in sentence];sentids=[i for i,sentence in enumerate(item['sentences']) for _ in sentence];goldbyrole=defaultdict(list)
        for trg,span,raw in item['gold_evt_links']:assert tuple(trg)==trigger;goldbyrole[prepcode.role_name(raw)].append(tuple(span))
        units,pieces,empty=prepcode.tokenize_document(tokenizer,words,trigger);windows=prepcode.make_windows(units);window_counts[len(windows)]+=1
        if empty:empty_words.append(dict(doc_key=key,original_word_indices=empty))
        events.append(dict(doc_key=key,source_url=item['source_url'],trigger=list(trigger),event_type=etype,sentences=item['sentences'],word_sentence_ids=sentids,word_subtokens=pieces,windows=[{k:v for k,v in win.items() if k!='body'} for win in windows],gold_links=[dict(span=span,role=prepcode.role_name(raw)) for _,span,raw in item['gold_evt_links']]))
        blind_reference={}
        for role,capacity in ontology[etype].items():
            gold=sorted(goldbyrole.get(role,[]));assert len(gold)<=capacity<=2;gold_count+=len(gold);qid=key+'::role='+role;qi=len(queries);coverage=[];row_indices=[];pre=prepcode.prefix(tokenizer,role,etype,' '.join(words[trigger[0]:trigger[1]+1]))
            for k,v in pre[5].items():max_fields[k]=max(max_fields[k],v)
            for a,b in gold:
                covered_by=[j for j,win in enumerate(windows) if win['start_word']<=a and b<win['end_word_exclusive']];coverage.append(covered_by);covered+=bool(covered_by)
                if not covered_by:failures.append(dict(doc_key=key,role=role,gold_span=[a,b]))
            for j,win in enumerate(windows):
                encoded=prepcode.encode_window(tokenizer,pre,win,gold,sentids)
                if j in blind_reference:assert all(np.array_equal(encoded[k],blind_reference[j][k]) for k in ('roleblind_ids','roleblind_mask'))
                else:blind_reference[j]={k:encoded[k].copy() for k in ('roleblind_ids','roleblind_mask')}
                row_indices.append(len(rows));rows.append(dict(id=qid+f'::window={j}',query_index=qi,doc_key=key,role=role,window_index=j,start_word=win['start_word'],end_word_exclusive=win['end_word_exclusive'],local_gold_count=int(np.sum(encoded['targets'][:,0]!=0))))
                for k,v in encoded.items():arrays[k].append(v)
            queries.append(dict(id=qid,doc_key=key,source_url=item['source_url'],event_type=etype,trigger=list(trigger),role=role,capacity=capacity,gold_spans=[list(s) for s in gold],window_rows=row_indices,gold_coverage_window_indices=coverage))
    assert gold_count==2023 and len(source)==871 and len(queries)==3261
    if failures:dump(REPEATED/'test_coverage_failure.json',dict(failures=failures));raise RuntimeError('TEST gold coverage incomplete; no inference allowed')
    test_urls={e['source_url'] for e in events}
    for split in ('train','dev'):assert test_urls.isdisjoint({r['source_url'] for r in read_lines(ROOT/'data'/f'events_{split}.jsonl')})
    outputs={};directory.mkdir(parents=True,exist_ok=True)
    for name,value in (('events',events),('queries',queries),('rows',rows)):
        path=directory/f'{name}_test.jsonl';dump_lines(path,value);outputs[str(path.resolve())]=sha(path)
    path=directory/'encoded_test.npz';np.savez_compressed(path,**{k:np.stack(v) for k,v in arrays.items()});outputs[str(path.resolve())]=sha(path)
    manifest=dict(status='TEST_PREPARED_CPU_ONLY_NO_MODEL_FORWARD',created_epoch=time.time(),repetition_preparation_sha256=sha(REPEATED/'preparation_manifest.json'),source_sha256=sha(prepcode.SOURCE/'data/test.jsonlines'),base_preparation_code_sha256=sha(ROOT/'prepare_data.py'),new_preparation_code_sha256=sha(Path(__file__)),outputs=outputs,statistics=dict(events=len(events),source_urls=len(test_urls),role_queries=len(queries),model_window_rows=len(rows),gold_links=gold_count,covered_gold_links=covered,windows_per_event=dict(window_counts),null_role_queries=sum(not q['gold_spans'] for q in queries),multi_value_queries=sum(len(q['gold_spans'])>1 for q in queries),duplicate_canonical_gold_links=sum(len(q['gold_spans'])-len(set(map(tuple,q['gold_spans']))) for q in queries),max_field_subtokens=dict(max_fields),empty_words_mapped_UNK=empty_words),test_neural_inference=False);dump(manifest_path,manifest);print(json.dumps(dict(status=manifest['status'],statistics=manifest['statistics']),ensure_ascii=False))


def validate_test_preparation():
    m=read_json(ROOT/'data/confirmation_test/prepared_manifest.json');assert m['test_neural_inference'] is False;assert m['source_sha256']==sha(prepcode.SOURCE/'data/test.jsonlines');assert m['base_preparation_code_sha256']==sha(ROOT/'prepare_data.py');assert m['new_preparation_code_sha256']==sha(Path(__file__));assert m['repetition_preparation_sha256']==sha(REPEATED/'preparation_manifest.json')
    for name,digest in m['outputs'].items():assert sha(name)==digest,name
    return m


def test_guard():
    validate_repetition();selected=lock_selected();validate_test_preparation();path=ROOT/'results/causal_dev_selection_freeze.json';freeze=read_json(path)
    assert freeze['status']=='FROZEN_BEFORE_TEST_NEURAL_INFERENCE','Causal selection must be explicitly frozen before TEST'
    assert freeze['selected_checkpoint_manifest_sha256']==sha(REPEATED/'selected_checkpoint_manifest.json'),'Causal freeze must lock actual9selected checkpoints'
    assert isinstance(freeze['primary_selection'],dict) and freeze['primary_selection'],'No causal primary selection recorded'
    assert selected['created_epoch']<=freeze['created_epoch']<time.time(),'Freeze chronology inconsistent'
    for name,digest in selected['source_summary_hashes'].items():assert sha(name)==digest,name
    return selected,freeze,path


def evaluate_test():
    selected,freeze,freeze_path=test_guard();directory=ROOT/'results/confirmation_test'
    if (directory/'execution_manifest.json').exists():raise RuntimeError('TEST evaluation already started; no silent rerun/search')
    droot=ROOT/'data/confirmation_test'
    with np.load(droot/'encoded_test.npz',allow_pickle=False) as f:arrays={k:f[k].copy() for k in f.files}
    data=dict(arrays=arrays,rows=read_lines(droot/'rows_test.jsonl'),queries=read_lines(droot/'queries_test.jsonl'),events=read_lines(droot/'events_test.jsonl'))
    dump(directory/'execution_manifest.json',dict(created_epoch=time.time(),causal_dev_freeze_path=str(freeze_path.resolve()),causal_dev_freeze_sha256=sha(freeze_path),selected_checkpoint_manifest_sha256=sha(REPEATED/'selected_checkpoint_manifest.json'),test_preparation_manifest_sha256=sha(droot/'prepared_manifest.json'),selected_on_dev=True,test_threshold_search=False))
    old=read_json(ROOT/'protocol.json');out={}
    for tag,rec in selected['selected'].items():
        seed,arm,epoch=rec['seed'],rec['arm'],rec['epoch'];event('test_evaluation_start',tag=tag);base.seed_all(seed);model=base.SpanModel(old['models']['pretrained_path'],frozen=arm=='frozen_encoder');model.load_state_dict(load_file(rec['checkpoint']['path']));model.to('cuda').eval();assert base.state_hash(model)==rec['checkpoint']['state_hash'];out[tag]=evaluate(model,data,arm,seed,epoch,directory,split='test',fixed_threshold=rec['threshold']);del model;gc.collect();torch.cuda.empty_cache();event('test_evaluation_complete',tag=tag)
    dump(directory/'summary.json',dict(status='TEST_OUTPUTS_COMPLETE_PENDING_INDEPENDENT_AUDIT',completed_epoch=time.time(),models=out,test_threshold_search=False,all_selections_from_dev=True,causal_dev_freeze_sha256=sha(freeze_path),scope='Full-task TEST competence only; separate frozen causal experiment required for mechanism claims'))


def self_check():
    p=config();assert p['base_protocol_sha256']==sha(ROOT/'protocol.json');assert p['base_preparation_manifest_sha256']==sha(ROOT/'data/prepared_manifest.json');assert p['new_seeds']==list(SEEDS) and p['arms']==list(ARMS) and p['threshold_grid']==list(THRESHOLDS)
    a=base.self_check();assert a['status']=='PASS';return dict(status='PASS',cpu_only=True,base_math_checks=a['checks'],test_model_forward=False,production_files_modified=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=('prepare','train','lock','prepare_test','evaluate_test'));parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:print(json.dumps(self_check()))
    elif args.phase=='prepare':prepare_repetition()
    elif args.phase=='train':
        for seed in ([args.seed] if args.seed is not None else SEEDS):train_seed(seed)
        if all((REPEATED/f'seed_{s}/summary.json').exists() for s in SEEDS):print(json.dumps(dict(status=lock_selected()['status'])))
    elif args.phase=='lock':print(json.dumps(dict(status=lock_selected()['status'])))
    elif args.phase=='prepare_test':prepare_test()
    elif args.phase=='evaluate_test':evaluate_test()
    else:parser.error('Provide phase or self-check')
