"""Frozen schedules -> all training runs -> locked checkpoints -> final evaluation.

Run --prepare-only for tokenizer/CPU preparation without loading model weights.
The substantive run rechecks all preparation and freezes its manifest before
training. No test output is used for checkpoint, arm, prompt or gate selection.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
import traceback
import torch
from transformers import AutoTokenizer
import dataset as data
import metrics
import engine as em

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';DATA=ROOT/'data';SCHEDULES=ROOT/'schedules'
SOURCES=('protocol.json','dataset.py','engine.py','metrics.py','run_study.py')
EVALUATION_SPLITS=('dev','test','permutation','paraphrase')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()


def rng_for(seed,namespace):
    return random.Random(int(hashlib.sha256(f'rd2:{seed}:{namespace}'.encode()).hexdigest()[:16],16))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def stable_json(path,value):
    path=Path(path)
    if path.exists():
        assert em.read(path)==value,f'Prepared/frozen artifact changed: {path}'
    else:em.save(path,value)


def stable_rows(path,rows):
    path=Path(path)
    if path.exists():
        assert read_rows(path)==rows,f'Prepared/frozen rows changed: {path}'
    else:em.rows_save(path,rows)


def prepare_data():
    datasets={
      'train':data.build_rows('train',orders=(0,1,2)),
      'generic_train':data.build_generic('train',orders=(0,1,2)),
      'dev':data.build_rows('dev')+data.build_generic('dev'),
      'test':data.build_rows('test')+data.build_generic('test'),
      'permutation':data.build_challenge(),
      'paraphrase':data.build_question_challenge(),
    }
    expected={'train':31104,'generic_train':7776,'dev':1620,'test':9720,'permutation':5184,'paraphrase':1728}
    assert {k:len(v) for k,v in datasets.items()}==expected
    ids=set();row_hashes=[]
    for name,rows in datasets.items():
        for r in rows:
            assert r['id'] not in ids,('Duplicate cross-file ID',r['id']);ids.add(r['id'])
            row_hashes.append({'id':r['id'],'data_file':name+'.jsonl','row_sha256':canonical_hash(r),
                               'user_sha256':hashlib.sha256(r['user'].encode('utf-8')).hexdigest()})
        stable_rows(DATA/f'{name}.jsonl',rows)
    stable_rows(DATA/'row_hashes.jsonl',row_hashes)
    stable_json(OUT/'study_dataset_check.json',data.self_check())
    stable_json(OUT/'study_metrics_check.json',metrics.self_check())
    return datasets


def cpu_tokenizer(p):
    """Use the exact Engine.tokenize implementation without model construction."""
    obj=object.__new__(em.Engine)
    obj.p=p;obj.tok=AutoTokenizer.from_pretrained(em.WORK/p['model'],local_files_only=True,padding_side='left')
    obj.labels=[obj.tok.encode(c,add_special_tokens=False)[0] for c in 'ABC'];obj.encoding={}
    assert all(obj.tok.encode(c,add_special_tokens=False)==[i] for c,i in zip('ABC',obj.labels))
    return obj


def prepare_schedules(tokenizer,datasets,p):
    train=datasets['train'];generic=datasets['generic_train']
    ri={r['id']:r for r in train+generic};pools={t:[r['id'] for r in train if r['task']==t] for t in data.TASKS}
    counterpart={(r['context_id'],r['task'],r['order'],r['question_set'],r['prompt_variant']):r['id'] for r in train}
    assert len(counterpart)==len(train)
    schedules={};scheduled_ids=set()
    for seed in p['training']['seeds']:
        mainrng=rng_for(seed,'main_sampling');entries=[]
        for step in range(1,p['training']['steps']+1):
            main=mainrng.sample(pools['support'],4)+mainrng.sample(pools['factual'],4)
            mainrng.shuffle(main)
            entry={'step':step,'main':main}
            for task in ('source','order'):
                entry[task]=[counterpart[(ri[i]['context_id'],task,ri[i]['order'],ri[i]['question_set'],ri[i]['prompt_variant'])] for i in main]
            scheduled_ids.update(main+entry['source']+entry['order']);entries.append(entry)
        schedules[seed]=entries
    # Only train scheduled main/source/order plus the generic TRAIN pool are
    # tokenized for matching; DEV/TEST never influence sampling or matching.
    generic_by_length=defaultdict(list)
    for r in generic:generic_by_length[tokenizer.tokenize(r)['tokens']].append(r['id'])
    available_lengths=sorted(generic_by_length)
    for i in sorted(scheduled_ids):tokenizer.tokenize(ri[i])
    budget={}
    for seed,entries in schedules.items():
        auxrng=rng_for(seed,'generic_length_matching');diffs=[]
        for entry in entries:
            selected=[];matches=[]
            for source_id in entry['source']:
                length=tokenizer.encoding[source_id]['tokens']
                distance=min(abs(v-length) for v in available_lengths)
                bucket=auxrng.choice([v for v in available_lengths if abs(v-length)==distance])
                generic_id=auxrng.choice(generic_by_length[bucket]);selected.append(generic_id)
                matches.append({'source_id':source_id,'source_tokens':length,'generic_id':generic_id,
                                'generic_tokens':bucket,'signed_token_difference':bucket-length})
                diffs.append(bucket-length)
            entry['generic']=selected;entry['generic_length_matches']=matches
            assert len(entry['main'])==8 and all(len(entry[k])==8 for k in ('source','order','generic'))
        stable_json(SCHEDULES/f'{seed}.json',entries)
        budget[str(seed)]={arm:{'examples':sum(len(e[arm]) for e in entries),
                                'tokens':sum(tokenizer.encoding[i]['tokens'] for e in entries for i in e[arm])}
                          for arm in ('main','source','order','generic')}
        budget[str(seed)]['matching']={'unit_token_buckets':True,'only_train_used':True,
            'mean_signed_difference':sum(diffs)/len(diffs),'mean_absolute_difference':sum(abs(x) for x in diffs)/len(diffs),
            'max_absolute_difference':max(abs(x) for x in diffs),'exact_match_fraction':sum(x==0 for x in diffs)/len(diffs)}
    audit=[]
    for i in sorted(tokenizer.encoding):
        assert i in ri and ri[i]['split']=='train'
        e=tokenizer.encoding[i];r=ri[i]
        audit.append({'id':i,'task':r['task'],'tokens':e['tokens'],'prefix_length':e['prefix_length'],
                      'token_ids_sha256':canonical_hash(e['input_ids']),'row_sha256':canonical_hash(r),
                      'user_sha256':hashlib.sha256(r['user'].encode('utf-8')).hexdigest(),
                      'scheduled_main_source_order':i in scheduled_ids,'generic_pool':r['task']=='generic'})
    stable_rows(SCHEDULES/'training_token_audit.jsonl',audit)
    stable_json(SCHEDULES/'budgets.json',budget)
    return schedules,ri


def positive_control_sample(dev):
    main=[r for r in dev if r['task']!='generic'];families=sorted({r['family'] for r in main})
    assert len(families)>=3
    keys=[('support',families[0],'cross'),('factual',families[1],'self'),
          ('source',families[2],'cross'),('order',families[0],'self')]
    covered={(t,f) for t,f,_ in keys}
    for f in families:
        for task in data.TASKS:
            if (task,f) not in covered:keys.append((task,f,'self' if len(keys)%2 else 'cross'))
    selected=[];seen=set()
    for task,f,condition in keys:
        pool=[r for r in main if r['task']==task and r['family']==f and
              ('self' if r['gold_events']['support']==r['gold_events']['source'] else 'cross')==condition]
        r=min(pool,key=lambda r:hashlib.sha256(('positive:'+r['id']).encode()).hexdigest())
        selected.append(r);seen.add(r['id'])
    for family in sorted({r['family_name'] for r in dev if r['task']=='generic'}):
        pool=[r for r in dev if r['task']=='generic' and r['family_name']==family]
        r=min(pool,key=lambda r:hashlib.sha256(('positive:'+r['id']).encode()).hexdigest())
        selected.append(r);seen.add(r['id'])
    remainder=sorted([r for r in main if r['id'] not in seen and r['task']=='source'],key=lambda r:hashlib.sha256(('positive-extra:'+r['id']).encode()).hexdigest())
    selected.extend(remainder[:16-len(selected)])
    assert len(selected)==16 and len({r['id'] for r in selected})==16
    assert {r['task'] for r in selected}==set(data.TASKS)|{'generic'}
    stable_json(DATA/'positive_control_sample.json',[{'id':r['id'],'task':r['task'],'family':r['family'],
        'family_name':r['family_name'],'target_alignment':('generic' if r['task']=='generic' else
        'self' if r['gold_events']['support']==r['gold_events']['source'] else 'cross')} for r in selected])
    return selected


def freeze_manifest(datasets,p):
    source_hashes={s:em.digest(ROOT/s) for s in SOURCES}
    data_hashes={str(path.relative_to(ROOT)):em.digest(path) for path in sorted(DATA.glob('*')) if path.is_file()}
    schedule_hashes={str(path.relative_to(ROOT)):em.digest(path) for path in sorted(SCHEDULES.glob('*')) if path.is_file()}
    pilot_files=list((ROOT/'development_snapshot').rglob('*'))+list(OUT.glob('pilot*'))
    for name in ('training_preflight.json','positive_controls_pilot_nonzero.json'):
        if (OUT/name).exists():pilot_files.append(OUT/name)
    pilot_hashes={str(path.relative_to(ROOT)):em.digest(path) for path in sorted(set(pilot_files)) if path.is_file()}
    core={'sources':source_hashes,'data':data_hashes,'schedules':schedule_hashes,'development_evidence':pilot_hashes,
          'rows':{k:len(v) for k,v in datasets.items()},'seeds':p['training']['seeds'],'arms':p['training']['arms'],
          'steps':p['training']['steps'],'fixed_final_step':300,'no_test_selection':True,
          'training_orders':[0,1,2],'training_question_variants':[0,1],
          'schedule_rng':'Independent SHA-derived Python RNGs for main sampling and generic length matching; model initialization uses torch seed separately.',
          'development_disclosure':'DEV feasibility and engineering outputs were observed before this freeze. Archived pilot sources may contain earlier support wording. No pilot adapter is reused.'}
    path=OUT/'study_manifest.json'
    if path.exists():
        old=em.read(path);assert old['frozen']==core,'Study manifest mismatch; refuse mixed/stale experiment'
    else:
        assert not any((OUT/'test').glob('*.jsonl')),'Final test outputs exist before study freeze'
        em.save(path,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'test_outputs_exist':False,'frozen':core})
    return em.digest(path),core


def adapter_hash(engine):
    h=hashlib.sha256()
    for name,tensor in sorted(engine.state().items()):
        h.update(name.encode());h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


_CHECKPOINT_STATE_HASHES={}
def checkpoint_state_hash(path):
    key=(str(path),em.digest(path))
    if key not in _CHECKPOINT_STATE_HASHES:
        state=torch.load(path,map_location='cpu',weights_only=True)['state'];h=hashlib.sha256()
        for name,tensor in sorted(state.items()):h.update(name.encode());h.update(tensor.contiguous().numpy().tobytes())
        _CHECKPOINT_STATE_HASHES[key]=h.hexdigest()
    return _CHECKPOINT_STATE_HASHES[key]


class Study:
    def __init__(self,engine,datasets,manifest_hash):
        self.engine=engine;self.datasets=datasets;self.manifest_hash=manifest_hash;self.baselines={};self.index={}

    def evaluate(self,split,key,spec_name,checkpoint=None,current_state=False):
        rows=self.datasets[split];folder=OUT/split;folder.mkdir(exist_ok=True)
        pred_path=folder/f'{key}.jsonl';summary_path=folder/f'{key}.summary.json'
        token_path=folder/f'{key}.tokens.jsonl';meta_path=folder/f'{key}.manifest.json'
        expected={'study_manifest_sha256':self.manifest_hash,'split':split,'key':key,'spec':spec_name,
          'spec_values':em.SPECS[spec_name],'data_sha256':em.digest(DATA/f'{split}.jsonl'),
          'checkpoint':str(checkpoint) if checkpoint else None,'checkpoint_sha256':em.digest(checkpoint) if checkpoint else None,
          'rows':len(rows)}
        reusable=False
        if meta_path.exists() and pred_path.exists() and summary_path.exists() and token_path.exists():
            meta=em.read(meta_path)
            reusable=meta.get('complete') and meta.get('input')==expected and all(
                path.exists() and em.digest(path)==meta.get('files',{}).get(label)
                for label,path in (('predictions',pred_path),('summary',summary_path),('tokens',token_path)))
        if reusable:
            result=read_rows(pred_path);assert [r['id'] for r in result]==[r['id'] for r in rows]
            em.log('reuse_evaluation',split=split,key=key)
        else:
            if checkpoint is not None:
                if current_state:assert adapter_hash(self.engine)==checkpoint_state_hash(checkpoint),'Callback current adapter differs from its checkpoint'
                else:self.engine.load(checkpoint)
            em.log('evaluation_start',split=split,key=key)
            result=self.engine.score(rows,em.SPECS[spec_name])
            assert [r['id'] for r in result]==[r['id'] for r in rows]
            em.rows_save(pred_path,result)
            summary=metrics.summarize(rows,result,None if key=='base' else self.baselines[split])
            em.save(summary_path,summary)
            token_rows=[{'id':r['id'],'tokens':self.engine.tokenize(r)['tokens'],
                         'prefix_length':self.engine.tokenize(r)['prefix_length'],
                         'user_sha256':hashlib.sha256(r['user'].encode('utf-8')).hexdigest()} for r in rows]
            em.rows_save(token_path,token_rows)
            em.save(meta_path,{'complete':True,'input':expected,'files':{'predictions':em.digest(pred_path),
                'summary':em.digest(summary_path),'tokens':em.digest(token_path)}})
            em.log('evaluation_complete',split=split,key=key)
        if key=='base':self.baselines[split]=result
        self.index.setdefault(split,{})[key]={'predictions':str(pred_path.relative_to(ROOT)),
            'summary':str(summary_path.relative_to(ROOT)),'manifest':str(meta_path.relative_to(ROOT)),
            'predictions_sha256':em.digest(pred_path),'summary_sha256':em.digest(summary_path),'manifest_sha256':em.digest(meta_path)}
        em.save(OUT/'summary_index.json',{'study_manifest_sha256':self.manifest_hash,'evaluations':self.index})
        return result


def run_positive_controls(engine,sample,arm,seed,path,manifest_hash):
    tag=f'{arm}_s{seed}_step300';output=OUT/f'positive_controls_{tag}.json';meta=OUT/f'positive_controls_{tag}.manifest.json'
    expected={'study_manifest_sha256':manifest_hash,'checkpoint_sha256':em.digest(path),
              'sample_ids':[r['id'] for r in sample],'sample_definition_sha256':em.digest(DATA/'positive_control_sample.json')}
    engine.load(path)  # Required even after Engine.train returns a resumable final.
    assert adapter_hash(engine)==checkpoint_state_hash(path)
    if output.exists() and meta.exists():
        saved=em.read(meta)
        if saved.get('input')==expected and saved.get('output_sha256')==em.digest(output):return
    engine.positive_controls(sample,tag)
    em.save(meta,{'input':expected,'output_sha256':em.digest(output),'complete':True})


def lock_checkpoints(checkpoints,p,manifest_hash):
    models={};initial_by_seed=defaultdict(set)
    for (arm,seed),path in checkpoints.items():
        run=f'{arm}_s{seed}';training=em.read(OUT/f'{run}_training.json')
        assert training['complete'] and training['steps']==300
        assert training['checkpoint_sha256']==em.digest(path)
        initial=Path(training['initial_checkpoint']);state_hash=checkpoint_state_hash(initial)
        initial_by_seed[seed].add(state_hash)
        models[run]={'arm':arm,'seed':seed,'step':300,'checkpoint':str(path),'checkpoint_sha256':em.digest(path),
          'adapter_state_sha256':checkpoint_state_hash(path),'initial_checkpoint':str(initial),
          'initial_checkpoint_sha256':em.digest(initial),'initial_adapter_state_sha256':state_hash,
          'training_log':str((OUT/f'{run}_training.json').relative_to(ROOT)),
          'training_log_sha256':em.digest(OUT/f'{run}_training.json')}
    assert len(models)==8 and all(len(hashes)==1 for hashes in initial_by_seed.values()),'Within-seed adapter initializations differ'
    core={'study_manifest_sha256':manifest_hash,'models':models,'selection':'All four arms, both seeds, fixed step300. No selection.',
          'identical_initialization_within_seed':True,'all_training_completed_before_first_test':True}
    path=OUT/'final_checkpoint_manifest.json'
    if path.exists():assert em.read(path)['locked']==core,'Locked final checkpoint manifest changed'
    else:
        assert not any((OUT/'test').glob('*.jsonl')),'Test outputs preceded final checkpoint lock'
        em.save(path,{'locked_at_utc':datetime.now(timezone.utc).isoformat(),'locked':core})
    return models


def main(prepare_only=False):
    OUT.mkdir(exist_ok=True);p=em.read(ROOT/'protocol.json')
    assert p['training']['steps']==300 and p['training']['main_batch']==8 and p['training']['aux_batch']==8
    assert p['training']['main_loss_weight']==1 and p['training']['aux_loss_weight']==1
    datasets=prepare_data();sample=positive_control_sample(datasets['dev'])
    # Preparation can run independently on CPU, before root approves GPU work.
    tokenizer=cpu_tokenizer(p)
    schedules,row_index=prepare_schedules(tokenizer,datasets,p)
    preparation={'status':'PASS','gpu_model_loaded':False,'rows':{k:len(v) for k,v in datasets.items()},
                 'training_tokenized_rows':len(tokenizer.encoding),'positive_control_ids':[r['id'] for r in sample],
                 'sources':{s:em.digest(ROOT/s) for s in SOURCES}}
    em.save(OUT/'preparation_check.json',preparation)
    if prepare_only:
        print(json.dumps(preparation,ensure_ascii=True));return
    manifest_hash,frozen=freeze_manifest(datasets,p)
    engine=em.Engine(p)
    # Reuse only tokenizer encodings checked by the exact same Engine.tokenize.
    engine.encoding=tokenizer.encoding;del tokenizer
    preflight=em.read(OUT/'training_preflight.json')
    engine.micro=int(preflight['microbatch']);engine.checkpointing=bool(preflight['checkpointing'])
    assert engine.micro in (2,4,8)
    stable_json(OUT/'study_training_configuration.json',{'microbatch':engine.micro,'checkpointing':engine.checkpointing,
        'preflight_sha256':em.digest(OUT/'training_preflight.json'),'same_for_all_arms':True})
    before=engine.weight_hash()
    stable_json(OUT/'study_original_model_hash.json',{'before':before,'model':p['model'],'revision':p['revision']})
    study=Study(engine,datasets,manifest_hash)
    study.evaluate('dev','base','base')
    checkpoints={}
    def callback(path,arm,seed,step):
        # Do not load a different checkpoint or baseline adapter during training.
        study.evaluate('dev',f'{arm}_s{seed}_step{step}_full','full',path,current_state=True)
    for seed in p['training']['seeds']:
        for arm in p['training']['arms']:
            path=engine.train(arm,seed,schedules[seed],row_index,callback)
            engine.load(path)
            assert adapter_hash(engine)==checkpoint_state_hash(path)
            # Register/recover the learning-curve artifact on a resumed run.
            # This happens only AFTER training has returned, never in callback.
            monitor=ROOT/'checkpoints'/f'{arm}_s{seed}_step100.pt'
            assert monitor.exists(),'Missing fixed-step100 checkpoint'
            study.evaluate('dev',f'{arm}_s{seed}_step100_full','full',monitor)
            engine.load(path)
            # A completed checkpoint can exist if its callback was interrupted.
            study.evaluate('dev',f'{arm}_s{seed}_step300_full','full',path,current_state=True)
            run_positive_controls(engine,sample,arm,seed,path,manifest_hash)
            checkpoints[arm,seed]=path
    models=lock_checkpoints(checkpoints,p,manifest_hash)
    for split in ('test','permutation','paraphrase'):
        study.evaluate(split,'base','base')
        for seed in p['training']['seeds']:
            for arm in p['training']['arms']:
                path=checkpoints[arm,seed]
                study.evaluate(split,f'{arm}_s{seed}_step300_full','full',path)
                if arm=='main_only':
                    specs=[s for s in em.SPECS if s not in ('base','full')] if split=='test' else ['context_only','answer_only']
                elif arm=='source' and split=='test':specs=['context_only','answer_only']
                else:specs=[]
                for spec in specs:study.evaluate(split,f'{arm}_s{seed}_step300_{spec}',spec,path)
    replay=engine.score(datasets['test'],em.SPECS['base'])
    em.rows_save(OUT/'test/base_replay.jsonl',replay)
    assert replay==study.baselines['test'],'Base replay differs after all interventions'
    after=engine.weight_hash();assert after==before,'Original base parameters changed'
    assert all(em.digest(ROOT/name)==sha for name,sha in frozen['sources'].items()),'Frozen source changed during run'
    assert all(em.digest(ROOT/name)==sha for name,sha in frozen['data'].items()),'Frozen data changed during run'
    assert all(em.digest(ROOT/name)==sha for name,sha in frozen['schedules'].items()),'Frozen schedules changed during run'
    assert all(not layer.self_attn.k_proj._forward_hooks and not layer.self_attn.v_proj._forward_hooks for layer in engine.layers)
    counts={split:len(items) for split,items in study.index.items()}
    assert counts['dev']==17 and counts['test']==31 and counts['permutation']==13 and counts['paraphrase']==13
    em.save(OUT/'integrity.json',{'study_manifest_sha256':manifest_hash,'parameter_hash_before':before,'parameter_hash_after':after,
        'original_parameters_byte_identical':True,'test_base_replay_exact':True,'replayed_test_rows':len(replay),
        'base_replay_sha256':em.digest(OUT/'test/base_replay.jsonl'),'frozen_sources_data_schedules_unchanged':True,
        'no_live_audit_hooks':True,'identical_initialization_within_seed':True,'evaluation_counts':counts,
        'final_checkpoint_manifest_sha256':em.digest(OUT/'final_checkpoint_manifest.json'),
        'summary_index_sha256':em.digest(OUT/'summary_index.json')})
    em.save(OUT/'model_manifest.json',{'base_model':p['model'],'revision':p['revision'],'base_parameter_sha256':before,
                                     'study_manifest_sha256':manifest_hash,'models':models})
    em.log('study_complete',evaluation_counts=counts,original_parameters_unchanged=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    try:main(args.prepare_only)
    except Exception:
        OUT.mkdir(exist_ok=True);em.log('study_failed',traceback=traceback.format_exc());raise
