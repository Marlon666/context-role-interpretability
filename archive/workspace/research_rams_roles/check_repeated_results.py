"""Secondary repeated-run checks by implementation author; CPU and no production imports."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import traceback
import numpy as np
from check_pilot_results import Check,sha,checkpoint,brute_candidates,direct_predictions,score,THRESHOLDS,ARMS
ROOT=Path(__file__).resolve().parent
REPEATED=ROOT/'results/repeated'


def check_seed(a,seed,arrays,rows,queries,events,pilot_initial):
    directory=REPEATED/f'seed_{seed}';summary=a.read(directory/'summary.json');execution=a.read(directory/'execution_manifest.json');schedule=a.read(ROOT/'data/repeated'/f'schedule_s{seed}.json')
    a.need(execution['seed']==seed and summary['seed']==seed,'correct repeated seed');a.need(execution['planned_updates']==5148 and execution['warmup_updates']==515,'fixed update budget');a.need(not summary['test_neural_inference'] and not execution['test_neural_inference'],'no TEST training selection')
    a.file(REPEATED/'preparation_manifest.json',execution['preparation_manifest_sha256']);a.file(ROOT/'repetition_protocol.json',execution['repetition_protocol_sha256']);a.file(ROOT/'data/repeated'/f'schedule_s{seed}.json',execution['training_schedule_sha256'])
    initial=Path(execution['initial_checkpoint']['path']);a.file(initial,execution['initial_checkpoint']['sha256']);initial_hash=checkpoint(a,initial)
    for k in ('state_hash','encoder_state_hash','head_state_hash'):a.need(initial_hash[k]==execution['initial_checkpoint'][k],f'seed{seed}/initial actual/{k}')
    a.need(initial_hash['encoder_state_hash']==pilot_initial['encoder_state_hash'],f'seed{seed}/same pretrained encoder');a.need(initial_hash['head_state_hash']!=pilot_initial['head_state_hash'],f'seed{seed}/fresh seeded head')
    curves={};chosen={};parameters={}
    for arm in ARMS:
        tag=f'{arm}_s{seed}';training=a.read(directory/'training'/f'{tag}.json');a.need(training['complete'] and training['steps']==5148 and training['epochs']==3,tag+'/complete3epochs');a.need(training['initial_state_hash']==initial_hash['state_hash'],tag+'/same seed initial');a.need([x['step'] for x in training['training']]==list(range(1,5149)),tag+'/all steps')
        batches=[(ep['epoch'],len(ix)) for ep in schedule for ix in ep['batches']]
        for row,(epoch,n) in zip(training['training'],batches):
            a.need(row['epoch']==epoch and row['batch_count']==n,tag+'/same scheduled exposures');a.need(np.isfinite(row['loss']) and row['loss']>=0 and np.isfinite(row['gradient_norm_before_clip']),tag+'/finite logs');step=row['step'];factor=step/515 if step<515 else (5148-step)/(5148-515)
            for lr in row['learning_rates_after_step']:a.near(lr,3e-5*factor,tag+'/fixed LR',1e-12,1e-10)
        curves[arm]=[];parameters[arm]={}
        for epoch in (1,2,3):
            etag=tag+f'_epoch{epoch}';ev=a.read(directory/'evaluation'/f'{etag}_dev.json');record=training['dev_curve'][epoch-1];cp=record['checkpoint'];a.file(cp['path'],cp['sha256']);actual=checkpoint(a,cp['path'],initial);parameters[arm][str(epoch)]=actual
            for key in ('state_hash','encoder_state_hash','head_state_hash'):a.need(actual[key]==cp[key],etag+'/actual checkpoint '+key)
            a.need(ev['state_before']==actual['state_hash']==ev['state_after'],etag+'/evaluation immutable');a.need(actual['changed_tensor_counts']['span_head']>0,etag+'/head updated')
            a.need((actual['encoder_state_hash']==initial_hash['encoder_state_hash'])==(arm=='frozen_encoder'),etag+'/encoder frozen only correct arm')
            path=directory/'raw'/f'{etag}_dev.npz';a.file(path,ev['raw_sha256']);raw=a.arrays(path);meta=a.read(path.with_suffix('.json'));a.need(meta['ids']==[r['id'] for r in rows] and meta['seed']==seed and meta['split']=='dev',etag+'/all DEV raw ids/seed');a.need(raw['logits'].shape==(len(rows),512,4) and np.isfinite(raw['logits']).all(),etag+'/complete finite raw logits');a.need(meta['checkpoint_state_hash']==actual['state_hash'] and meta['evaluation_precision']=='FP32' and meta['evaluation_batch_size']==16 and meta['unmasked_logits'],etag+'/raw provenance')
            candidate_path=directory/'candidates'/f'{etag}_dev_windows.jsonl';a.file(candidate_path,ev['candidates_sha256']);saved=a.read(candidate_path,True);a.need([r['id'] for r in saved]==meta['ids'],etag+'/all candidate ids')
            candidates,loss=brute_candidates(a,raw['logits'],arrays,rows,saved);a.need(np.allclose(raw['per_row_loss'],loss,atol=2e-6,rtol=2e-6),etag+'/CPU PIT loss');a.near(ev['loss'],loss.mean(),etag+'/mean DEV loss',2e-6,2e-6)
            grid={};preds={}
            for threshold in THRESHOLDS:
                preds[threshold]=direct_predictions(candidates,queries,threshold);grid[threshold]=score(preds[threshold],events)
                for k,v in grid[threshold].items():a.near(ev['threshold_grid'][str(threshold)]['primary'][k],v,etag+f'/grid{threshold}/'+k)
            best=min(THRESHOLDS,key=lambda t:(-grid[t]['f1'],abs(t),t));a.need(ev['threshold']==best and ev['threshold_selected_on_dev'] and not ev['test_threshold_search'],etag+'/DEV-only best threshold')
            prediction_path=directory/'predictions'/f'{etag}_dev_official.jsonl';a.file(prediction_path,ev['prediction_sha256']);saved_preds=a.read(prediction_path,True);a.need([r['doc_key'] for r in saved_preds]==[e['doc_key'] for e in events],etag+'/all event predictions')
            from collections import Counter
            for row in saved_preds:
                val=row['predictions'][0];counter=Counter((tuple(val[0]),tuple(v[:2]),v[2]) for v in val[1:]);a.need(counter==preds[best].get(row['doc_key'],Counter()),etag+'/official file exact Counter')
            for key,value in grid[best].items():a.near(ev['metrics']['primary'][key],value,etag+'/selected metric/'+key)
            curves[arm].append(dict(epoch=epoch,threshold=best,primary=grid[best],dev_loss=float(loss.mean())))
        chosen[arm]=min(curves[arm],key=lambda x:(-x['primary']['f1'],x['epoch'],abs(x['threshold']),x['threshold']));a.need(training['selected_epoch']==chosen[arm]['epoch'] and training['selected_threshold']==chosen[arm]['threshold'],tag+'/final DEV selection');a.need(summary['selected'][arm]['epoch']==chosen[arm]['epoch'] and summary['selected'][arm]['threshold']==chosen[arm]['threshold'],tag+'/summary selection')
        for k,v in chosen[arm]['primary'].items():a.near(summary['selected'][arm]['metrics']['primary'][k],v,tag+'/summary metric/'+k)
    return dict(selected=chosen,curves=curves,initial_state=initial_hash,parameter_changes=parameters,full_minus_roleblind=chosen['full']['primary']['f1']-chosen['roleblind']['primary']['f1'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(29,43));args=parser.parse_args();a=Check();a.file(__file__);a.file(ROOT/'check_pilot_results.py');derived={}
    try:
        manifest=a.read(REPEATED/'preparation_manifest.json')
        for name,h in manifest['sources'].items():a.file(ROOT/name,h)
        for category in ('protected_pilot_hashes','schedule_hashes'):
            for name,h in manifest[category].items():a.file(name,h)
        preparation=a.read(ROOT/'data/prepared_manifest.json')
        for family in ('input_hashes','output_hashes'):
            for name,h in preparation[family].items():a.file(name,h)
        arrays=a.arrays(ROOT/'data/encoded_dev.npz');rows=a.read(ROOT/'data/rows_dev.jsonl',True);queries=a.read(ROOT/'data/queries_dev.jsonl',True);events=a.read(ROOT/'data/events_dev.jsonl',True);pilot=a.read(ROOT/'results/execution_manifest.json')['initial_checkpoint']
        for seed in ([args.seed] if args.seed else (29,43)):derived[str(seed)]=check_seed(a,seed,arrays,rows,queries,events,pilot)
        if args.seed is None:
            a.need(derived['29']['initial_state']['head_state_hash']!=derived['43']['initial_state']['head_state_hash'],'seed29/43 distinct head initialization')
            locked=a.read(REPEATED/'selected_checkpoint_manifest.json');a.need(locked['status']=='ALL9_DEV_SELECTIONS_LOCKED_BEFORE_TEST' and len(locked['selected'])==9 and not locked['test_neural_inference'],'all9 selections locked before TEST');a.file(REPEATED/'preparation_manifest.json',locked['repetition_preparation_sha256'])
            for name,h in locked['source_summary_hashes'].items():a.file(name,h)
            pilot_selected=a.read(ROOT/'results/summary.json')['selected']
            for seed in (17,29,43):
                for arm in ARMS:
                    x=locked['selected'][f'{arm}_s{seed}'];selection=pilot_selected[arm] if seed==17 else derived[str(seed)]['selected'][arm];a.need(x['seed']==seed and x['arm']==arm and x['epoch']==selection['epoch'] and x['threshold']==selection['threshold'],'locked selected correct');a.file(x['checkpoint']['path'],x['checkpoint']['sha256'])
                    primary=selection['metrics']['primary'] if seed==17 else selection['primary']
                    for key,value in primary.items():a.near(x['dev_primary'][key],value,'locked selected metric/'+key)
    except Exception as error:a.need(False,'check exception',dict(error=str(error),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.need(sha(path)==h,'unchanged during check/'+path)
    out=dict(status='PASS' if not a.failures else 'FAIL',authorship_scope='Secondary checks by runner author; separate brute-force decoding/Counter/loss implementation,not an independent-author audit.',checks=a.count,failures=a.failures,derived=derived,input_sha256=a.hashes,runtime=dict(device='CPU',model_forward=False,torch_imported=False,test_model_outputs_read=False),timestamp_utc=datetime.now(timezone.utc).isoformat(),limits=['DEVELOPMENT results selected on DEV,not independent-test claims.','Endpoint bytes and saved training records checked;optimization and transformer inference not rerun.','Full-task competence and role sensitivity do not establish the causal interpretation.'])
    path=REPEATED/(f'seed_{args.seed}/secondary_results_checks.json' if args.seed else 'secondary_results_checks.json');path.write_text(json.dumps(out,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8');print(json.dumps(dict(status=out['status'],checks=a.count,failures=a.failures[:3],selected={s:v['selected'] for s,v in derived.items()}),ensure_ascii=False));return 1 if a.failures else 0


if __name__=='__main__':raise SystemExit(main())
