"""Secondary CPU checks by the runner author; NOT an independent-author audit.

No production imports, model execution, or GPU. Brute-force span decoding and
Counter scoring are recomputed from raw saved outputs rather than trusted tables.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent
ARMS=('full','frozen_encoder','roleblind')
THRESHOLDS=(-3,-2,-1,0,1,2,3)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


class Check:
    def __init__(self):self.count=0;self.failures=[];self.hashes={}
    def need(self,condition,name,detail=None):
        self.count+=1
        if not bool(condition):self.failures.append(dict(check=name,detail=detail))
    def near(self,x,y,name,atol=1e-10,rtol=1e-8):self.need(math.isfinite(float(x)) and math.isfinite(float(y)) and math.isclose(float(x),float(y),abs_tol=atol,rel_tol=rtol),name,dict(actual=float(x),expected=float(y)))
    def file(self,path,expected=None):
        path=Path(path).resolve();value=sha(path);self.hashes[str(path)]=value
        if expected is not None:self.need(value==expected,'file sha/'+str(path))
        return value
    def read(self,path,lines=False):
        self.file(path);text=Path(path).read_text(encoding='utf8');return [json.loads(s) for s in text.splitlines() if s.strip()] if lines else json.loads(text)
    def arrays(self,path):
        self.file(path)
        with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}


def encoder_keys():
    names=['embeddings.word_embeddings.weight','embeddings.position_embeddings.weight','embeddings.LayerNorm.weight','embeddings.LayerNorm.bias']
    for layer in range(6):
        for module in ('attention.q_lin','attention.k_lin','attention.v_lin','attention.out_lin','sa_layer_norm','ffn.lin1','ffn.lin2','output_layer_norm'):
            for suffix in ('weight','bias'):names.append(f'transformer.layer.{layer}.{module}.{suffix}')
    return names


def checkpoint(a,path,initial_path=None):
    a.file(path);order=['encoder.'+n for n in encoder_keys()]+['span_head.weight','span_head.bias'];h=hashlib.sha256();hc={k:hashlib.sha256() for k in ('encoder','span_head')};changes=Counter();squared=Counter()
    original=safe_open(str(initial_path),framework='numpy') if initial_path else None
    with safe_open(str(path),framework='numpy') as f:
        a.need(set(f.keys())==set(order),'complete checkpoint schema')
        for name in order:
            value=f.get_tensor(name);component,relative=name.split('.',1);a.need(value.dtype==np.float32 and np.isfinite(value).all(),'FP32 finite/'+name)
            h.update(f'{name}:torch.float32:{tuple(value.shape)}'.encode());h.update(value.tobytes());hc[component].update(f'{relative}:torch.float32:{tuple(value.shape)}'.encode());hc[component].update(value.tobytes())
            if original is not None:
                before=original.get_tensor(name);same=np.array_equal(value,before);changes[component]+=not same
                left,right=value.reshape(-1),before.reshape(-1)
                for start in range(0,len(left),262144):
                    delta=left[start:start+262144].astype(float)-right[start:start+262144];squared[component]+=float(delta@delta)
    return dict(state_hash=h.hexdigest(),encoder_state_hash=hc['encoder'].hexdigest(),head_state_hash=hc['span_head'].hexdigest(),changed_tensor_counts=dict(changes),parameter_delta_l2={k:float(v**.5) for k,v in squared.items()})


def brute_candidates(a,z,arrays,rows,saved):
    result=[];loss=[]
    for i,row in enumerate(rows):
        start=np.flatnonzero(arrays['start_word'][i]>=0);end=np.flatnonzero(arrays['end_word'][i]>=0)
        legal=(start[:,None]<=end[None,:])&(arrays['word_sentence'][i,start,None]==arrays['word_sentence'][i,end][None,:]);slots=[]
        for slot in (0,1):
            scores=z[i,start,2*slot].astype(float)[:,None]+z[i,end,2*slot+1].astype(float)[None,:];scores[~legal]=-np.inf;index=int(np.argmax(scores));si,ei=np.unravel_index(index,scores.shape);s,e=int(start[si]),int(end[ei]);score=float(scores[si,ei]);null=float(z[i,0,2*slot])+float(z[i,0,2*slot+1]);c=dict(slot=slot,start_word=int(arrays['start_word'][i,s]),end_word=int(arrays['end_word'][i,e]),start_token=s,end_token=e,span_score=score,null_score=null,score=score-null);slots.append(c)
            actual=saved[i]['slots'][slot]
            for key in ('slot','start_word','end_word','start_token','end_token'):a.need(actual[key]==c[key],f'brute decoded row{i} slot{slot}/{key}')
            for key in ('span_score','null_score','score'):a.near(actual[key],c[key],f'brute score row{i} slot{slot}/{key}',1e-12,1e-12)
        result.append(dict(id=row['id'],query_index=row['query_index'],window_index=row['window_index'],slots=slots))
        costs=np.zeros((2,2),float)
        for slot in (0,1):
            for endpoint,key in ((0,'start_valid'),(1,'end_valid')):
                indices=np.flatnonzero(arrays[key][i]);v=z[i,indices,2*slot+endpoint].astype(float);maximum=v.max();normalizer=maximum+np.log(np.exp(v-maximum).sum())
                for targetslot in (0,1):costs[slot,targetslot]+=normalizer-float(z[i,arrays['targets'][i,targetslot,endpoint],2*slot+endpoint])
        loss.append(min(costs[0,0]+costs[1,1],costs[0,1]+costs[1,0])/4)
    return result,np.array(loss)


def direct_predictions(candidates,queries,threshold):
    windows=defaultdict(list)
    for row in candidates:windows[row['query_index']].append(row)
    bydoc=defaultdict(Counter)
    for qi,q in enumerate(queries):
        best={}
        for row in windows[qi]:
            accepted=defaultdict(list)
            for slot in row['slots']:
                if slot['score']>threshold:accepted[(slot['start_word'],slot['end_word'])].append(slot)
            for span,slots in accepted.items():
                slots.sort(key=lambda c:(-c['score'],c['slot']))
                for rank,c in enumerate(slots):
                    key=span+(rank,);choice=(c['score'],c['slot'],row['window_index'])
                    if key not in best or (-choice[0],choice[1],choice[2])<(-best[key][0],best[key][1],best[key][2]):best[key]=choice
        choices=sorted(best.items(),key=lambda kv:(-kv[1][0],kv[0][0],kv[0][1],kv[1][1],kv[0][2],kv[1][2]))[:q['capacity']]
        for (start,end,rank),value in choices:bydoc[q['doc_key']][(tuple(q['trigger']),(start,end),q['role'])]+=1
    return bydoc


def score(predictions,events):
    correct=pc=gc=0
    for event in events:
        gold=Counter((tuple(event['trigger']),tuple(v['span']),v['role']) for v in event['gold_links']);pred=predictions.get(event['doc_key'],Counter());correct+=sum((gold&pred).values());pc+=sum(pred.values());gc+=sum(gold.values())
    return dict(correct=correct,predicted=pc,gold=gc,precision=correct/pc if pc else 0.,recall=correct/gc if gc else 0.,f1=2*correct/(pc+gc) if pc+gc else 0.)


def main():
    a=Check();derived={};a.file(__file__)
    try:
        summary=a.read(ROOT/'results/summary.json');prep=a.read(ROOT/'data/prepared_manifest.json');protocol=a.read(ROOT/'protocol.json');execution=a.read(ROOT/'results/execution_manifest.json');schedule=a.read(ROOT/'data/training_schedule.json')
        a.need(not summary['test_neural_inference'] and not execution['test_neural_inference'],'no TEST inference claim')
        for key,digest in prep['source_hashes'].items():a.file(ROOT/key,digest)
        for family in ('input_hashes','output_hashes'):
            for name,digest in prep[family].items():a.file(name,digest)
        a.file(ROOT/'data/prepared_manifest.json',execution['preparation_manifest_sha256']);a.file(ROOT/'protocol.json',execution['protocol_sha256']);a.need(prep['created_epoch']<execution['created_epoch'],'prepared before training')
        arrays=a.arrays(ROOT/'data/encoded_dev.npz');rows=a.read(ROOT/'data/rows_dev.jsonl',True);queries=a.read(ROOT/'data/queries_dev.jsonl',True);events=a.read(ROOT/'data/events_dev.jsonl',True)
        initial=ROOT/'checkpoints/initial_s17.safetensors';a.file(initial,execution['initial_checkpoint']['sha256']);initial_hash=checkpoint(a,initial)
        for key in ('state_hash','encoder_state_hash','head_state_hash'):a.need(initial_hash[key]==execution['initial_checkpoint'][key],'initial actual/'+key)
        chosen={};curves={};param={}
        for arm in ARMS:
            training=a.read(ROOT/'results/training'/f'{arm}_s17.json');a.need(training['complete'] and training['steps']==5148 and training['epochs']==3,arm+'/complete fixed training');a.need([r['step'] for r in training['training']]==list(range(1,5149)),arm+'/all update records');a.need(training['initial_state_hash']==initial_hash['state_hash'],arm+'/same initial checkpoint');curves[arm]=[];param[arm]={}
            expected_batches=[(ep['epoch'],len(ix)) for ep in schedule for ix in ep['batches']]
            for record,(epoch,n) in zip(training['training'],expected_batches):
                a.need(record['epoch']==epoch and record['batch_count']==n,arm+'/planned batch exposures');a.need(np.isfinite(record['loss']) and record['loss']>=0 and np.isfinite(record['gradient_norm_before_clip']),arm+'/finite logged training')
                step=record['step'];warm=execution['warmup_updates'];factor=step/warm if step<warm else (5148-step)/(5148-warm)
                for lr in record['learning_rates_after_step']:a.near(lr,3e-5*factor,arm+'/saved LR schedule',1e-12,1e-10)
            for epoch in (1,2,3):
                tag=f'{arm}_s17_epoch{epoch}';evaluation=a.read(ROOT/'results/evaluation'/f'{tag}.json');record=training['dev_curve'][epoch-1];cp=record['checkpoint'];a.file(cp['path'],cp['sha256']);state=checkpoint(a,cp['path'],initial);param[arm][str(epoch)]=state
                for key in ('state_hash','encoder_state_hash','head_state_hash'):a.need(state[key]==cp[key],tag+'/actual checkpoint '+key)
                a.need(state['state_hash']==evaluation['state_before']==evaluation['state_after'],tag+'/evaluation immutable weights')
                a.need(state['changed_tensor_counts']['span_head']>0,tag+'/head trained')
                if arm=='frozen_encoder':a.need(state['encoder_state_hash']==initial_hash['encoder_state_hash'] and state['changed_tensor_counts']['encoder']==0,tag+'/frozen actual bytes')
                else:a.need(state['encoder_state_hash']!=initial_hash['encoder_state_hash'] and state['changed_tensor_counts']['encoder']>0,tag+'/encoder updated')
                path=ROOT/'results/raw'/f'{tag}_dev.npz';a.file(path,evaluation['raw_sha256']);raw=a.arrays(path);meta=a.read(path.with_suffix('.json'));a.need(meta['ids']==[r['id'] for r in rows],tag+'/raw ids');a.need(raw['logits'].shape==(len(rows),512,4),tag+'/raw dimensions');a.need(np.isfinite(raw['logits']).all(),tag+'/raw finite')
                saved=a.read(ROOT/'results/candidates'/f'{tag}_dev_windows.jsonl',True);a.need([r['id'] for r in saved]==meta['ids'],tag+'/candidate ids');candidates,loss=brute_candidates(a,raw['logits'],arrays,rows,saved)
                a.need(np.allclose(raw['per_row_loss'],loss,atol=2e-6,rtol=2e-6),tag+'/independent PIT row loss',dict(max_abs=float(np.max(np.abs(raw['per_row_loss']-loss)))));a.near(evaluation['dev_loss'],loss.mean(),tag+'/DEV mean PIT loss',2e-6,2e-6)
                grid={};bythreshold={}
                for t in THRESHOLDS:
                    predictions=direct_predictions(candidates,queries,t);ours=score(predictions,events);grid[t]=ours;bythreshold[t]=predictions
                    for key,value in ours.items():a.near(evaluation['threshold_grid'][str(t)]['primary'][key],value,tag+f'/threshold{t}/'+key)
                best=min(THRESHOLDS,key=lambda t:(-grid[t]['f1'],abs(t),t));a.need(evaluation['threshold']==best,tag+'/DEV threshold selection')
                for key,value in grid[best].items():a.near(evaluation['metrics']['primary'][key],value,tag+'/selected metric/'+key)
                prediction_file=ROOT/'results/predictions'/f'{tag}_dev_official.jsonl';predrows=a.read(prediction_file,True);a.file(prediction_file,evaluation['prediction_sha256']);a.need([r['doc_key'] for r in predrows]==[r['doc_key'] for r in events],tag+'/all official event predictions')
                for row in predrows:
                    ev=row['predictions'][0];counter=Counter((tuple(ev[0]),tuple(v[:2]),v[2]) for v in ev[1:]);a.need(counter==bythreshold[best].get(row['doc_key'],Counter()),tag+'/official file matches brute Counter/'+row['doc_key'])
                curves[arm].append(dict(epoch=epoch,threshold=best,primary=grid[best],dev_loss=float(loss.mean())))
            chosen[arm]=min(curves[arm],key=lambda v:(-v['primary']['f1'],v['epoch'],abs(v['threshold']),v['threshold']));a.need(training['selected_epoch']==chosen[arm]['epoch'] and training['selected_threshold']==chosen[arm]['threshold'],arm+'/earliest-epoch DEV selection')
            a.need(summary['selected'][arm]['epoch']==chosen[arm]['epoch'] and summary['selected'][arm]['threshold']==chosen[arm]['threshold'],arm+'/summary selection')
            for k,v in chosen[arm]['primary'].items():a.near(summary['selected'][arm]['metrics']['primary'][k],v,arm+'/summary/'+k)
        gate=protocol['pilot_decision'];f=chosen['full']['primary']['f1'];b=chosen['roleblind']['primary']['f1'];conditions=dict(full_dev_f1_at_least_floor=f>=gate['required_full_dev_micro_f1'],full_minus_roleblind_at_least_gap=f-b>=gate['required_full_minus_roleblind_dev_micro_f1']);a.need(summary['pilot_gate']['conditions']==conditions and summary['pilot_gate']['passed']==all(conditions.values()),'planning gate exact')
        derived=dict(curves=curves,selected=chosen,parameter_changes=param,pilot_gate=dict(passed=all(conditions.values()),conditions=conditions,full_minus_roleblind=f-b))
    except Exception as error:a.need(False,'check exception',dict(error=str(error),traceback=traceback.format_exc()))
    for path,digest in list(a.hashes.items()):a.need(sha(path)==digest,'input unchanged/'+path)
    out=dict(status='PASS' if not a.failures else 'FAIL',authorship_scope='Secondary verification by original runner author; not an independent-author audit. Recomputed with separate code and no production imports.',checks=a.count,failures=a.failures,derived=derived,input_sha256=a.hashes,runtime=dict(device='CPU',model_forward=False,torch_imported=False,test_model_outputs_read=False),timestamp_utc=datetime.now(timezone.utc).isoformat(),limits=['Checks saved records and endpoint parameters; does not independently replay optimization or transformer inference.','DEV is selected for checkpoint and threshold, so this is not independent-test generalization.','Competence and role sensitivity are prerequisites; no internal causal mechanism has yet been established.'])
    (ROOT/'results/pilot_results_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8');print(json.dumps(dict(status=out['status'],checks=a.count,failures=a.failures[:5],derived_selected=derived.get('selected'),pilot_gate=derived.get('pilot_gate')),ensure_ascii=False));return 1 if a.failures else 0


if __name__=='__main__':raise SystemExit(main())
