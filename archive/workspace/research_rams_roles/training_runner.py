"""TRAIN/DEV-only complete RAMS extraction pilot; no TEST model interface exists."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from transformers import DistilBertModel,get_linear_schedule_with_warmup
from prepare_data import ROOT,SOURCE,sha,dump,dump_lines,read_json,read_lines
RESULTS=ROOT/'results'
ARMS=('full','frozen_encoder','roleblind')
THRESHOLDS=(-3,-2,-1,0,1,2,3)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def state_hash(module):
    h=hashlib.sha256()
    for name,value in module.state_dict().items():
        h.update(f'{name}:{value.dtype}:{tuple(value.shape)}'.encode());h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class SpanModel(nn.Module):
    def __init__(self,pretrained_path,frozen=False):
        super().__init__();self.encoder=DistilBertModel.from_pretrained(pretrained_path,local_files_only=True,attn_implementation='sdpa');self.span_head=nn.Linear(self.encoder.config.dim,4);self.frozen_encoder=bool(frozen)
        if frozen:self.encoder.requires_grad_(False);self.encoder.eval()
    def train(self,mode=True):
        super().train(mode)
        if self.frozen_encoder:self.encoder.eval()
        return self
    def forward(self,input_ids,attention_mask):
        if self.frozen_encoder:
            with torch.no_grad():h=self.encoder(input_ids=input_ids,attention_mask=attention_mask,return_dict=True).last_hidden_state
        else:h=self.encoder(input_ids=input_ids,attention_mask=attention_mask,return_dict=True).last_hidden_state
        return self.span_head(h)


def masked_logits(logits,start_valid,end_valid):
    b,l,_=logits.shape;z=logits.float().reshape(b,l,2,2).permute(0,2,3,1)
    masks=torch.stack((start_valid,end_valid),dim=1).bool()[:,None,:,:]
    return z.masked_fill(~masks,-1e9)


def matching_loss(logits,start_valid,end_valid,targets,return_details=False):
    z=masked_logits(logits,start_valid,end_valid);lp=F.log_softmax(z,dim=-1);b=len(z);cost=torch.zeros((b,2,2),device=z.device,dtype=torch.float32)
    for endpoint in (0,1):
        target=targets[:,:,endpoint][:,None,:].expand(b,2,2);cost=cost-lp[:,:,endpoint,:].gather(2,target)
    identity=cost[:,0,0]+cost[:,1,1];swap=cost[:,0,1]+cost[:,1,0];choose_identity=identity<=swap;perrow=torch.where(choose_identity,identity,swap)/4
    if return_details:return perrow.mean(),dict(per_row=perrow,identity=identity,swap=swap,identity_selected=choose_identity)
    return perrow.mean()


def best_span(logits,start_word,end_word,slot,word_sentence=None):
    """O(sequence length) maximization over all valid word-boundary s<=e."""
    z=np.asarray(logits,dtype=np.float64);best_start=None;best_start_score=-math.inf;best=None;best_score=-math.inf;current_sentence=None
    for pos in range(len(z)):
        sw=int(start_word[pos]);ew=int(end_word[pos])
        if word_sentence is not None and int(word_sentence[pos])>=0 and int(word_sentence[pos])!=current_sentence:
            current_sentence=int(word_sentence[pos]);best_start=None;best_start_score=-math.inf
        if sw>=0:
            score=float(z[pos,2*slot])
            if score>best_start_score or (score==best_start_score and (best_start is None or sw<int(start_word[best_start]))):best_start=pos;best_start_score=score
        if ew>=0 and best_start is not None:
            score=best_start_score+float(z[pos,2*slot+1]);candidate=(int(start_word[best_start]),ew,best_start,pos)
            if score>best_score or (score==best_score and (best is None or candidate[:2]<best[:2])):best=candidate;best_score=score
    if best is None:raise RuntimeError('No original-word candidate in context window')
    null=float(z[0,2*slot]+z[0,2*slot+1])
    return dict(slot=slot,start_word=best[0],end_word=best[1],start_token=best[2],end_token=best[3],span_score=best_score,null_score=null,score=best_score-null)


def window_candidates(logits,data):
    out=[]
    for i,row in enumerate(data['rows']):
        out.append(dict(id=row['id'],query_index=row['query_index'],window_index=row['window_index'],slots=[best_span(logits[i],data['arrays']['start_word'][i],data['arrays']['end_word'][i],slot,data['arrays']['word_sentence'][i]) for slot in (0,1)]))
    return out


def aggregate_candidates(candidates,queries):
    """Merge repeated windows by max multiplicity, preserving two-slot duplicates."""
    byquery=defaultdict(list)
    for row in candidates:byquery[row['query_index']].append(row)
    result=[]
    for qi,q in enumerate(queries):
        occurrence_best={}
        for row in byquery[qi]:
            byspan=defaultdict(list)
            for c in row['slots']:byspan[(c['start_word'],c['end_word'])].append(c)
            for span,items in byspan.items():
                items.sort(key=lambda c:(-c['score'],c['slot']))
                for rank,c in enumerate(items):
                    key=span+(rank,);new=dict(c,occurrence_rank=rank,window_index=row['window_index'],window_row_id=row['id']);old=occurrence_best.get(key)
                    if old is None or (-new['score'],new['slot'],new['window_index'])<(-old['score'],old['slot'],old['window_index']):occurrence_best[key]=new
        proposals=sorted(occurrence_best.values(),key=lambda c:(-c['score'],c['start_word'],c['end_word'],c['slot'],c['occurrence_rank'],c['window_index']))
        result.append(dict(id=q['id'],doc_key=q['doc_key'],role=q['role'],capacity=q['capacity'],candidates=proposals))
    return result


def selected_links(aggregated,queries,threshold):
    bydoc=defaultdict(list);byquery=[]
    for q,rec in zip(queries,aggregated):
        assert q['id']==rec['id'];keep=[c for c in rec['candidates'] if c['score']>threshold][:q['capacity']];byquery.append(keep)
        for c in keep:bydoc[q['doc_key']].append((tuple(q['trigger']),(c['start_word'],c['end_word']),q['role']))
    return bydoc,byquery


def prf(correct,predicted,gold):
    p=correct/predicted if predicted else 0.;r=correct/gold if gold else 0.;f=2*correct/(predicted+gold) if predicted+gold else 0.
    return dict(correct=int(correct),predicted=int(predicted),gold=int(gold),precision=p,recall=r,f1=f)


def metrics(aggregated,data,threshold):
    pred,perquery=selected_links(aggregated,data['queries'],threshold);correct=predcount=goldcount=0;idcorrect=idpred=idgold=0;nulltp=nullpred=nullgold=0;positive_exact=positive_n=0;perrole=defaultdict(lambda:[0,0,0]);byevent=[];multic=multig=singlec=singleg=0;token_f1=[];distance=defaultdict(lambda:[0,0,0]);score_rows=[]
    for event in data['events']:
        key=event['doc_key'];trigger=tuple(event['trigger']);gold=Counter((trigger,tuple(x['span']),x['role']) for x in event['gold_links']);pp=Counter(pred.get(key,[]));hit=gold&pp;c=sum(hit.values());pc=sum(pp.values());gc=sum(gold.values());correct+=c;predcount+=pc;goldcount+=gc
        # Identification collapses role labels but preserves the event-span multiplicity.
        gi=Counter();pi=Counter()
        for (tr,span,_),count in gold.items():gi[(tr,span)]+=count
        for (tr,span,_),count in pp.items():pi[(tr,span)]+=count
        idcorrect+=sum((gi&pi).values());idpred+=sum(pi.values());idgold+=sum(gi.values())
        for counter,index in ((hit,0),(pp,1),(gold,2)):
            for (tr,span,role),count in counter.items():
                perrole[role][index]+=count;sm=event['word_sentence_ids'];assert sm[span[0]]==sm[span[1]]
                distance['same_sentence' if sm[span[0]]==sm[tr[0]] else 'cross_sentence'][index]+=count
        byevent.append(dict(doc_key=key,source_url=event['source_url'],correct=c,predicted=pc,gold=gc))
    for q,keep in zip(data['queries'],perquery):
        gold=Counter(map(tuple,q['gold_spans']));pp=Counter((c['start_word'],c['end_word']) for c in keep);isnull=not gold;prednull=not pp;nulltp+=isnull and prednull;nullgold+=isnull;nullpred+=prednull
        if gold:
            positive_n+=1;positive_exact+=gold==pp;hit=sum((gold&pp).values())
            if sum(gold.values())==1:singlec+=hit;singleg+=sum(gold.values())
            else:multic+=hit;multig+=sum(gold.values())
            # Token overlap uses a multiset of occupied word positions, preserving repeated spans.
            gt=Counter(i for (s,e),n in gold.items() for _ in range(n) for i in range(s,e+1));pt=Counter(i for (s,e),n in pp.items() for _ in range(n) for i in range(s,e+1));common=sum((gt&pt).values());token_f1.append(2*common/(sum(gt.values())+sum(pt.values())) if gt or pt else 1.)
    for q,rec in zip(data['queries'],aggregated):
        score_rows.append(dict(query_id=q['id'],has_gold=bool(q['gold_spans']),maximum_null_relative_span_score=max(c['score'] for c in rec['candidates'])))
    score_diag={name:dict(count=sum(r['has_gold']==label for r in score_rows),mean_score=float(np.mean([r['maximum_null_relative_span_score'] for r in score_rows if r['has_gold']==label]))) for name,label in (('present',True),('absent',False))}
    return dict(primary=prf(correct,predcount,goldcount),identification=prf(idcorrect,idpred,idgold),null=prf(nulltp,nullpred,nullgold),positive_role_set_exact=dict(correct=int(positive_exact),count=positive_n,accuracy=positive_exact/positive_n if positive_n else None),positive_role_token_overlap_f1=float(np.mean(token_f1)) if token_f1 else None,single_value_gold_recall=singlec/singleg if singleg else None,multiple_value_gold_recall=multic/multig if multig else None,per_role={r:prf(*v) for r,v in sorted(perrole.items())},sentence_distance={k:prf(*v) for k,v in sorted(distance.items())},null_relative_score_diagnostic=dict(groups=score_diag,not_calibrated_probabilities=True),by_event=byevent)


def official_predictions(data,aggregated,threshold):
    pred,_=selected_links(aggregated,data['queries'],threshold);out=[]
    for event in data['events']:
        values=pred.get(event['doc_key'],[]);args=[[a[0],a[1],role,1.] for _,a,role in values]
        out.append(dict(doc_key=event['doc_key'],predictions=[[event['trigger']]+args]))
    return out


def check_official(prediction_path,ours):
    sys.path.insert(0,str(SOURCE/'scorer'))
    from scorer import Scorer
    args=argparse.Namespace(gold_file=str(SOURCE/'data/dev.jsonlines'),pred_file=str(prediction_path),reuse_gold_format=False,ontology_file=str(SOURCE/'scorer/event_role_multiplicities.txt'))
    official=Scorer(args).evaluate(constrained_decoding=False)['metrics']
    for k in ('precision','recall','f1'):assert math.isclose(official[k]/100,ours[k],abs_tol=1e-12),(k,official[k],ours[k])
    return dict(official_percent=official,independent_fraction=ours,matched=True,constrained_decoding=False,scorer_sha256=sha(SOURCE/'scorer/scorer.py'))


def validate_preparation():
    m=read_json(ROOT/'data/prepared_manifest.json')
    for name,digest in m['source_hashes'].items():assert sha(ROOT/name)==digest,name
    for section in ('input_hashes','output_hashes'):
        for path,digest in m[section].items():assert sha(path)==digest,path
    assert m['status']=='PREPARED_CPU_ONLY' and m['test_neural_inference'] is False
    return m


def load_data(split):
    if split not in ('train','dev'):raise ValueError('Pilot prohibits TEST neural inputs')
    with np.load(ROOT/'data'/f'encoded_{split}.npz',allow_pickle=False) as f:arrays={k:f[k].copy() for k in f.files}
    return dict(arrays=arrays,rows=read_lines(ROOT/'data'/f'rows_{split}.jsonl'),queries=read_lines(ROOT/'data'/f'queries_{split}.jsonl'),events=read_lines(ROOT/'data'/f'events_{split}.jsonl'))


def batch(data,indices,arm,device='cuda'):
    a=data['arrays'];prefix='roleblind' if arm=='roleblind' else 'input'
    return dict(input_ids=torch.as_tensor(a[prefix+'_ids'][indices],dtype=torch.long,device=device),attention_mask=torch.as_tensor(a[prefix+'_mask'][indices],dtype=torch.long,device=device)),dict(start_valid=torch.as_tensor(a['start_valid'][indices],device=device),end_valid=torch.as_tensor(a['end_valid'][indices],device=device),targets=torch.as_tensor(a['targets'][indices],dtype=torch.long,device=device))


def event(name,**kwargs):
    value=dict(event=name,epoch=time.time(),**kwargs);dump(RESULTS/'status.json',value)
    with (RESULTS/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(value)+'\n')
    print(json.dumps(value),flush=True)


@torch.inference_mode()
def evaluate(model,data,arm,epoch):
    model.eval();before=state_hash(model);values=[];losses=[];row_ids=[]
    for start in range(0,len(data['rows']),16):
        indices=slice(start,start+16);inputs,target=batch(data,indices,arm);logits=model(**inputs).float();loss,details=matching_loss(logits,**target,return_details=True);values.append(logits.cpu().numpy());losses.extend(details['per_row'].cpu().tolist());row_ids.extend(r['id'] for r in data['rows'][indices])
    logits=np.concatenate(values);assert np.isfinite(logits).all();assert state_hash(model)==before
    tag=f'{arm}_s17_epoch{epoch}';path=RESULTS/'raw'/f'{tag}_dev.npz';path.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(path,logits=logits,per_row_loss=np.asarray(losses,dtype=np.float32))
    dump(path.with_suffix('.json'),dict(ids=row_ids,logit_order=['slot0_start','slot0_end','slot1_start','slot1_end'],checkpoint_state_hash=before,evaluation_precision='FP32',evaluation_batch_size=16,unmasked_logits=True,split='dev'))
    candidates=window_candidates(logits,data);aggregated=aggregate_candidates(candidates,data['queries']);cp=RESULTS/'candidates'/f'{tag}_dev_windows.jsonl';dump_lines(cp,candidates);ap=RESULTS/'candidates'/f'{tag}_dev_aggregated.jsonl';dump_lines(ap,aggregated)
    grid={str(t):metrics(aggregated,data,t) for t in THRESHOLDS};best=min(THRESHOLDS,key=lambda t:(-grid[str(t)]['primary']['f1'],abs(t),t));best_metrics=grid[str(best)]
    pp=RESULTS/'predictions'/f'{tag}_dev_official.jsonl';dump_lines(pp,official_predictions(data,aggregated,best));reconciliation=check_official(pp,best_metrics['primary'])
    result=dict(arm=arm,seed=17,epoch=epoch,threshold=best,dev_loss=float(np.mean(losses)),metrics=best_metrics,threshold_grid=grid,official_reconciliation=reconciliation,raw_path=str(path),raw_sha256=sha(path),candidates_sha256=sha(cp),aggregated_sha256=sha(ap),prediction_sha256=sha(pp),state_before=before,state_after=state_hash(model))
    dump(RESULTS/'evaluation'/f'{tag}.json',result);return result


def save_checkpoint(model,path):
    path.parent.mkdir(parents=True,exist_ok=True);save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},path);return dict(path=str(path.resolve()),sha256=sha(path),state_hash=state_hash(model),encoder_state_hash=state_hash(model.encoder),head_state_hash=state_hash(model.span_head))


def train():
    prep=validate_preparation();p=read_json(ROOT/'protocol.json');cfg=p['training'];assert cfg['seed']==17 and cfg['epochs']==3 and cfg['batch_size']==16
    if (RESULTS/'execution_manifest.json').exists():raise RuntimeError('Execution already exists; no silent rerun')
    assert torch.cuda.is_available();device=torch.cuda.get_device_name(0)
    train_data=load_data('train');dev_data=load_data('dev');schedule=read_json(ROOT/'data/training_schedule.json');planned=sum(len(e['batches']) for e in schedule);warmup=math.ceil(cfg['warmup_fraction']*planned)
    seed_all(17);initial=SpanModel(p['models']['pretrained_path']);initial_record=save_checkpoint(initial,ROOT/'checkpoints/initial_s17.safetensors');del initial;gc.collect()
    dump(RESULTS/'execution_manifest.json',dict(created_epoch=time.time(),preparation_manifest_sha256=sha(ROOT/'data/prepared_manifest.json'),protocol_sha256=sha(ROOT/'protocol.json'),sources=prep['source_hashes'],config=cfg,device=device,initial_checkpoint=initial_record,planned_optimizer_updates_per_arm=planned,warmup_updates=warmup,test_neural_inference=False,arms=list(ARMS)))
    selected={};all_records={}
    for arm in ARMS:
        seed_all(17);model=SpanModel(p['models']['pretrained_path'],frozen=arm=='frozen_encoder');model.load_state_dict(load_file(initial_record['path']));model.to('cuda');assert state_hash(model)==initial_record['state_hash']
        seed_all(17);encoder_before=state_hash(model.encoder);head_before=state_hash(model.span_head)
        groups=[dict(params=[v for v in model.encoder.parameters() if v.requires_grad],lr=cfg['encoder_learning_rate']),dict(params=model.span_head.parameters(),lr=cfg['head_learning_rate'])]
        opt=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay']);lr=get_linear_schedule_with_warmup(opt,warmup,planned);logs=[];curve=[];step=0;event('training_start',arm=arm,planned_updates=planned)
        for epoch_record in schedule:
            epoch=epoch_record['epoch'];model.train();start=time.time()
            for indices in epoch_record['batches']:
                opt.zero_grad(set_to_none=True);inputs,target=batch(train_data,indices,arm)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(**inputs);loss=matching_loss(logits,**target)
                loss.backward()
                if arm=='frozen_encoder':assert not model.encoder.training and all(v.grad is None for v in model.encoder.parameters())
                grad=float(torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],cfg['gradient_clip_norm']));opt.step();lr.step();step+=1
                logs.append(dict(step=step,epoch=epoch,batch_count=len(indices),loss=float(loss.detach()),gradient_norm_before_clip=grad,learning_rates_after_step=lr.get_last_lr()))
                if step%200==0:dump(RESULTS/'training'/f'{arm}_s17.json',dict(complete=False,arm=arm,training=logs,dev_curve=[dict(epoch=c['epoch'],threshold=c['threshold'],primary=c['metrics']['primary'],dev_loss=c['dev_loss']) for c in curve]));event('training_progress',arm=arm,epoch_number=epoch,step=step)
            checkpoint=save_checkpoint(model,ROOT/'checkpoints'/f'{arm}_s17_epoch{epoch}.safetensors')
            if arm=='frozen_encoder':assert checkpoint['encoder_state_hash']==encoder_before
            eval_result=evaluate(model,dev_data,arm,epoch);eval_result['checkpoint']=checkpoint;eval_result['elapsed_seconds_epoch_including_dev']=time.time()-start;curve.append(eval_result)
            dump(RESULTS/'training'/f'{arm}_s17.json',dict(complete=False,arm=arm,training=logs,dev_curve=curve));event('epoch_complete',arm=arm,epoch_number=epoch,step=step,dev_f1=eval_result['metrics']['primary']['f1'],threshold=eval_result['threshold'])
        assert step==planned;chosen=min(curve,key=lambda c:(-c['metrics']['primary']['f1'],c['epoch'],abs(c['threshold']),c['threshold']))
        final_encoder=state_hash(model.encoder);final_head=state_hash(model.span_head);assert final_head!=head_before
        if arm=='frozen_encoder':assert final_encoder==encoder_before
        else:assert final_encoder!=encoder_before
        record=dict(complete=True,arm=arm,seed=17,epochs=3,steps=step,training=logs,dev_curve=curve,selected_epoch=chosen['epoch'],selected_threshold=chosen['threshold'],selection_only_dev=True,initial_state_hash=initial_record['state_hash'],initial_encoder_hash=encoder_before,final_encoder_hash=final_encoder,initial_head_hash=head_before,final_head_hash=final_head,test_neural_inference=False)
        dump(RESULTS/'training'/f'{arm}_s17.json',record);selected[arm]=dict(epoch=chosen['epoch'],threshold=chosen['threshold'],metrics=chosen['metrics'],checkpoint=chosen['checkpoint']);all_records[arm]=dict(epochs=3,steps=step,encoder_changed=final_encoder!=encoder_before,head_changed=final_head!=head_before,training_log_sha256=sha(RESULTS/'training'/f'{arm}_s17.json'))
        event('training_complete',arm=arm,selected_epoch=chosen['epoch'],selected_threshold=chosen['threshold']);del model,opt,lr,inputs,target,logits,loss;gc.collect();torch.cuda.empty_cache()
    full=selected['full']['metrics']['primary']['f1'];blind=selected['roleblind']['metrics']['primary']['f1'];gate=p['pilot_decision'];conditions=dict(full_dev_f1_at_least_floor=full>=gate['required_full_dev_micro_f1'],full_minus_roleblind_at_least_gap=full-blind>=gate['required_full_minus_roleblind_dev_micro_f1'])
    summary=dict(status='TRAIN_DEV_COMPLETE_PENDING_INDEPENDENT_AUDIT',selected=selected,training_records=all_records,pilot_gate=dict(passed=all(conditions.values()),conditions=conditions,full_f1=full,roleblind_f1=blind,gap=full-blind,not_official_cs230_standard=True),limitations=['DEV is used for threshold/checkpoint selection; these are development results, not held-out TEST claims.','No mechanistic intervention has yet been run; role-sensitive performance is a prerequisite, not an interpretability finding.','Roleblind keeps ontology capacity as an output schema prior even though input IDs/masks are identical across roles.','All official duplicate links are preserved and scored as a Counter; two slots may emit the same span.'],test_neural_inference=False,completed_epoch=time.time())
    dump(RESULTS/'summary.json',summary);event('pilot_complete',passed_planning_gate=summary['pilot_gate']['passed'])


def self_check():
    seed_all(17);x=torch.randn(3,8,4);sv=torch.tensor([[1,0,1,0,1,1,0,0]]*3);ev=torch.tensor([[1,0,1,1,0,1,0,0]]*3);t=torch.tensor([[[2,3],[0,0]],[[2,3],[5,5]],[[2,3],[2,3]]]);a=matching_loss(x,sv,ev,t);b=matching_loss(x,sv,ev,t.flip(1));assert torch.equal(a,b)
    _,d=matching_loss(torch.zeros_like(x),sv,ev,t,True);assert bool(d['identity_selected'].all())
    sw=np.array([-1,-1,0,-1,1,2,-1,-1]);ew=np.array([-1,-1,0,1,-1,2,-1,-1]);z=np.arange(32,dtype=float).reshape(8,4)
    for slot in (0,1):
        best=best_span(z,sw,ew,slot);brute=sorted((-(z[s,2*slot]+z[e,2*slot+1]),int(sw[s]),int(ew[e]),s,e) for s in range(8) for e in range(s,8) if sw[s]>=0 and ew[e]>=0)[0];assert (best['start_word'],best['end_word'],best['start_token'],best['end_token'])==brute[1:]
        sentence=np.array([-1,-1,0,0,1,1,-1,-1]);restricted=best_span(z,sw,ew,slot,sentence);brute_same=sorted((-(z[s,2*slot]+z[e,2*slot+1]),int(sw[s]),int(ew[e]),s,e) for s in range(8) for e in range(s,8) if sw[s]>=0 and ew[e]>=0 and sentence[s]==sentence[e])[0];assert (restricted['start_word'],restricted['end_word'],restricted['start_token'],restricted['end_token'])==brute_same[1:]
    queries=[dict(id='q',doc_key='d',role='participant',capacity=2,trigger=[0,0])]
    def candidate(score,slot):return dict(slot=slot,start_word=2,end_word=3,start_token=4,end_token=5,span_score=score,null_score=0.,score=score)
    rows=[dict(id='w0',query_index=0,window_index=0,slots=[candidate(3.,0),candidate(2.,1)]),dict(id='w1',query_index=0,window_index=1,slots=[candidate(4.,0),candidate(1.,1)])]
    merged=aggregate_candidates(rows,queries);assert [c['score'] for c in merged[0]['candidates']]==[4.,2.];pred,_=selected_links(merged,queries,0.);assert len(pred['d'])==2 and pred['d'][0]==pred['d'][1]
    assert prf(1,1,2)['f1']==2/3
    return dict(status='PASS',checks=9,gpu_used=False,pretrained_loaded=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-check',action='store_true');parser.add_argument('--train',action='store_true');args=parser.parse_args()
    if args.self_check:print(json.dumps(self_check()))
    elif args.train:train()
    else:parser.error('Use --self-check or --train')
