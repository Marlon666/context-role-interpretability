"""Independent CPU audit of fixed TRAIN/DEV learning diagnostics.

No experiment modules or TEST artifacts are loaded. Our reusable audit helpers
contain no import-time data reads or model initialization.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
FUSION=ROOT.parent/'research_context_fusion'
sys.path.insert(0,str(FUSION))
from verify_fusion import Audit, compare, sha, metrics as natural_base, auc
SPLITS=('train','val')
POLICIES=('random','hard')


def body(row, segment):
    return [v for v,m in zip(row['input_ids'],row[segment+'_mask']) if m]


def pairing(quartets, logits):
    z=np.asarray(logits,dtype=np.float64); margin=(z[:,1]-z[:,0]).reshape(-1,4); out={}
    for policy in POLICIES:
        x=margin[[i for i,q in enumerate(quartets) if q['policy']==policy]]
        inter=(x[:,0]-x[:,2])-(x[:,1]-x[:,3]); y=np.tile([1,0,0,1],len(x)); m=x.ravel()
        out[policy]=dict(n_quartets=len(x),quartet_accuracy=float(np.mean((inter>0)+.5*(inter==0))),
                         row_accuracy=float(np.mean((m>0)==y)),row_auc=auc(y,m),row_ce=float(np.mean(np.logaddexp(0,-(2*y-1)*m))),
                         ties=int(np.sum(inter==0)),mean_interaction=float(inter.mean()))
    return out


def natural(rows, logits):
    # Match recorded FP32 margin subtraction, then use double-precision loss.
    z=np.asarray(logits,dtype=np.float32); y=np.array([r['label'] for r in rows]); margin=z[:,1]-z[:,0]
    out=natural_base(y,z);out.pop('per_class_f1');out['auc']=auc(y,margin)
    out['ce']=float(np.logaddexp(0,-(2*y-1)*margin).mean())
    return out


def read_predictions(a,path,rows,heads=('empathy','membership')):
    saved=a.read(path,True)
    a.equal([r['id'] for r in saved],[r['id'] for r in rows],str(path)+'/exact IDs')
    result={}
    for h in heads:
        x=np.asarray([r[h+'_logits'] for r in saved],dtype=np.float32)
        a.equal(x.shape,(len(rows),2),str(path)+'/'+h+'/shape');a.check(np.isfinite(x).all(),str(path)+'/'+h+'/finite')
        result[h]=x
    return result


def independent_schedule(quartets,steps,per_policy,seed):
    rng=np.random.default_rng(seed); queues={p:[] for p in POLICIES}; allids={p:[i for i,q in enumerate(quartets) if q['policy']==p] for p in POLICIES}
    result=[]
    for step in range(1,steps+1):
        chosen=[]
        for p in POLICIES:
            while len(queues[p])<per_policy: queues[p].extend(rng.permutation(allids[p]).tolist())
            chosen.extend(queues[p][:per_policy]);queues[p]=queues[p][per_policy:]
        result.append(dict(step=step,quartet_indices=chosen,cell_indices=[4*i+j for i in chosen for j in range(4)]))
    return result


def verify_preparation(a):
    protocol=a.read(ROOT/'protocol.json'); manifest=a.read(ROOT/'data/manifest.json')
    a.equal(protocol['allowed_splits'],list(SPLITS),'only TRAIN/VAL authorized')
    a.equal(manifest['allowed_data_splits'],list(SPLITS),'only TRAIN/VAL prepared')
    for category in ('source_hashes','input_hashes','output_hashes'):
        for name,digest in manifest[category].items():
            # File names are checked before opening, not after reading.
            low=Path(name).name.lower()
            a.check('test' not in low,'no TEST artifact in manifest/'+name)
            if 'test' in low: raise ValueError('Forbidden TEST input: '+name)
            a.file(name,digest,'manifest/'+name)
    data={};enc={};group={}
    for split,n,nq in (('train',2113,995),('val',451,185)):
        source=Path(protocol['data_root'])
        natural_rows=a.read(source/f'natural_{split}.jsonl',True);quads=a.read(source/f'quartets_{split}.jsonl',True)
        cells=[r for q in quads for r in q['rows']]
        data[split]=dict(natural=natural_rows,quartets=quads,cells=cells)
        a.equal(len(natural_rows),n,split+'/natural count');a.equal(len(quads),nq*2,split+'/quartet count')
        group[split]={r['group'] for r in natural_rows};lookup={r['pair']:r for r in natural_rows}
        enc[split]=a.npz(ROOT/'data'/f'{split}_encoded.npz')
        for kind,rows in (('natural',natural_rows),('cells',cells)):
            a.equal(len({r['id'] for r in rows}),len(rows),split+'/'+kind+'/unique IDs')
            for i,row in enumerate(rows):
                a.equal(row['split'],split,row['id']+'/split')
                if kind=='natural':a.equal(row['label'],int(row['level']==2),row['id']+'/human binary label')
                else:a.check('label' not in row,row['id']+'/no invented empathy label')
                for seg,width in (('response',162),('context',255)):
                    seq=[101]+body(row,seg)+[102]; nseq=len(seq)
                    a.array(enc[split][kind+'__'+seg+'_input_ids'][i],seq+[0]*(width-nseq),row['id']+'/'+seg+'/original visible IDs',0,0)
                    a.array(enc[split][kind+'__'+seg+'_attention_mask'][i],[1]*nseq+[0]*(width-nseq),row['id']+'/'+seg+'/mask',0,0)
        for policy in POLICIES:
            selected=[q for q in quads if q['policy']==policy];a.equal(len(selected),nq,split+'/'+policy+'/count')
            g=[v for q in selected for v in q['source_groups']];a.equal(len(g),len(set(g)),split+'/'+policy+'/source groups unique within policy')
        for q in quads:
            a.equal([r['cell'] for r in q['rows']],[[0,0],[0,1],[1,0],[1,1]],q['id']+'/cell order')
            for row in q['rows']:
                a.equal(row['correspondence_label'],int(row['ci']==row['ri']),row['id']+'/membership gold')
                for seg,pairkey in (('response','response_pair_id'),('context','context_pair_id')):
                    a.equal(body(row,seg),body(lookup[row[pairkey]],seg),row['id']+'/'+seg+'/same original visible source')
    a.check(group['train'].isdisjoint(group['val']),'TRAIN/VAL source groups disjoint')
    subset=a.read(ROOT/'data/memorization_subset.json');expected=[];train=data['train']['quartets']
    for p in POLICIES:
        candidates=[i for i,q in enumerate(train) if q['policy']==p]
        candidates.sort(key=lambda i:(hashlib.sha256(('context_learning_memorization|'+train[i]['id']).encode()).hexdigest(),train[i]['id']))
        expected+=candidates[:32]
    a.equal(subset['quartet_indices'],expected,'model-independent fixed memorization subset')
    a.equal(subset['quartet_ids'],[train[i]['id'] for i in expected],'memorization quartet IDs')
    a.equal(subset['cell_indices'],[4*i+j for i in expected for j in range(4)],'memorization all four cells')
    sq=[train[i] for i in expected];g={p:{v for q in sq if q['policy']==p for v in q['source_groups']} for p in POLICIES}
    a.equal(subset['n_unique_source_groups'],len(g['random']|g['hard']),'actual memorization group count')
    a.equal(subset['cross_policy_group_overlap'],sorted(g['random']&g['hard']),'cross-policy dependence disclosed')
    for name,q,steps,num,seed in (('memorization',sq,1000,2,20261124),('frozen_mlp',train,2000,16,20261125)):
        actual=a.read(ROOT/'data'/f'{name}_schedule.json')
        compare(a,actual,independent_schedule(q,steps,num,seed),'independent fixed schedule/'+name)
    a.derived['prepared']=dict(splits=list(SPLITS),memorization_quartets=64,memorization_unique_groups=len(g['random']|g['hard']),
                               overlap_groups=sorted(g['random']&g['hard']),fixed_steps={'memorization':1000,'frozen_mlp':2000})
    return protocol,data,enc,subset


def score_files(a,data,tag,splits):
    expected={};raw={}
    for split in splits:
        natural_pred=read_predictions(a,ROOT/'results/predictions'/f'{tag}_{split}_natural.jsonl',data[split]['natural'])
        paired_pred=read_predictions(a,ROOT/'results/predictions'/f'{tag}_{split}_correspondence.jsonl',data[split]['cells'])
        expected[split]=dict(main=natural(data[split]['natural'],natural_pred['empathy']),correspondence=pairing(data[split]['quartets'],paired_pred['membership']))
        raw[split]=dict(natural=natural_pred,correspondence=paired_pred)
    return expected,raw


def verify_existing_and_memorization(a,data,subset):
    summary=a.read(ROOT/'results/existing_summary.json');existing={}
    for seed in (17,29,43):
        recomputed,raw=score_files(a,data,f'existing_s{seed}',SPLITS);existing[seed]=raw
        for split in SPLITS:compare(a,summary[str(seed)][split],recomputed[split],'existing/'+str(seed)+'/'+split)
        history=a.read(FUSION/'results/training'/f'context_CE_plus_correspondence_s{seed}.json')
        expected=dict(steps=400,main_exposures=6400,aux_cell_exposures=6400,main_approx_epochs=6400/2113,aux_approx_epochs=6400/7960,
                      loss_windows=[dict(first_step=s+1,last_step=s+100,main_loss=float(np.mean([r['main_loss'] for r in history['training'][s:s+100]])),aux_loss=float(np.mean([r['aux_loss'] for r in history['training'][s:s+100]]))) for s in (0,100,200,300)])
        compare(a,summary[str(seed)]['original_training'],expected,'existing original exposure/'+str(seed))
    memory=a.read(ROOT/'results/memorization_summary.json');quads=[data['train']['quartets'][i] for i in subset['quartet_indices']];rows=[r for q in quads for r in q['rows']]
    for c in memory['curve']:
        step=c['step'];pred=read_predictions(a,ROOT/'results/memorization'/f'step_{step:04d}.jsonl',rows)
        compare(a,c['correspondence'],pairing(quads,pred['membership']),'memorization curve/'+str(step))
        if step==0:
            ix=subset['cell_indices']
            for h in ('empathy','membership'):a.array(pred[h],existing[17]['train']['correspondence'][h][ix],'initial subset vs whole original predictions/'+h,atol=2e-5,rtol=5e-6)
    for stage in ('initial','final'):
        expected,raw=score_files(a,data,f'memorization_{stage}_s17',('val',))
        compare(a,memory['dev_'+stage],expected,'memorization DEV/'+stage)
        if stage=='initial':
            for kind in ('natural','correspondence'):
                for h in ('empathy','membership'):a.array(raw['val'][kind][h],existing[17]['val'][kind][h],'initial DEV replay/'+kind+'/'+h,0,0)
    final=memory['curve'][-1]['correspondence']
    indicator={p:final[p]['row_accuracy']>=.95 and final[p]['quartet_accuracy']>=.95 for p in POLICIES}
    a.equal(memory['fitting_indicator']['per_policy'],indicator,'memorization threshold per policy')
    a.equal(memory['fitting_indicator']['both_policies'],all(indicator.values()),'memorization conjunction')
    a.derived['memorization_indicator']=dict(per_policy=indicator,both_policies=all(indicator.values()),final_subset_metrics=final,dev_initial=memory['dev_initial'],dev_final=memory['dev_final'])
    a.derived['existing_fit']={s:{split:summary[str(s)][split] for split in SPLITS} for s in (17,29,43)}


def verify_features_and_mlp(a,data,enc):
    summary=a.read(ROOT/'results/frozen_mlp_summary.json'); feature={};matrix={};scaled={};maxerror=0.
    for split in SPLITS:
        f=a.npz(ROOT/'features'/f'{split}.npz');feature[split]=f;meta=a.read(ROOT/'features'/f'{split}.json')
        a.equal(meta['foundation_state_hash'],summary['foundation_state_hash_unchanged'],split+'/actual frozen foundation state')
        a.file(ROOT/'features'/f'{split}.npz',summary['feature_metadata'][split]['feature_sha256'],split+'/summary feature hash')
        a.equal(meta['ids'],[r['id'] for r in data[split]['cells']],split+'/feature IDs')
        a.equal(set(f),{'response_mean','context_mean'},split+'/two independent segment means')
        fixture=a.npz(ROOT/'features'/f'{split}_pooling_fixture.npz'); ix=fixture['indices']
        a.file(ROOT/'features'/f'{split}_pooling_fixture.npz',summary['feature_metadata'][split]['pooling_fixture_sha256'],split+'/summary pooling fixture hash')
        a.equal(summary['feature_metadata'][split]['pooling_fixture_indices'],ix.tolist(),split+'/summary fixture indices')
        a.equal(summary['feature_metadata'][split]['fallback'],meta['fallback'],split+'/reported empty body counts')
        a.array(ix,np.arange(8),split+'/fixed first eight pooling fixtures',0,0)
        for seg in ('response','context'):
            x=f[seg+'_mean'];a.equal(x.shape,(len(data[split]['cells']),768),split+'/'+seg+'/feature shape');a.check(np.isfinite(x).all(),split+'/'+seg+'/feature finite')
            ids=enc[split]['cells__'+seg+'_input_ids'];attention=enc[split]['cells__'+seg+'_attention_mask']
            mask=(np.arange(ids.shape[1])[None,:]>=1)&(np.arange(ids.shape[1])[None,:]<attention.sum(1)[:,None]-1)
            a.equal(meta['fallback'][seg],int(np.sum(mask.sum(1)==0)),split+'/'+seg+'/empty body count')
            a.array(fixture[seg+'_input_ids'],ids[ix],split+'/'+seg+'/fixture IDs',0,0)
            a.array(fixture[seg+'_attention_mask'],attention[ix],split+'/'+seg+'/fixture attention mask',0,0)
            a.array(fixture[seg+'_body_mask'],mask[ix],split+'/'+seg+'/structural body positions',0,0)
            hidden=fixture[seg+'_hidden'].astype(np.float64);count=mask[ix].sum(1)
            pooled=(hidden*mask[ix,:,None]).sum(1)/np.maximum(count,1)[:,None];pooled[count==0]=hidden[count==0,0]
            a.array(fixture[seg+'_pooled_mean'],pooled,split+'/'+seg+'/independent masked hidden mean',atol=2e-6,rtol=2e-6)
            a.array(x[ix],pooled,split+'/'+seg+'/stored feature equals independent mean',atol=2e-6,rtol=2e-6)
            # Independent encoders imply identical features for identical input
            # IDs, even when paired with different other-segment texts.
            seen={};largest=0.
            for i,row in enumerate(data[split]['cells']):
                key=tuple(body(row,seg))
                if key in seen:largest=max(largest,float(np.max(np.abs(x[i]-x[seen[key]]))))
                else:seen[key]=i
            a.check(largest<=2e-5,split+'/'+seg+'/same text invariant feature',dict(max_abs=largest))
        u,v=f['response_mean'],f['context_mean'];matrix[split]=np.concatenate([u,v,np.abs(u-v),u*v],axis=1).astype(np.float32)
    scaler=a.npz(ROOT/'features/train_scaler.npz')
    a.file(ROOT/'features/train_scaler.npz',summary['scaler_sha256'],'recorded TRAIN-only scaler hash')
    center=matrix['train'].astype(np.float64).mean(0);scale=matrix['train'].astype(np.float64).std(0);scale[scale<1e-6]=1.
    a.array(scaler['center'],center,'TRAIN-only feature center',atol=1e-12,rtol=1e-12);a.array(scaler['scale'],scale,'TRAIN-only population std',atol=1e-12,rtol=1e-12)
    for split in SPLITS:scaled[split]=((matrix[split]-center)/scale).astype(np.float32)
    a.equal([c['step'] for c in summary['curve']],[0,400,1000,2000],'all predeclared MLP endpoints')
    for c in summary['curve']:
        step=c['step'];cp=ROOT/'checkpoints'/f'frozen_mlp_s17_step{step:04d}.safetensors';a.file(cp,c['checkpoint_sha256'],'MLP curve checkpoint/'+str(step))
        with safe_open(cp,framework='numpy') as file:weights={k:file.get_tensor(k) for k in file.keys()}
        a.equal(set(weights),{'hidden.weight','hidden.bias','output.weight','output.bias'},'MLP exact parameter schema')
        for split in SPLITS:
            pred=read_predictions(a,ROOT/'results/frozen_mlp'/f'step_{step:04d}_{split}.jsonl',data[split]['cells'],('membership',))['membership']
            compare(a,c['splits'][split],pairing(data[split]['quartets'],pred),'MLP curve metrics/'+str(step)+'/'+split)
            x=scaled[split].astype(np.float64)
            hidden=np.maximum(x@weights['hidden.weight'].astype(float).T+weights['hidden.bias'],0)
            out=hidden@weights['output.weight'].astype(float).T+weights['output.bias']
            maxerror=max(maxerror,float(np.max(np.abs(out-pred))))
            a.array(pred,out,'independent full MLP logits/'+str(step)+'/'+split,atol=1e-4,rtol=1e-5)
    final=summary['curve'][-1]['splits']['val']; indicator={p:final[p]['quartet_accuracy']>=.75 for p in POLICIES}
    a.equal(summary['learning_indicator']['per_policy'],indicator,'MLP final DEV threshold per policy')
    a.equal(summary['learning_indicator']['both_policies'],all(indicator.values()),'MLP both policies required')
    a.derived['frozen_feature_readout']=dict(final_dev_metrics=final,learning_indicator=indicator,both_policies=all(indicator.values()),
                                           downstream_numpy_logit_max_abs=maxerror,pooling_fixture_rows_per_split=8,
                                           pooling_scope='Full per-row masks/scaler and identical-text invariance audited; hidden-state mean arithmetic independently reconstructed for fixed first8 rows per split, not a second transformer run')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preparation-only',action='store_true');args=parser.parse_args();a=Audit()
    try:
        a.file(FUSION/'verify_fusion.py')
        p,data,enc,subset=verify_preparation(a)
        if not args.preparation_only:
            integrity=a.read(ROOT/'results/integrity.json')
            a.equal(integrity['status'],'PASS','runner integrity PASS');a.equal(integrity['data_splits_used'],list(SPLITS),'final TRAIN/DEV only')
            a.file(ROOT/'data/manifest.json',integrity['manifest_sha256'],'final frozen preparation')
            for path,digest in integrity['output_hashes'].items():
                a.check('test' not in Path(path).name.lower(),'no TEST result/'+path)
                if 'test' in Path(path).name.lower():raise ValueError('Forbidden TEST artifact in outputs')
                a.file(ROOT/path,digest,'final output hash/'+path)
            from verify_learning_training import audit_training
            a.file(ROOT/'verify_learning_training.py');training=audit_training(ROOT)
            a.checks+=training['checks'];a.failures+=training['failures'];a.hashes.update(training['input_sha256']);a.derived['training']=training.get('derived',{})
            verify_existing_and_memorization(a,data,subset)
            verify_features_and_mlp(a,data,enc)
    except Exception as e:
        a.check(False,'complete diagnostic audit execution',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()))
    a.file(__file__)
    for path in a.hashes:a.check('test' not in Path(path).name.lower(),'auditor never consumed a TEST filename/'+path)
    result=dict(status='PASS' if not a.failures else 'FAIL',scope='prepared TRAIN/DEV diagnostics only' if args.preparation_only else 'complete TRAIN/DEV diagnostics',
                checks=a.checks,failed_checks=len(a.failures),failures=a.failures,input_sha256=a.hashes,derived=a.derived,
                limitations=['Audit PASS checks recorded implementation/measurements; it is not a scientific success gate.',
                             'TRAIN memorization does not establish unseen-data correspondence or useful empathy context.',
                             'Foundation mean-feature readability concerns a different representation/readout from trained fusion CLS/A.',
                             'Training scalar losses cannot reconstruct unsaved forwards or replay optimization.',
                             'No TEST artifact is consumed by this audit; earlier project TEST exposure remains disclosed in the diagnostic protocol.',
                             'Fixed first8 hidden-state pooling fixtures validate arithmetic on those rows; no independent full transformer inference was performed.'])
    path=ROOT/'results'/('verification_preparation.json' if args.preparation_only else 'verification_learning.json');path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],checks=a.checks,failed_checks=len(a.failures),output=str(path)),ensure_ascii=True))
    return bool(a.failures)


if __name__=='__main__':raise SystemExit(main())
