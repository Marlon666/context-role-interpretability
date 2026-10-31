"""Independent CPU evidence audit; does not import production experiment modules."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'research_context_fusion'))
from verify_fusion import Audit,compare,sha,auc,metrics
from verify_fusion_training import encoder_keys,parameter_schema
from verify_transfer_analysis import verify_analysis
SEEDS=(17,29,43)
ARMS=('response_only','transfer_main','transfer_retain','pairing_control')
HEADS=('main','pair')
CONDS=('baseline','gate0','random_norm_101','random_norm_202','blind_context_mean','initial_h','restore_original','baseline_replay')


def tensors(path, prefix=None):
    with safe_open(str(path),framework='numpy') as f:
        return {k:f.get_tensor(k) for k in f.keys() if prefix is None or k.startswith(prefix)}


def dense(x,w,name):
    return np.asarray(x,dtype=np.float64)@w[name+'.weight'].astype(float).T+w[name+'.bias'].astype(float)


def hidden(x,w,name='hidden'):
    return np.maximum(dense(x,w,name),0)


def transfer_schema():
    result={'h_scale':(256,),'retention_sigma':()}
    original=parameter_schema()
    for name in encoder_keys():result['response_encoder.'+name]=original['response_encoder.'+name]
    for name,shape in (('pre_classifier',(768,768)),('classifier',(2,768)),('hidden',(256,3072)),('initial_hidden',(256,3072)),('fixed_pair_head',(2,256))):
        result[name+'.weight']=shape;result[name+'.bias']=(shape[0],)
    result['context_projection.weight']=(768,256)
    return result


def state_digest(w,names,prefix=''):
    h=hashlib.sha256()
    for name in names:
        value=w[prefix+name]
        if value.dtype!=np.float32:raise ValueError((name,value.dtype))
        h.update(f'{name}:torch.float32:{tuple(value.shape)}'.encode());h.update(value.tobytes(order='C'))
    return h.hexdigest()


def feature(u,v,center,scale):
    x=np.concatenate((u,v,np.abs(u-v),u*v),axis=-1)
    return ((x-center)/scale).astype(np.float32)


def repair_audit(a):
    folder=ROOT/'development_snapshot/scalar_hash_fix';log=a.read(folder/'repair_log.json');archive=folder/'before'
    for name,digest in log['old_hashes'].items():a.file(archive/name,digest,'repair archived before/'+name)
    for name,digest in log['new_hashes'].items():a.file(ROOT/name,digest,'repair current after/'+name)
    for name,digest in log['protected_unchanged_hashes'].items():a.file(ROOT/name,digest,'repair protected unchanged/'+name)
    old=(archive/'engine.py').read_text(encoding='utf-8');new=(ROOT/'engine.py').read_text(encoding='utf-8')
    before='tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()';after='tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()'
    a.equal(old.count(before),1,'repair exactly one original expression');a.equal(new,old.replace(before,after),'repair only flatten serialized bytes expression')
    oldprep=a.read(archive/'data/prepared_manifest.json');newprep=a.read(ROOT/'data/prepared_manifest.json');oldprep['source_hashes']['engine.py']=log['new_hashes']['engine.py'];compare(a,newprep,oldprep,'repair preparation only engine hash')
    oldsource=a.read(archive/'results/source_manifest.json');newsource=a.read(ROOT/'results/source_manifest.json');oldsource['preparation_manifest_sha256']=log['new_hashes']['data/prepared_manifest.json'];compare(a,newsource,oldsource,'repair source only preparation linkage')
    oldfreeze=a.read(archive/'analysis_freeze.json');newfreeze=a.read(ROOT/'analysis_freeze.json');a.equal(newfreeze['frozen_utc'],oldfreeze['frozen_utc'],'repair original freeze timestamp retained')
    for name in ('engine.py','data/prepared_manifest.json'):oldfreeze['sources'][str((ROOT/name).resolve())]=log['new_hashes'][name]
    oldfreeze['engineering_revisions']=[log['revision']];compare(a,newfreeze,oldfreeze,'repair analysis only linked hashes plus explicit revision')
    if (ROOT/'results/execution_manifest.json').exists():
        execution=a.read(ROOT/'results/execution_manifest.json');a.check(datetime.fromisoformat(log['revision']['revised_utc']).timestamp()<execution['created_epoch'],'repair before transfer training')
    a.derived['scalar_hash_repair']='Exact one-expression byte serialization fix; scientific sources and existing outputs unchanged; original freeze timestamp preserved.'


def data_audit(a,p):
    prep=a.read(ROOT/'data/prepared_manifest.json')
    for k,v in prep['source_hashes'].items():a.file(ROOT/k,v,'prepared source/'+k)
    for section in ('input_hashes','output_hashes'):
        for k,v in prep[section].items():a.file(k,v,'prepared '+section+'/'+k)
    prior=a.read(Path(p['data_root']).parent/'results/verification_context_training.json')
    a.equal(prior['status'],'PASS','source data already audited')
    data={};groups={}
    for split,n,qcount in (('train',2113,995),('val',451,185),('test',452,193)):
        data[split]={}
        for kind in ('natural','quartets'):
            path=Path(p['data_root'])/f'{kind}_{split}.jsonl';data[split][kind]=a.read(path,True)
            a.equal(a.hashes[str(path.resolve())],prior['input_sha256'][str(path.resolve())],'unchanged independently audited '+str(path))
        d=data[split];d['cells']=[r for q in d['quartets'] for r in q['rows']]
        a.equal(len(d['natural']),n,split+'/natural count');a.equal(Counter(q['policy'] for q in d['quartets']),Counter(random=qcount,hard=qcount),split+'/quartet count')
        groups[split]={r['group'] for r in d['natural']};ix={r['pair']:i for i,r in enumerate(d['natural'])}
        enc=a.npz(ROOT/'data'/f'{split}_encoded.npz');d['encoded']=enc
        for kind in ('natural','cells'):
            rows=d[kind];a.equal(len(set(r['id'] for r in rows)),len(rows),split+'/'+kind+'/unique ids')
            for j,r in enumerate(rows):
                a.equal(r['split'],split,r['id']+'/split')
                if kind=='natural':a.equal(r['label'],int(r['level']==2),r['id']+'/strong Interpretation gold')
                else:a.check('label' not in r,r['id']+'/no invented empathy label')
                for segment,width in (('response',162),('context',255)):
                    body=[x for x,m in zip(r['input_ids'],r[segment+'_mask']) if m];ids=[101]+body+[102];length=len(ids)
                    a.array(enc[f'{kind}__{segment}_input_ids'][j],ids+[0]*(width-length),r['id']+'/'+segment+'/visible tokens',0,0)
                    a.array(enc[f'{kind}__{segment}_attention_mask'][j],[1]*length+[0]*(width-length),r['id']+'/'+segment+'/mask',0,0)
        for q in d['quartets']:
            a.equal([r['cell'] for r in q['rows']],[[0,0],[0,1],[1,0],[1,1]],q['id']+'/cell order')
            for r in q['rows']:a.equal(r['correspondence_label'],int(r['ci']==r['ri']),r['id']+'/provenance gold')
        for policy in ('random','hard'):
            donors=a.read(ROOT/'data'/f'donors_{split}_{policy}.json');expected=[]
            for q in d['quartets']:
                if q['policy']!=policy:continue
                for j in (0,1):
                    ri,di=ix[q['source_pair_ids'][j]],ix[q['source_pair_ids'][1-j]]
                    expected.append(dict(recipient_index=ri,donor_index=di,recipient_id=d['natural'][ri]['id'],donor_context_pair_id=d['natural'][di]['pair'],quartet_id=q['id'],recipient_cell=[j,j],donor_context_cell=[1-j,j]))
            expected.sort(key=lambda r:r['recipient_index']);compare(a,donors,dict(rows=expected,policy=policy),split+'/'+policy+'/donors')
    for x,y in (('train','val'),('train','test'),('val','test')):a.check(groups[x].isdisjoint(groups[y]),x+'/'+y+'/disjoint source groups')
    tr=data['train']['natural'];selected=[];used=set()
    for i in sorted(range(len(tr)),key=lambda i:(hashlib.sha256(('fusion_blind_context|'+tr[i]['pair']).encode()).hexdigest(),tr[i]['pair'])):
        if tr[i]['group'] in used:continue
        selected.append(dict(index=i,id=tr[i]['id'],pair=tr[i]['pair'],group=tr[i]['group']));used.add(tr[i]['group'])
        if len(selected)==8:break
    compare(a,prep['blind_train_contexts'],selected,'independent TRAIN-only anchor selection')
    a.derived['data']=dict(natural_counts={s:len(d['natural']) for s,d in data.items()},source_group_counts={s:len(g) for s,g in groups.items()},old_test_is_exploratory=True)
    return data,prep


def schedules(a,p,data):
    q=data['train']['quartets']
    def rebuild(seed,steps):
        rng=np.random.default_rng(seed);queues={k:[] for k in ('random','hard')};pop={k:np.array([i for i,v in enumerate(q) if v['policy']==k]) for k in queues};out=[]
        for step in range(1,steps+1):
            selected=[]
            for k in queues:
                while len(queues[k])<16:queues[k].extend(rng.permutation(pop[k]).tolist())
                selected+=queues[k][:16];queues[k]=queues[k][16:]
            out.append(dict(step=step,quartet_indices=selected,cell_indices=[4*i+c for i in selected for c in range(4)]))
        return out
    for seed in SEEDS:
        source=a.read(ROOT/'schedules'/f'source_s{seed}.json');a.equal(source,rebuild(20261108+seed,2000),f'source{seed}/independent complete schedule')
        main=a.read(ROOT/'schedules'/f'main_s{seed}.json');aux=rebuild(20261111+seed,400)
        old=a.read(Path(p['source_ro_root'])/'schedules'/f'seed_{seed}.json');expected=[]
        for it,oldit in zip(aux,old):
            qq=it['quartet_indices'];control=qq[:2]+qq[16:18]
            expected.append(dict(step=it['step'],main_indices=oldit['main_indices'],aux_quartet_indices=qq,aux_cell_indices=it['cell_indices'],control_cell_indices=[4*i+c for i in control for c in range(4)]))
        a.equal(main,expected,f'main{seed}/independent complete schedule and balanced control')
        for it in main:
            a.equal(len(it['main_indices']),16,'main16');a.equal(len(it['aux_cell_indices']),128,'aux128');a.equal(len(it['control_cell_indices']),16,'control16')
            a.check(all(0<=i<len(data['train']['natural']) for i in it['main_indices']),'main TRAIN bounds')


def feature_audit(a,p,data,splits):
    source=Path(p['source_learning_root']);sc=a.npz(source/'features/train_scaler.npz');center,scale=sc['center'],sc['scale'];features={}
    prior=a.read(source/'results/verification_learning.json');a.equal(prior['status'],'PASS','source diagnostic complete audit PASS')
    oldtrain=a.npz(source/'features/train.npz');u,v=oldtrain['response_mean'],oldtrain['context_mean'];unscaled=np.concatenate((u,v,np.abs(u-v),u*v),axis=1).astype(float)
    expected_center=unscaled.mean(0);expected_scale=unscaled.std(0);expected_scale[expected_scale<1e-6]=1.
    a.array(center,expected_center,'independent TRAIN-only scaler center',1e-12,1e-12);a.array(scale,expected_scale,'independent TRAIN-only scaler population std',1e-12,1e-12);del unscaled,oldtrain
    foundation_sha=a.file(Path(p['pretrained_path'])/'model.safetensors')
    with safe_open(str(Path(p['pretrained_path'])/'model.safetensors'),framework='numpy') as f:
        hw=hashlib.sha256()
        for name in encoder_keys():
            value=f.get_tensor('distilbert.'+name);hw.update(f'{name}:torch.float32:{tuple(value.shape)}'.encode());hw.update(value.tobytes())
    for split in splits:
        z=a.npz(ROOT/'features'/f'{split}.npz');features[split]=z;meta=a.read(ROOT/'features'/f'{split}.json');fixture=a.npz(ROOT/'features'/f'{split}_pooling_fixture.npz')
        a.equal(meta['foundation_hash'],hw.hexdigest(),split+'/foundation state actual bytes')
        a.equal(meta['feature_sha256'],sha(ROOT/'features'/f'{split}.npz'),split+'/feature hash');a.equal(meta['scaler_source_sha256'],sha(source/'features/train_scaler.npz'),split+'/scaler linkage')
        for kind in ('natural','cells'):
            a.equal(meta['ids'][kind],[r['id'] for r in data[split][kind]],split+'/'+kind+'/feature id alignment')
            u,v=z[kind+'_u'],z[kind+'_v'];a.equal(u.shape,(len(data[split][kind]),768),'u dimensions');a.equal(v.shape,u.shape,'v dimensions')
            a.array(z[kind+'_features'],feature(u,v,center,scale),split+'/'+kind+'/all normalized matching features',0,0)
            if kind=='cells' and split in ('train','val'):
                old=a.npz(source/'features'/f'{split}.npz');a.array(u,old['response_mean'],split+'/exact reused R mean',0,0);a.array(v,old['context_mean'],split+'/exact reused C mean',0,0)
                continue
            for seg,key in (('response','u'),('context','v')):
                prefix=kind+'_'+seg+'_';mask=fixture[prefix+'attention_mask'];body=(np.arange(mask.shape[1])[None]>=1)&(np.arange(mask.shape[1])[None]<mask.sum(1,keepdims=True)-1)
                a.array(fixture[prefix+'body_mask'],body,prefix+'structural body mask',0,0)
                hidden_states=fixture[prefix+'hidden'].astype(float);mean=(hidden_states*body[:,:,None]).sum(1)/np.maximum(body.sum(1),1)[:,None];mean[body.sum(1)==0]=hidden_states[body.sum(1)==0,0]
                a.array(fixture[prefix+'mean'],mean,prefix+'CPU masked mean',2e-6,2e-6);a.array(z[kind+'_'+key][:8],mean,prefix+'cached mean',2e-6,2e-6)
                for field in ('input_ids','attention_mask'):a.array(fixture[prefix+field],data[split]['encoded'][kind+'__'+seg+'_'+field][:8],prefix+field+' exact source',0,0)
    a.derived['foundation_sha256']=foundation_sha
    return features,sc


def read_prediction(a,path,rows,heads=HEADS):
    records=a.read(path,True);a.equal([r['id'] for r in records],[r['id'] for r in rows],str(path)+'/alignment');out={}
    for head in heads:
        out[head]=np.asarray([r[head+'_logits'] for r in records],dtype=np.float32);a.equal(out[head].shape,(len(rows),2),str(path)+'/'+head+'/shape');a.check(np.isfinite(out[head]).all(),str(path)+'/'+head+'/finite')
    return out


def qmetric(rows,logits):
    z=logits.astype(float);s=(z[:,1]-z[:,0]).reshape(-1,4);out={}
    for policy in ('random','hard'):
        v=s[[i for i,q in enumerate(rows) if q['policy']==policy]];inter=(v[:,0]-v[:,2])-(v[:,1]-v[:,3]);m=v.ravel();y=np.tile([1,0,0,1],len(v))
        out[policy]=dict(n_quartets=len(v),quartet_accuracy=float(np.mean((inter>0)+.5*(inter==0))),ties=int((inter==0).sum()),row_accuracy=float(np.mean((m>0)==y)),row_auc=auc(y,m),row_ce=float(np.logaddexp(0,-(2*y-1)*m).mean()),mean_interaction=float(inter.mean()))
    return out


def source_audit(a,p,data,features,splits):
    manifest=a.read(ROOT/'results/source_manifest.json');a.equal(manifest['preparation_manifest_sha256'],sha(ROOT/'data/prepared_manifest.json'),'source preparation link')
    for path,digest in manifest['feature_hashes'].items():a.file(path,digest,'source feature hash')
    source_raw={s:{} for s in splits};sources={};stats={}
    for seed in SEEDS:
        m=manifest['sources'][str(seed)];a.file(m['path'],m['sha256'],'source checkpoint');a.file(m['stats_path'],m['stats_sha256'],'source stats')
        w=tensors(m['path']);sources[seed]=w;st=a.npz(m['stats_path']);stats[seed]=st;log=a.read(Path(m['path']).parent/'training.json')
        a.equal(set(w),{'hidden.weight','hidden.bias','output.weight','output.bias'},'source schema')
        digest=state_digest(w,('hidden.weight','hidden.bias','output.weight','output.bias'));a.equal(digest,m['state_hash'],'source independent state hash');a.equal(digest,log['source_state_hash'],'source log state')
        a.equal(log['steps'],2000,'fixed source2000');a.equal(log['reused_exact_source'],seed==17,'source17 exact reuse only')
        if seed==17:a.equal(sha(m['path']),sha(Path(p['source_learning_root'])/'checkpoints/frozen_mlp_s17_step2000.safetensors'),'source17 exact bytes')
        else:
            a.equal([r['step'] for r in log['training']],list(range(1,2001)),'source full2000 logs');a.equal([r['step'] for r in log['curves']],[0,400,1000,2000],'source fixed curves')
            for row in log['training']:a.check(np.isfinite(row['row_ce']) and row['row_ce']>=0 and np.isfinite(row['gradient_norm_before_clip']),'source finite training')
            for curve in log['curves']:
                step=curve['step'];cp=Path(m['path']).parent/f'step{step:04d}.safetensors';a.file(cp);cw=tensors(cp)
                for split in ('train','val'):
                    cpred=read_prediction(a,cp.parent/'predictions'/f'step{step:04d}_{split}.jsonl',data[split]['cells'],('pair',))['pair']
                    a.array(cpred,dense(hidden(features[split]['cells_features'],cw),cw,'output'),f'source{seed}/step{step}/{split}/independent curve logits',1e-4,1e-5)
                    compare(a,curve['metrics'][split],qmetric(data[split]['quartets'],cpred),f'source{seed}/step{step}/{split}/curve metrics')
        for split in splits:
            raw=read_prediction(a,ROOT/'results/predictions'/f'source_s{seed}_{split}_correspondence.jsonl',data[split]['cells'],('pair',))['pair'];source_raw[split][seed]=raw
            h=hidden(features[split]['cells_features'],w);pred=dense(h,w,'output');a.array(raw,pred,f'source{seed}/{split}/independent MLP logits',1e-4,1e-5)
            if split in ('train','val'):compare(a,log['final_metrics'][split],qmetric(data[split]['quartets'],raw),f'source{seed}/{split}/metrics')
            if split=='train':
                a.array(st['teacher_h'],h,f'source{seed}/teacher h',1e-4,1e-5);margin=raw[:,1].astype(float)-raw[:,0].astype(float);a.array(st['teacher_margins'],margin,'teacher margins',0,0)
                sigma=max(float(margin.std()),1e-6);a.near(float(st['retention_sigma']),sigma,'TRAIN population sigma',1e-12,1e-12)
                rms=np.sqrt(np.mean(st['teacher_h'].astype(float)**2,axis=0));rms[rms<1e-6]=1.;a.array(st['h_scale'],rms,'TRAIN h RMS',1e-6,1e-6)
    return source_raw,sources,stats,manifest


def checkpoint_audit(a,p,data,sources,stats,manifest):
    execution=a.read(ROOT/'results/execution_manifest.json');locked=a.read(ROOT/'results/final_checkpoint_manifest.json');evaluation=a.read(ROOT/'results/evaluation_start.json');prep=a.read(ROOT/'data/prepared_manifest.json')
    train_features=a.npz(ROOT/'features/train.npz')['natural_features']
    a.equal(execution['source_manifest_sha256'],sha(ROOT/'results/source_manifest.json'),'execution source manifest');compare(a,execution['sources'],prep['source_hashes'],'execution frozen sources');compare(a,execution['config'],p['training'],'execution fixed config')
    a.equal(locked['execution_manifest_sha256'],sha(ROOT/'results/execution_manifest.json'),'lock execution link');a.equal(evaluation['final_manifest_sha256'],sha(ROOT/'results/final_checkpoint_manifest.json'),'evaluation lock link')
    a.check(manifest['locked_epoch']<execution['created_epoch']<locked['locked_before_test_epoch']<evaluation['epoch'],'source/train/final/evaluate chronology')
    a.equal(set(locked['checkpoints']),{f'{arm}_s{s}' for s in SEEDS for arm in ARMS},'all12 final locks')
    schema=transfer_schema();final_hashes={};changes={}
    for seed in SEEDS:
        initial_path=ROOT/'checkpoints'/f'initial_s{seed}.safetensors';a.file(initial_path);initial=tensors(initial_path);a.equal(set(initial),set(schema),'initial complete parameter schema')
        for k,shape in schema.items():a.equal(initial[k].shape,shape,'initial shape/'+k);a.equal(str(initial[k].dtype),'float32','initial master dtype/'+k)
        initial_digest=state_digest(initial,schema);ro_path=Path(p['source_ro_root'])/'checkpoints'/f'response_only_s{seed}.safetensors';a.file(ro_path)
        with safe_open(str(ro_path),framework='numpy') as ro:
            for name in schema:
                if name.startswith(('response_encoder.','pre_classifier.','classifier.')):a.array(initial[name],ro.get_tensor(name),'initial nativeRO exact/'+name,0,0)
        for prefix,src in (('hidden','hidden'),('initial_hidden','hidden'),('fixed_pair_head','output')):
            for suffix in ('weight','bias'):a.array(initial[prefix+'.'+suffix],sources[seed][src+'.'+suffix],'initial source exact/'+prefix+'.'+suffix,0,0)
        a.check(np.count_nonzero(initial['context_projection.weight'])==0,'initial projection exactly zero');a.array(initial['h_scale'],stats[seed]['h_scale'],'initial hscale',0,0);a.array(initial['retention_sigma'],np.asarray(stats[seed]['retention_sigma'],dtype=np.float32),'initial sigma FP32',0,0)
        for arm in ARMS:
            tag=f'{arm}_s{seed}';lock=locked['checkpoints'][tag];a.file(lock['path'],lock['sha256'],'locked final/'+tag);w=tensors(lock['path']);a.equal(set(w),set(schema),tag+'/complete schema')
            for name,shape in schema.items():a.equal(w[name].shape,shape,tag+'/shape/'+name);a.check(np.isfinite(w[name]).all(),tag+'/finite/'+name)
            digest=state_digest(w,schema);final_hashes[tag]=digest;a.equal(digest,lock['state_hash'],tag+'/independent final state hash')
            log=a.read(ROOT/'results/training'/f'{tag}.json');a.equal(log['complete'],True,tag+'/complete');a.equal(log['steps'],400,tag+'/fixed final400');a.equal(log['main_exposures'],6400,tag+'/main exposures');a.equal(log['auxiliary_feature_exposures'],51200,tag+'/aux exposures');a.equal(log['selected_on_test'],False,tag+'/no TEST selection')
            a.equal(log['initial_state_hash'],initial_digest,tag+'/common initial actual hash');a.equal(log['final_state_hash'],digest,tag+'/final log hash');a.equal(log['checkpoint_sha256'],lock['sha256'],tag+'/final checkpoint sha')
            a.equal([r['step'] for r in log['training']],list(range(1,401)),tag+'/complete step logs');a.equal([r['step'] for r in log['dev']],[0,100,200,300,400],tag+'/fixed descriptive DEV times')
            for row in log['training']:
                step=row['step'];weight=.5 if arm=='transfer_retain' else 0.;a.near(row['combined_loss'],row['main_loss']+weight*row['retention_loss'],tag+'/loss formula',2e-6,2e-6)
                ratio=step/40 if step<40 else (400-step)/360
                a.array(row['learning_rates_after_step'],np.array([2e-5,2e-5,1e-4])*ratio,tag+'/linear LR',1e-12,1e-10)
                a.check(all(np.isfinite(row[k]) and row[k]>=0 for k in ('main_loss','retention_loss','gradient_norm_before_clip')),tag+'/finite losses/gradients')
                diag=row['gradient_diagnostic'];a.equal(diag is not None,step in (1,100,200,300,400),tag+'/fixed gradient times')
                if diag:
                    a.equal(diag['retention_weight_applied'],weight,tag+'/retain attached');a.equal(diag['retention_projection_norm'],0.,tag+'/retain cannot update projection directly')
                    if arm=='response_only':a.equal(diag['main_h_norm'],0.,tag+'/RO main h no grad');a.equal(diag['main_projection_norm'],0.,tag+'/RO projection no grad')
            changed={}
            for name in schema:
                same=np.array_equal(w[name],initial[name]);changed[name]=not same
                if name.startswith(('initial_hidden.','fixed_pair_head.')) or name in ('h_scale','retention_sigma') or (arm=='response_only' and name.startswith(('hidden.','context_projection.'))):a.check(same,tag+'/frozen actual bytes/'+name)
            for prefix in ('response_encoder.','pre_classifier.','classifier.'):
                a.check(any(v for k,v in changed.items() if k.startswith(prefix)),tag+'/actual trained changes/'+prefix)
            if arm!='response_only':
                for prefix in ('hidden.','context_projection.'):a.check(any(v for k,v in changed.items() if k.startswith(prefix)),tag+'/actual branch training/'+prefix)
            for prefix in ('initial_hidden','fixed_pair_head'):a.equal(log['fixed_component_hashes'][prefix],state_digest(w,('weight','bias'),prefix+'.'),tag+'/fixed component reconstructed hash/'+prefix)
            fixture=a.npz(ROOT/'results/initial_checks'/f'{tag}.npz');meta=a.read(ROOT/'results/initial_checks'/f'{tag}.json');a.equal(meta['ids'],[r['id'] for r in data['train']['natural'][:16]],tag+'/initial fixture rows')
            a.array(fixture['pair_features'],train_features[:16],tag+'/initial fixture exact TRAIN features',0,0)
            a.equal(meta['source_ro_checkpoint_sha256'],sha(ro_path),tag+'/initial fixture actual sourceRO hash');a.equal(meta['source_pair_checkpoint_sha256'],manifest['sources'][str(seed)]['sha256'],tag+'/initial fixture actual source pair hash');a.equal(meta['gate'],0 if arm=='response_only' else 1,tag+'/initial gate')
            a.array(fixture['current_h'],hidden(fixture['pair_features'],initial),tag+'/initial h reconstruction',1e-4,1e-5);a.array(fixture['current_h'],fixture['initial_h'],tag+'/initial h exact',0,0)
            main=dense(np.maximum(dense(fixture['response_cls'],initial,'pre_classifier'),0),initial,'classifier');a.array(fixture['main_logits'],main,tag+'/initial native readout',3e-5,5e-6);a.array(fixture['main_logits'],fixture['native_ro_readout_logits'],tag+'/zero branch identity',0,0)
            gate=0 if arm=='response_only' else 1;a.array(fixture['pair_logits'],dense(gate*fixture['current_h'],initial,'fixed_pair_head'),tag+'/initial gated pair',1e-4,1e-5)
            a.array(fixture['ungated_source_pair_logits'],dense(fixture['initial_h'],initial,'fixed_pair_head'),tag+'/initial ungated source',1e-4,1e-5)
            for field in ('response_input_ids','response_attention_mask'):a.array(fixture[field],data['train']['encoded']['natural__'+field][:16],tag+'/initial visible input',0,0)
            changes[tag]=[name for name,yes in changed.items() if yes];del w
        del initial
    a.derived['trained_parameter_changes']=changes
    return final_hashes


def main_logits(r,h,w,gate=1):
    z=dense(r,w,'pre_classifier')
    if gate:z=z+(np.asarray(h,dtype=float)/w['h_scale'])@w['context_projection.weight'].astype(float).T
    return dense(np.maximum(z,0),w,'classifier')


def output_audit(a,p,data,features,sc,final_hashes):
    integrity=a.read(ROOT/'results/integrity.json');a.equal(integrity['status'],'PASS','reported integrity');a.equal(integrity['models_evaluated'],12,'all12 evaluated')
    for name,digest in integrity['prediction_hashes'].items():a.file(ROOT/name,digest,'immutable output/'+name)
    descriptive=a.read(ROOT/'results/descriptive_summary.json');raw={};mechs={};maxerr=0.;anchors=a.read(ROOT/'data/prepared_manifest.json')['blind_train_contexts'];blindv=features['train']['natural_v'][[v['index'] for v in anchors]]
    import torch
    torch.set_num_threads(2)
    for seed in SEEDS:
        for arm in ARMS:
            tag=f'{arm}_s{seed}';raw[tag]={};gate=0 if arm=='response_only' else 1
            w=tensors(ROOT/'checkpoints'/f'{tag}.safetensors',('pre_classifier.','classifier.','hidden.','initial_hidden.','fixed_pair_head.','context_projection.','h_scale'))
            mi=a.read(ROOT/'results/integrity_models'/f'{tag}.json');a.equal(mi['before'],final_hashes[tag],tag+'/evaluation before actual state');a.equal(mi['after'],final_hashes[tag],tag+'/evaluation after actual state')
            for split in ('val','test'):
                d=data[split];raw[tag][split]={};rs=raw[tag][split]
                rs['natural']=read_prediction(a,ROOT/'results/predictions'/f'{tag}_{split}_natural.jsonl',d['natural']);rs['conditions']={}
                for condition in (('baseline','gate0') if split=='val' else ('baseline','gate0','blind_context_mean','initial_h')):
                    suffix='' if condition=='baseline' else '_'+condition
                    rs['conditions'][condition]=read_prediction(a,ROOT/'results/predictions'/f'{tag}_{split}_correspondence{suffix}.jsonl',d['cells'])
                    h=hidden(features[split]['cells_features'],w,'initial_hidden' if condition=='initial_h' else 'hidden')
                    if condition=='blind_context_mean':
                        u=features[split]['cells_u'];x=feature(np.repeat(u[:,None],8,axis=1),np.repeat(blindv[None],len(u),axis=0),sc['center'],sc['scale']);h=hidden(x,w).mean(1)
                    actual_gate=0 if condition=='gate0' else gate;pair=dense(actual_gate*h,w,'fixed_pair_head')
                    a.array(rs['conditions'][condition]['pair'],pair,tag+'/'+split+'/'+condition+'/full fixed pair reconstruction',1e-4,1e-5)
                    if condition in ('gate0','blind_context_mean'):
                        for head in HEADS:
                            z=rs['conditions'][condition][head].reshape(-1,4,2);a.array(z[:,0],z[:,2],tag+'/'+condition+'/'+head+'/exact fixedR invariance A',0,0);a.array(z[:,1],z[:,3],tag+'/'+condition+'/'+head+'/exact fixedR invariance B',0,0)
                ds=descriptive[tag+'_'+split]
                compare(a,ds['pairing'],qmetric(d['quartets'],rs['conditions']['baseline']['pair']),tag+'/'+split+'/descriptive pair');compare(a,ds['main_pairing'],qmetric(d['quartets'],rs['conditions']['baseline']['main']),tag+'/'+split+'/descriptive main quartet')
                if arm=='pairing_control':a.check('main' not in ds,tag+'/no invalid human-label performance')
                else:
                    z=rs['natural']['main'];y=np.array([r['label'] for r in d['natural']]);m=z[:,1]-z[:,0];old=metrics(y,z)
                    expected=dict(n=len(y),macro_f1=old['macro_f1'],accuracy=old['accuracy'],auc=old['auc'],ce=float(np.logaddexp(0,-(2*y-1)*m).mean()))
                    compare(a,ds['main'],expected,tag+'/'+split+'/natural descriptive metrics')
            if arm!='response_only':
                pred=read_prediction(a,ROOT/'results/predictions'/f'{tag}_train_correspondence.jsonl',data['train']['cells'],('pair',));raw[tag]['train']={'conditions':{'baseline':pred}}
                a.array(pred['pair'],dense(hidden(features['train']['cells_features'],w),w,'fixed_pair_head'),tag+'/allTRAIN fixed pair reconstruction',1e-4,1e-5)
            mech=a.npz(ROOT/'results/mechanism'/f'{tag}.npz');mechs[tag]=mech;c=a.npz(ROOT/'results/mechanism'/f'{tag}_components.npz');meta=a.read(ROOT/'results/mechanism'/f'{tag}.json')
            a.equal(set(mech),{condition+'__'+head+'_logits' for condition in CONDS for head in HEADS},tag+'/all mechanism outputs');a.equal([r['id'] for r in meta['rows']],[r['id'] for r in data['test']['natural']],tag+'/mechanism row alignment')
            a.array(c['h_scale'],w['h_scale'],tag+'/mechanism hscale',0,0)
            for name,x in c.items():a.check(np.isfinite(x).all(),tag+'/'+name+'/finite')
            a.array(c['current_h'],hidden(features['test']['natural_features'],w),tag+'/all current h independent reconstruction',1e-4,1e-5);a.array(c['initial_h'],hidden(features['test']['natural_features'],w,'initial_hidden'),tag+'/all initial h independent reconstruction',1e-4,1e-5)
            u=features['test']['natural_u'];x=feature(np.repeat(u[:,None],8,axis=1),np.repeat(blindv[None],len(u),axis=0),sc['center'],sc['scale']);parts=hidden(x,w)
            a.array(c['blind_h_components'],parts,tag+'/all8 TRAIN-anchor hidden vectors',1e-4,1e-5);a.array(c['blind_h'],c['blind_h_components'].astype(float).mean(1),tag+'/anchor average',3e-6,3e-6)
            norm=np.linalg.norm(c['current_h'].astype(float),axis=1)
            for random_seed in (101,202):
                directions=[]
                for row in data['test']['natural']:
                    digest=hashlib.sha256(f"context_transfer_random|{random_seed}|{row['id']}".encode()).digest();g=torch.Generator(device='cpu');g.manual_seed(int.from_bytes(digest[:8],'big')%(2**63-1));v=torch.randn(256,generator=g,dtype=torch.float32).numpy().astype(float);directions.append(v/np.linalg.norm(v))
                a.array(c[f'random_h_{random_seed}'],np.stack(directions)*norm[:,None],tag+'/deterministic norm random'+str(random_seed),1e-5,3e-6)
            mapping=dict(baseline='current_h',gate0='current_h',random_norm_101='random_h_101',random_norm_202='random_h_202',blind_context_mean='blind_h',initial_h='initial_h',restore_original='current_h',baseline_replay='current_h')
            for condition,hkey in mapping.items():
                g=0 if condition=='gate0' else gate;pred={'main':main_logits(c['response_cls'],c[hkey],w,g),'pair':dense(g*c[hkey],w,'fixed_pair_head')}
                for head in HEADS:
                    z=mech[condition+'__'+head+'_logits'];a.equal(z.shape,(452,2),tag+'/mechanism shape');a.array(z,pred[head],tag+'/'+condition+'/'+head+'/independent downstream reconstruction',1e-4,1e-5);maxerr=max(maxerr,float(np.max(np.abs(z-pred[head]))))
                    if condition in ('restore_original','baseline_replay') or gate==0:a.array(z,mech['baseline__'+head+'_logits'],tag+'/'+condition+'/'+head+'/exact identity',0,0)
            for i,row in enumerate(meta['rows']):
                for key,v in (('h_norm','current_h'),('initial_h_norm','initial_h'),('blind_h_norm','blind_h')):a.near(row[key],np.linalg.norm(c[v][i].astype(float)),tag+'/'+key,1e-5,3e-6)
                contrib=(c['current_h'][i].astype(float)/w['h_scale'])@w['context_projection.weight'].astype(float).T;a.near(row['main_contribution_norm'],np.linalg.norm(contrib),tag+'/main contribution norm',1e-5,3e-6)
            for policy in ('random','hard'):
                donor=a.npz(ROOT/'results/mechanism'/f'{tag}_donor_{policy}.npz');dm=a.read(ROOT/'results/mechanism'/f'{tag}_donor_{policy}.json');original=a.read(ROOT/'data'/f'donors_test_{policy}.json');compare(a,dm['rows'],original['rows'],tag+'/'+policy+'/donor rows')
                ri=[r['recipient_index'] for r in dm['rows']];di=[r['donor_index'] for r in dm['rows']];dh=hidden(feature(features['test']['natural_u'][ri],features['test']['natural_v'][di],sc['center'],sc['scale']),w)
                for head in HEADS:
                    a.array(donor['donor_context__'+head+'_logits'],donor['donor_contribution_patch__'+head+'_logits'],tag+'/'+policy+'/donor patch exact/'+head,0,0);a.array(donor['gate0_original__'+head+'_logits'],donor['gate0_donor__'+head+'_logits'],tag+'/'+policy+'/g0 donor exact/'+head,0,0)
                a.array(donor['donor_context__pair_logits'],dense(gate*dh,w,'fixed_pair_head'),tag+'/'+policy+'/independent donor pair',1e-4,1e-5)
                a.array(donor['donor_context__main_logits'],main_logits(c['response_cls'][ri],dh,w,gate),tag+'/'+policy+'/independent donor main',1e-4,1e-5)
                a.array(donor['gate0_original__main_logits'],main_logits(c['response_cls'][ri],dh,w,0),tag+'/'+policy+'/independent donor gate0 main',1e-4,1e-5)
    a.derived['downstream_reconstruction_max_abs_error']=maxerr
    return raw,mechs


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args();a=Audit();a.file(__file__)
    for helper in ('verify_fusion.py','verify_fusion_training.py','verify_fusion_analysis.py'):a.file(ROOT.parent/'research_context_fusion'/helper)
    a.file(ROOT/'verify_transfer_analysis.py')
    try:
        p=a.read(ROOT/'protocol.json');a.read(ROOT/'causal_protocol.json');repair_audit(a);data,prep=data_audit(a,p);schedules(a,p,data);splits=('train','val') if args.prepare_only else ('train','val','test');features,sc=feature_audit(a,p,data,splits);source_raw,sources,stats,manifest=source_audit(a,p,data,features,splits)
        if not args.prepare_only:
            states=checkpoint_audit(a,p,data,sources,stats,manifest);raw,mech=output_audit(a,p,data,features,sc,states);verify_analysis(a,p,data,raw,mech,source_raw)
    except Exception as exc:a.check(False,'audit exception',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
    for path,digest in list(a.hashes.items()):a.equal(sha(path),digest,'unchanged during audit/'+path)
    report=dict(status='FAIL' if a.failures else 'PASS',scope='Preparation/source TRAIN-DEV only' if args.prepare_only else 'Complete transfer: data, schedules, source features and MLPs, all12 checkpoints/training records, raw predictions, hidden interventions, fixed-run paired bootstrap and decisions',checks=a.checks,failed_checks=len(a.failures),failures=a.failures,input_sha256=a.hashes,derived=a.derived,timestamp_utc=datetime.now(timezone.utc).isoformat(),runtime=dict(device='CPU',experiment_modules_imported=False,transformer_forward=False,torch_used_only_for_documented_random_primitive=True),limitations=['Saved training logs and endpoint parameter bytes are audited; optimization is not independently rerun.','Pooling arithmetic checked on saved first8 hidden-state fixtures; foundation transformer forward is not independently rerun.','Chronology is consistency of local records, not trusted external timestamp.','Old TEST is development-exposed; independently recomputed metrics do not make it a fresh test.','Scientific gates remain local project-planning standards, not CS230 grade guarantees.'])
    output=ROOT/'results'/('verification_transfer_preparation.json' if args.prepare_only else 'verification_transfer.json');output.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf-8');print(json.dumps(dict(status=report['status'],checks=a.checks,failed_checks=len(a.failures),output=str(output),first_failures=a.failures[:5]),ensure_ascii=False,default=str));return 1 if a.failures else 0


if __name__=='__main__':raise SystemExit(main())
