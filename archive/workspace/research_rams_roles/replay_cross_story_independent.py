"""Independent first16 DEV cross-story replay, using next-block input hooks."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, time, traceback
import numpy as np
import torch
from safetensors.torch import load_file
from replay_native_independent import IndependentSpanNetwork, state_digest, digest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/cross_story_dev/independent_replay'


def main():
    if (OUT/'summary.json').exists():
        raise RuntimeError('No silent overwrite of independent replay')
    OUT.mkdir(parents=True, exist_ok=True)
    checks, failures, hashes, errors, norm_records = 0, [], {}, {}, {}
    started = time.time()
    def check(ok, name, detail=None):
        nonlocal checks
        checks += 1
        if not bool(ok): failures.append(dict(check=name, detail=detail))
    def source(path):
        p = Path(path); hashes[str(p.resolve())] = digest(p); return p
    def read(path, lines=False):
        text = source(path).read_text(encoding='utf-8')
        return [json.loads(s) for s in text.splitlines() if s.strip()] if lines else json.loads(text)
    def close(a, b, name, atol=1e-5, rtol=0.):
        a, b = np.asarray(a), np.asarray(b)
        error = float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
        errors[name] = error
        check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,atol=atol,rtol=rtol), name, dict(max_abs=error,atol=atol,rtol=rtol))
    try:
        source(__file__); source(ROOT/'replay_native_independent.py')
        exe = read(ROOT/'results/cross_story_dev/execution.json')
        check(exe['recipient_split']=='dev' and not exe['test_inference'], 'DEV only source')
        check(exe['inherited_layer']==2 and exe['layers']==[0,2,6], 'fixed inherited layer2')
        ps = read(ROOT/'results/cross_story_dev/pairs.jsonl',True)[:16]
        meta = read(ROOT/'results/cross_story_dev/raw/batch_00000.json')
        path = source(ROOT/'results/cross_story_dev/raw/batch_00000.npz')
        check(digest(path)==meta['sha256'], 'original raw digest')
        with np.load(path,allow_pickle=False) as f: raw={k:f[k].copy() for k in f.files}
        check(raw['pair_indices'].tolist()==list(range(16)) and meta['ids']==[p['id'] for p in ps], 'fixed first16 IDs, no outcome selection')
        data={}
        for split in ('train','dev'):
            with np.load(source(ROOT/f'data/encoded_{split}.npz'),allow_pickle=False) as f:
                data[split]={k:f[k].copy() for k in ('input_ids','input_mask')}
        cp=exe['checkpoint'];source(cp['path']);check(digest(cp['path'])==cp['sha256'],'original checkpoint digest')
        local=read(ROOT/'protocol.json')['models']['pretrained_path']
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()
        model=IndependentSpanNetwork(local);model.load_state_dict(load_file(cp['path']),strict=True);model.to('cuda').eval()
        before=state_digest(model);check(before==cp['state_hash'],'exact loaded state')
        next_block=model.encoder.transformer.layer[2]
        rolefield=read(ROOT/'data/prepared_manifest.json')['configuration']['query_field_positions']['role']
        def forward(split, rows, replacements=None):
            ii=torch.as_tensor(data[split]['input_ids'][rows],device='cuda',dtype=torch.long)
            mm=torch.as_tensor(data[split]['input_mask'][rows],device='cuda',dtype=torch.long)
            capture={}
            def hook(module,args,kwargs):
                h=kwargs['x'] if 'x' in kwargs else args[0];capture['incoming']=h.clone();new=h.clone()
                if replacements is not None:
                    for i,p in enumerate(ps):new[i,p['role_positions']]=replacements[i]
                capture['actual']=new.clone()
                if 'x' in kwargs:
                    kk=dict(kwargs);kk['x']=new;return args,kk
                return (new,)+args[1:],kwargs
            handle=next_block.register_forward_pre_hook(hook,with_kwargs=True)
            try:z,hidden=model(ii,mm)
            finally:handle.remove()
            close(capture['incoming'].cpu().numpy(),hidden[2].cpu().numpy(),'next-block input equals prior-block hidden',0.)
            return z,capture
        caches={}
        logits={};states={}
        with torch.inference_mode():
            for split,keys in [('dev',('row_a','row_b')),('train',('donor_row_a','donor_row_b'))]:
                # Match the recorded constant16 numerical execution while deriving
                # cache content independently from new native forward calls.
                wanted=sorted({p[k] for p in ps for k in keys});cache={}
                for begin in range(0,len(wanted),16):
                    rows=wanted[begin:begin+16];padded=rows+[rows[-1]]*(16-len(rows));z,captured=forward(split,padded)
                    for i,row in enumerate(rows):
                        positions=[p for p in rolefield if data[split]['input_mask'][row,p]]
                        cache[row]=dict(logits=z[i].cpu().numpy(),hidden=captured['incoming'][i,positions].clone())
                caches[split]=cache
            rc,dc=caches['dev'],caches['train']
            ra=[p['row_a'] for p in ps]
            for name,key in [('natural_a','row_a'),('natural_b','row_b')]:
                logits[name]=np.stack([rc[p[key]]['logits'] for p in ps]);close(logits[name],raw['logits'][1,exe['conditions'].index(name)],name+'/all saved logits')
            donor_z=np.stack([[dc[p['donor_row_a']]['logits'],dc[p['donor_row_b']]['logits']] for p in ps])
            close(donor_z,raw['donor_natural_logits'],'donor A/B all saved logits')
            natural,capture=forward('dev',ra);ha=capture['incoming'];close(natural.cpu().numpy(),logits['natural_a'],'recipient identity replay all logits')
            rolemask=torch.zeros((16,512),device='cuda',dtype=torch.bool)
            for i,p in enumerate(ps):rolemask[i,p['role_positions']]=True
            dn=torch.stack([torch.linalg.vector_norm(dc[p['donor_row_b']]['hidden']-dc[p['donor_row_a']]['hidden']) for p in ps])
            close(dn.cpu().numpy(),raw['paired_role_delta_norms'][1],'actual donor DB-DA norm',2e-5,2e-5)
            for name in exe['conditions'][2:]:
                values=[]
                for i,p in enumerate(ps):
                    da=dc[p['donor_row_a']]['hidden'];db=dc[p['donor_row_b']]['hidden']
                    if name=='same_role':v=da
                    elif name=='cross_role':v=db
                    elif name=='self':v=rc[p['row_a']]['hidden']
                    else:
                        seed=int(name.split('_')[1]);text='|'.join(map(str,[p['directed_recipient_id'],p['donor_pair_id'],p['stratum'],2,seed]))
                        numeric=int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')
                        gaussian=torch.as_tensor(np.random.default_rng(numeric).standard_normal(tuple(da.shape)).astype(np.float32),device='cuda')
                        v=da+gaussian*(dn[i]/torch.linalg.vector_norm(gaussian).clamp_min(1e-30))
                    values.append(v)
                z,capture=forward('dev',ra,values);logits[name]=z.cpu().numpy();ci=exe['conditions'].index(name)
                close(logits[name],raw['logits'][1,ci],name+'/all saved logits')
                close(capture['incoming'].cpu().numpy(),ha.cpu().numpy(),name+'/recipient incoming states exact',0.)
                close(capture['actual'][~rolemask].cpu().numpy(),ha[~rolemask].cpu().numpy(),name+'/all non-role states unchanged',0.)
                replacement_norm=[];increments=[];token_norm=np.zeros((16,8),np.float32);padded=np.zeros((16,8,768),np.float32)
                for i,p in enumerate(ps):
                    pos=p['role_positions'];actual=capture['actual'][i,pos];da=dc[p['donor_row_a']]['hidden']
                    close(actual.cpu().numpy(),values[i].cpu().numpy(),name+f'/pair{i} actual inserted hidden',0.)
                    delta=actual-ha[i,pos];replacement_norm.append(float(torch.linalg.vector_norm(delta)))
                    increments.append(float(torch.linalg.vector_norm(actual-da)))
                    token_norm[i,:len(pos)]=torch.linalg.vector_norm(delta,dim=-1).cpu().numpy();padded[i,:len(pos)]=actual.cpu().numpy()
                states[name]=padded
                close(replacement_norm,raw['replacement_norms'][1,ci],name+'/whole replacement norm',2e-5,2e-5)
                close(increments,raw['increment_from_da_norms'][1,ci],name+'/increment relative to DA',2e-5,2e-5)
                close(token_norm,raw['per_token_replacement_norms'][1,ci],name+'/token replacement norm',2e-5,2e-5)
                if name.startswith('random_'):close(increments,dn.cpu().numpy(),name+'/random around DA matches DB-DA norm',2e-5,2e-5)
                norm_records[name]=dict(replacement_from_recipient=replacement_norm,increment_from_da=increments)
            restored,_=model(torch.as_tensor(data['dev']['input_ids'][ra],device='cuda',dtype=torch.long),torch.as_tensor(data['dev']['input_mask'][ra],device='cuda',dtype=torch.long))
            close(restored.cpu().numpy(),logits['natural_a'],'post-removal raw logits restored',0.)
            for name,cache,key in [('natural_a',rc,'row_a'),('natural_b',rc,'row_b'),('donor_a',dc,'donor_row_a'),('donor_b',dc,'donor_row_b')]:
                padded=np.zeros((16,8,768),np.float32)
                for i,p in enumerate(ps):padded[i,:len(p['role_positions'])]=cache[p[key]]['hidden'].cpu().numpy()
                states[name]=padded
        check(state_digest(model)==before,'parameters unchanged')
        file=OUT/'hidden_and_logits.npz';names=list(states)
        np.savez_compressed(file,conditions=np.asarray(exe['conditions']),logits=np.stack([logits[n] for n in exe['conditions']]),donor_natural_logits=donor_z,
            hidden_names=np.asarray(names),role_hidden_states=np.stack([states[n] for n in names]),paired_role_delta_norms=dn.cpu().numpy(),pair_indices=np.arange(16))
        evidence=digest(file);device=torch.cuda.get_device_name(0);del model;torch.cuda.empty_cache()
    except Exception as exc:
        failures.append(dict(check='exception',detail=dict(error=str(exc),traceback=traceback.format_exc())));evidence=None;device=None
    for path,h in hashes.items():check(digest(path)==h,'source unchanged/'+path)
    result=dict(status='FAIL' if failures else 'PASS',checks=checks,failures=failures,started_epoch=started,completed_epoch=time.time(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),input_sha256=hashes,numerical_max_abs=errors,observed_norms=norm_records,evidence_sha256=evidence,
        fixed_population='First16 original cross-story DEV directed cases, exactly batch_00000, no filtering by correctness/effect.',
        independence='Separately defined DistilBERT+Linear model, independent new forward calls for all four natural inputs and random vectors. Replaces NEXT-block input with forward_pre_hook, instead of production previous-block output hook. No production modules imported.',
        runtime=dict(device=device,GPU_used=True,TEST_forward=False,split='DEV',precision='FP32'),
        limitations=['Implementation replay of16 fixed cases, not independent population-level scientific evidence.','Shares installed native Transformers/PyTorch architecture, original checkpoint and prepared inputs by design.'])
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],checks=checks,failures=failures[:3],elapsed_seconds=result['completed_epoch']-started,
        max_saved_logit_error=max((v for k,v in errors.items() if k.endswith('all saved logits')),default=None),output=str(OUT/'summary.json')),ensure_ascii=False))
    return 1 if failures else 0


if __name__=='__main__':raise SystemExit(main())
