import os, sys, json, time, hashlib, gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'mechanistic_v2'))
import core as old
import torch
import numpy as np
from common import model_at, batch_inputs, save_json, DEVICE, metrics

CFG=json.loads((ROOT/'protocol.json').read_text())
for s in ['results','logs','output/pdf','tmp/pdfs']: (ROOT/s).mkdir(exist_ok=True,parents=True)

def log(event,**kwargs):
    obj=dict(event=event,timestamp=time.time(),**kwargs)
    print(json.dumps(obj),flush=True)
    with (ROOT/'logs/events.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def start():
    h=digest(ROOT/'protocol.json');p=ROOT/'results/start.json'
    if p.exists():
        prev=json.loads(p.read_text());assert prev['protocol_sha256']==h
        assert time.time()-prev['timestamp']<CFG['runtime_cap_seconds'],'Eight-hour window elapsed'
    else:save_json(p,dict(timestamp=time.time(),protocol_sha256=h))

def masks(enc):
    am=enc['attention_mask'].bool();r=enc['response_mask'].bool();n,t=am.shape
    positions=torch.arange(t)[None,:]
    firstsep=r.sum(1)+1;lastsep=am.sum(1)-1
    cls=(positions==0).expand(n,-1)
    sep=(positions==firstsep[:,None])|(positions==lastsep[:,None])
    c=am&~r&~cls&~sep
    assert torch.equal((r.int()+c.int()+cls.int()+sep.int()),am.int())
    assert bool((r.sum(1)>0).all() and (c.sum(1)>0).all())
    return dict(response=r,context=c,cls=cls,separators=sep)

def perturb(enc):
    mm=masks(enc);conds={};ks=[]
    for family in ['mask','shuffle']:
        for loc in ['context','response']:
            out=old.subset_enc(enc,slice(None));out={k:v.clone() if isinstance(v,torch.Tensor) else v.copy() for k,v in out.items()}
            for i in range(len(out['input_ids'])):
                ix=torch.where(mm[loc][i])[0].numpy();rng=np.random.default_rng(811170+i)
                if family=='mask':
                    k=min(int(np.ceil(.2*mm['context'][i].sum().item())),int(np.ceil(.2*mm['response'][i].sum().item())))
                    chosen=rng.choice(ix,k,replace=False);out['input_ids'][i,chosen]=103
                    if loc=='context':ks.append(k)
                else:
                    perm=rng.permutation(ix)
                    out['input_ids'][i,ix]=enc['input_ids'][i,perm]
            assert torch.equal(out['attention_mask'],enc['attention_mask'])
            changed=out['input_ids']!=enc['input_ids']
            assert not bool((changed&~mm[loc]).any())
            if family=='shuffle':
                for i in range(len(out['input_ids'])):
                    assert torch.equal(out['input_ids'][i,mm[loc][i]].sort().values,enc['input_ids'][i,mm[loc][i]].sort().values)
            conds[f'{family}_{loc}']=out
    assert torch.equal((conds['mask_context']['input_ids']!=enc['input_ids']).sum(1),(conds['mask_response']['input_ids']!=enc['input_ids']).sum(1))
    return conds,dict(mask_k_min=min(ks),mask_k_max=max(ks),mask_k_mean=float(np.mean(ks)),context_tokens_mean=float(mm['context'].sum(1).float().mean()),response_tokens_mean=float(mm['response'].sum(1).float().mean()),checks='same attention masks, equal MASK counts, untouched non-target positions, permutation token multisets')

def quartets(enc,groups):
    mm=masks(enc);seen=set();buckets={};pairs=[]
    for i,g in enumerate(groups):
        if int(g) in seen:continue
        seen.add(int(g));buckets.setdefault(int(mm['response'][i].sum()),[]).append(i)
    for length,ix in sorted(buckets.items()):
        ix=np.random.default_rng(210721+length).permutation(ix)
        pairs.extend((int(ix[j]),int(ix[j+1])) for j in range(0,len(ix)-1,2))
    def form(context_index,response_index):
        out={k:[] for k in ['input_ids','attention_mask','response_mask']}
        for ci,ri in zip(context_index,response_index):
            r=enc['input_ids'][ri,mm['response'][ri]].tolist();c=enc['input_ids'][ci,mm['context'][ci]].tolist()
            assert len(r)==int(mm['response'][ci].sum())
            seq=[101]+r+[102]+c+[102];assert len(seq)<=256
            out['input_ids'].append(seq+[0]*(256-len(seq)));out['attention_mask'].append([1]*len(seq)+[0]*(256-len(seq)))
            out['response_mask'].append([False]+[True]*len(r)+[False]*(255-len(r)))
        return {k:torch.tensor(v) for k,v in out.items()}
    left=[x[0] for x in pairs];right=[x[1] for x in pairs]
    # A=(C1,R1),(C1,R2); B=(C2,R1),(C2,R2).
    a=form(left+left,left+right);b=form(right+right,left+right)
    used=np.array([groups[x] for pair in pairs for x in pair]);assert len(np.unique(used))==2*len(pairs)
    assert torch.equal(a['response_mask'],b['response_mask'])
    assert torch.equal(a['input_ids'][a['response_mask']],b['input_ids'][b['response_mask']])
    return a,b,dict(n_quartets=len(pairs),source_groups=len(used),row_pairs=pairs,checks='disjoint source groups and equal response lengths; four-cell context tokens preserved')

@torch.inference_mode()
def capture(model,enc,rich=False,batch=16):
    cache={};ms=[];error=0.;model.eval();part_masks=masks(enc)
    for beg in range(0,len(enc['input_ids']),batch):
        sl=slice(beg,beg+batch);handles=[];qkv={}
        for layer in range(6):
            def hook(mod,args,layer=layer):cache.setdefault(f'heads_{layer}',[]).append(args[0][:,0].float().cpu())
            handles.append(model.distilbert.transformer.layer[layer].attention.out_lin.register_forward_pre_hook(hook))
        att=model.distilbert.transformer.layer[5].attention
        for name in ['q','k','v']:
            def hook(mod,args,out,name=name):qkv[name]=out
            handles.append(getattr(att,f'{name}_lin').register_forward_hook(hook))
        def final_hook(mod,args):
            nonlocal error
            n=qkv['q'].shape[0]
            q=qkv['q'][:,0].view(n,12,64)
            k=qkv['k'].view(n,256,12,64).transpose(1,2)
            v=qkv['v'].view(n,256,12,64).transpose(1,2)
            score=torch.einsum('bhd,bhtd->bht',q/8,k)
            score=score.masked_fill(~enc['attention_mask'][sl].to(DEVICE).bool()[:,None,:],torch.finfo(score.dtype).min)
            p=score.softmax(-1)
            z=torch.einsum('bht,bhtd->bhd',p,v)
            error=max(error,float((z.reshape(n,768)-args[0][:,0]).abs().max()))
            total=0
            for name,mask in part_masks.items():
                a=torch.einsum('bht,bhtd->bhd',p*mask[sl].to(DEVICE)[:,None,:],v)
                total=total+a
                cache.setdefault('part_'+name,[]).append(a.cpu())
            error=max(error,float((z-total).abs().max()))
            if rich:
                cache.setdefault('pattern',[]).append(p.cpu());cache.setdefault('value',[]).append(v.cpu())
        handles.append(att.out_lin.register_forward_pre_hook(final_hook))
        try:
            out=model(**batch_inputs(enc,sl));ms.append((out.logits[:,1]-out.logits[:,0]).cpu().numpy())
        finally:
            for x in handles:x.remove()
    assert error<1e-5,('reconstruct',error)
    out={k:torch.cat(v) for k,v in cache.items()};out['margin']=np.concatenate(ms)
    out['reconstruct_error']=np.array(error)
    return out

def subcache(c,ix):
    return {k:(v[ix] if k!='reconstruct_error' else v) for k,v in c.items()}

def stat(delta,ef,er,groups):
    delta=np.asarray(delta,dtype=float);ef=np.asarray(ef,dtype=float);er=np.asarray(er,dtype=float)
    terms=.5*((delta-ef)**2+(delta-er)**2);den=delta**2
    unique=np.unique(groups);idx=[np.flatnonzero(groups==g) for g in unique]
    ds=np.array([den[j].sum() for j in idx]);es=np.array([terms[j].sum() for j in idx])
    draw=np.random.default_rng(41281).integers(len(idx),size=(5000,len(idx)))
    boot=1-es[draw].sum(1)/np.maximum(ds[draw].sum(1),1e-20)
    result=dict(F=float(1-terms.mean()/max(den.mean(),1e-20)),ci95=np.quantile(boot,[.025,.975]).tolist(),ci99=np.quantile(boot,[.005,.995]).tolist(),rms_delta=float(np.sqrt(den.mean())),n_pairs=len(delta),n_groups=len(unique),forward_F=float(1-np.mean((delta-ef)**2)/max(den.mean(),1e-20)),reverse_F=float(1-np.mean((delta-er)**2)/max(den.mean(),1e-20)))
    return result,boot

def contrast(boot_a,boot_b,point_a,point_b):
    x=boot_a-boot_b
    return dict(difference=point_a-point_b,ci95=np.quantile(x,[.025,.975]).tolist(),ci99=np.quantile(x,[.005,.995]).tolist())

def effects(model,A,B,ca,cb,selection):
    if not selection:return np.zeros(len(ca['margin'])),np.zeros(len(ca['margin']))
    return old.pair_patch(model,A,B,ca,cb,'heads',selection)

def source_effect(model,A,B,ca,cb,heads,loc):
    va=ca['heads_5'].view(-1,12,64);vb=cb['heads_5'].view(-1,12,64)
    if loc=='all':
        ap=sum(ca['part_'+k] for k in ['response','context','cls','separators'])
        bp=sum(cb['part_'+k] for k in ['response','context','cls','separators'])
    else:ap=ca['part_'+loc];bp=cb['part_'+loc]
    f=old.patched(model,B,{'heads_5':(vb-bp+ap).reshape(-1,768)},'heads',{'5':heads})-cb['margin']
    r=ca['margin']-old.patched(model,A,{'heads_5':(va-ap+bp).reshape(-1,768)},'heads',{'5':heads})
    return f,r

def hybrid_effect(model,A,B,ca,cb,heads,what):
    assert torch.equal(A['attention_mask'],B['attention_mask'])
    if what=='pattern': fp,fv=ca['pattern'],cb['value'];rp,rv=cb['pattern'],ca['value']
    elif what=='value':fp,fv=cb['pattern'],ca['value'];rp,rv=ca['pattern'],cb['value']
    elif what=='both':fp,fv=ca['pattern'],ca['value'];rp,rv=cb['pattern'],cb['value']
    else:raise ValueError(what)
    fz=torch.einsum('bht,bhtd->bhd',fp,fv).reshape(-1,768)
    rz=torch.einsum('bht,bhtd->bhd',rp,rv).reshape(-1,768)
    f=old.patched(model,B,{'heads_5':fz},'heads',{'5':heads})-cb['margin']
    r=ca['margin']-old.patched(model,A,{'heads_5':rz},'heads',{'5':heads})
    return f,r

def main():
    start();data=torch.load(BASE/'mechanistic_v2/data/prepared.pt',weights_only=False)['confirmation']
    meta=json.loads((BASE/'mechanistic_v2/data/meta.json').read_text())['confirmation']
    g=np.array([x['group'] for x in meta]);n=len(data['original']['input_ids']);g0=g[:n]
    condition,audit=perturb(data['original'])
    equal=torch.all(data['A']['attention_mask']==data['B']['attention_mask'],dim=1).numpy();eq=np.flatnonzero(equal)
    audit.update(n_original=n,n_groups=len(np.unique(g0)),equal_mask_original_pairs=len(eq),equal_mask_original_groups=len(np.unique(g[eq])))
    qa,qb,qaudit=quartets(data['original'],g0);audit['quartets']=qaudit
    save_json(ROOT/'results/data_audit.json',audit);log('data_ready',n_original=n,equal_mask_original_pairs=len(eq),n_quartets=qaudit['n_quartets'])
    all_results={}
    for seed in CFG['seeds']:
        dest=ROOT/f'results/seed_{seed}.json'
        if dest.exists():all_results[str(seed)]=json.loads(dest.read_text());continue
        start();t=time.time();model=model_at(BASE/f'checkpoints/response_context_{seed}',seed)
        disc=json.loads((BASE/f'mechanistic_v2/results/discovery_{seed}.json').read_text())['heads']
        selected=disc['selection'];last={'5':selected['5']};randoms=disc['random_sets']
        co=capture(model,data['original'],rich=True)
        ca={k:(torch.cat([v,v]) if isinstance(v,torch.Tensor) else np.concatenate([v,v])) for k,v in co.items() if k not in ['reconstruct_error','pattern','value']}
        cb=capture(model,data['B']);delta=ca['margin']-cb['margin'];baseline_sd=float(co['margin'].std())
        out=dict(seed=seed,selected=selected,baseline_margin_sd=baseline_sd,checks=dict(original_reconstruction=float(co['reconstruct_error']),donor_reconstruction=float(cb['reconstruct_error'])),E1={},E2_sources={},E2_hybrids={},E3={},E4={})
        arrays=dict(groups=g,original_groups=g0,original_delta=delta)
        configs={'all_six':selected,'last_only':last,'nonfinal_only':{l:hs for l,hs in selected.items() if l!='5'}}
        for l,hs in selected.items():
            if l!='5':configs['layer_'+str(int(l)+1)]={l:hs}
        for h in selected['5']:configs[f'last_without_head_{h+1}']={'5':[x for x in selected['5'] if x!=h]}
        boots={};efs={}
        for name,sel in configs.items():
            ef,er=effects(model,data['A'],data['B'],ca,cb,sel);st,bo=stat(delta,ef,er,g)
            out['E1'][name]=st;boots[name]=bo;efs[name]=(ef,er)
            arrays[f'E1_{name}_f']=ef;arrays[f'E1_{name}_r']=er
        out['E1']['last_minus_full']=contrast(boots['last_only'],boots['all_six'],out['E1']['last_only']['F'],out['E1']['all_six']['F'])
        # Algebraic source-position contributions, not semantic-origin mediation.
        for loc in ['response','context','cls','separators','all']:
            ef,er=source_effect(model,data['A'],data['B'],ca,cb,selected['5'],loc);st,bo=stat(delta,ef,er,g)
            if loc!='all':
                rf=[];rr=[]
                for sel in randoms:
                    f,r=source_effect(model,data['A'],data['B'],ca,cb,sel['5'],loc);rf.append(f);rr.append(r)
                bs=[];fs=[]
                for f,r in zip(rf,rr):
                    ss,bb=stat(delta,f,r,g);bs.append(bb);fs.append(ss['F'])
                st.update(random_mean_F=float(np.mean(fs)),advantage=contrast(bo,np.mean(bs,axis=0),st['F'],float(np.mean(fs))))
                arrays[f'source_{loc}_random_f']=np.array(rf);arrays[f'source_{loc}_random_r']=np.array(rr)
            else:out['checks']['all_source_equals_last']=max(float(np.max(np.abs(ef-efs['last_only'][0]))),float(np.max(np.abs(er-efs['last_only'][1]))))
            out['E2_sources'][loc]=st;arrays[f'source_{loc}_f']=ef;arrays[f'source_{loc}_r']=er
        aa=old.subset_enc(data['original'],slice(0,12));cc=subcache(co,slice(0,12))
        sf,sr=source_effect(model,aa,aa,cc,cc,selected['5'],'context')
        out['checks']['self_source']=max(float(abs(sf).max()),float(abs(sr).max()))
        sh=old.patched(model,aa,cc,'heads',last)
        out['checks']['self_head']=float(abs(sh-cc['margin']).max())
        for what in ['pattern','value','both']:
            hf,hr=hybrid_effect(model,aa,aa,cc,cc,selected['5'],what)
            out['checks']['self_hybrid_'+what]=max(float(abs(hf).max()),float(abs(hr).max()))
        log('original_experiments_done',seed=seed,last_F=out['E1']['last_only']['F'])
        # Original donor subset with exactly matching valid-token masks.
        ae=old.subset_enc(data['A'],eq);be=old.subset_enc(data['B'],eq)
        cae=subcache(co,eq%n);cbe=capture(model,be,rich=True)
        run_hybrid(model,ae,be,cae,cbe,g[eq],selected['5'],'equal_mask_donors',baseline_sd,out,arrays)
        del cae,cbe;gc.collect()
        for family in ['mask','shuffle']:
            context_cache=capture(model,condition[family+'_context'],rich=True)
            response_cache=capture(model,condition[family+'_response'])
            dc=co['margin']-context_cache['margin'];dr=co['margin']-response_cache['margin']
            arrays[family+'_delta_context']=dc;arrays[family+'_delta_response']=dr
            rec=dict(signal=float(np.sqrt(np.mean(dc**2))/baseline_sd),response_signal=float(np.sqrt(np.mean(dr**2))/baseline_sd),rms_response_delta=float(np.sqrt(np.mean(dr**2))))
            for name,sel in [('all_six',selected),('last_only',last)]:
                ef,er=effects(model,data['original'],condition[family+'_context'],co,context_cache,sel)
                rf,rr=effects(model,data['original'],condition[family+'_response'],co,response_cache,sel)
                st,bo=stat(dc,ef,er,g0);sr,br=stat(dr,rf,rr,g0)
                st['response']=sr;st['selectivity']=st['F']-sr['F'];st['selectivity_ci95']=np.quantile(bo-br,[.025,.975]).tolist()
                bs=[];fs=[];rfs=[];rrs=[]
                for ctrl in randoms:
                    cs=ctrl if name=='all_six' else {'5':ctrl['5']}
                    a,b=effects(model,data['original'],condition[family+'_context'],co,context_cache,cs)
                    rs,rb=stat(dc,a,b,g0);bs.append(rb);fs.append(rs['F']);rfs.append(a);rrs.append(b)
                st['random_mean_F']=float(np.mean(fs));st['advantage']=contrast(bo,np.mean(bs,axis=0),st['F'],float(np.mean(fs)))
                rec[name]=st
                for key,val in [('f',ef),('r',er),('response_f',rf),('response_r',rr),('random_f',np.array(rfs)),('random_r',np.array(rrs))]:arrays[f'{family}_{name}_{key}']=val
            out['E3'][family]=rec
            run_hybrid(model,data['original'],condition[family+'_context'],co,context_cache,g0,selected['5'],family,baseline_sd,out,arrays)
            log('new_perturbation_done',seed=seed,family=family,F=rec['all_six']['F'],selectivity=rec['all_six']['selectivity'])
            del context_cache,response_cache;gc.collect()
        # Reply dependence of context effects, not a semantic appropriateness judgment.
        qca=capture(model,qa);qcb=capture(model,qb);qn=qaudit['n_quartets'];qg=np.arange(qn)
        qdelta=qca['margin']-qcb['margin'];inter=qdelta[:qn]-qdelta[qn:]
        qsd=float(np.std(np.concatenate([qca['margin'],qcb['margin']])))
        out['E4'].update(n_quartets=qn,signal=float(np.sqrt(np.mean(inter**2))/max(qsd,1e-20)),interaction_rms=float(np.sqrt(np.mean(inter**2))),context_delta_rms=float(np.sqrt(np.mean(qdelta**2))),interaction_over_context_rms=float(np.sqrt(np.mean(inter**2))/max(np.sqrt(np.mean(qdelta**2)),1e-20)))
        arrays['E4_interaction']=inter;arrays['E4_groups']=qg
        for name,sel in [('all_six',selected),('last_only',last)]:
            f,r=effects(model,qa,qb,qca,qcb,sel);fi=f[:qn]-f[qn:];ri=r[:qn]-r[qn:]
            st,bo=stat(inter,fi,ri,qg);bs=[];fs=[];rfs=[];rrs=[]
            for ctrl in randoms:
                cs=ctrl if name=='all_six' else {'5':ctrl['5']}
                cf,cr=effects(model,qa,qb,qca,qcb,cs);cf=cf[:qn]-cf[qn:];cr=cr[:qn]-cr[qn:]
                rs,rb=stat(inter,cf,cr,qg);bs.append(rb);fs.append(rs['F']);rfs.append(cf);rrs.append(cr)
            st['random_mean_F']=float(np.mean(fs));st['advantage']=contrast(bo,np.mean(bs,axis=0),st['F'],float(np.mean(fs)))
            out['E4'][name]=st
            arrays[f'E4_{name}_f']=fi;arrays[f'E4_{name}_r']=ri;arrays[f'E4_{name}_random_f']=np.array(rfs);arrays[f'E4_{name}_random_r']=np.array(rrs)
        del qca,qcb;gc.collect()
        assert max(out['checks'].values())<1e-5,out['checks']
        out['seconds']=time.time()-t
        np.savez_compressed(ROOT/f'results/effects_{seed}.npz',**arrays)
        save_json(dest,out);all_results[str(seed)]=out
        log('seed_done',seed=seed,seconds=out['seconds'],checks=out['checks'])
        del model,ca,cb,co;gc.collect();torch.cuda.empty_cache()
    save_json(ROOT/'results/decisions.json',decide(all_results))
    save_json(ROOT/'results/manifest.json',{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'protocol.json',ROOT/'run_followup.py']+list((ROOT/'results').glob('seed_*.json'))})
    log('complete',decisions=decide(all_results))

def run_hybrid(model,A,B,ca,cb,groups,heads,name,sd,out,arrays):
    d=ca['margin']-cb['margin'];record=dict(signal=float(np.sqrt(np.mean(d**2))/sd));boots={};effects_dict={}
    for what in ['pattern','value','both']:
        f,r=hybrid_effect(model,A,B,ca,cb,heads,what)
        st,b=stat(d,f,r,groups);record[what]=st;boots[what]=b;effects_dict[what]=(f,r)
        arrays[f'hybrid_{name}_{what}_f']=f;arrays[f'hybrid_{name}_{what}_r']=r
    ordinary=effects(model,A,B,ca,cb,{'5':heads})
    out['checks'][f'hybrid_full_equivalence_{name}']=max(float(np.max(np.abs(a-b))) for a,b in zip(ordinary,effects_dict['both']))
    record['pattern_minus_value']=contrast(boots['pattern'],boots['value'],record['pattern']['F'],record['value']['F'])
    interaction=[effects_dict['both'][i]-effects_dict['pattern'][i]-effects_dict['value'][i] for i in range(2)]
    record['normalized_interaction_rms']=float(np.sqrt(np.mean(np.asarray(interaction)**2))/max(np.sqrt(np.mean(d**2)),1e-20))
    out['E2_hybrids'][name]=record;arrays[f'hybrid_{name}_delta']=d;arrays[f'hybrid_{name}_groups']=groups

def decide(all_results):
    e1={};e3={};dominance={};e4={}
    for seed,r in all_results.items():
        e1[seed]=bool(r['E1']['last_only']['F']>=.5 and r['E1']['last_minus_full']['ci95'][0]>-.1)
        e3[seed]={}
        for fam in ['mask','shuffle']:
            x=r['E3'][fam]['all_six'];e3[seed][fam]=bool(r['E3'][fam]['signal']>=.1 and x['F']>=.5 and x['advantage']['difference']>=.1 and x['advantage']['ci95'][0]>0 and x['selectivity']>=.1)
        dominance[seed]={}
        for fam,h in r['E2_hybrids'].items():
            c=h['pattern_minus_value'];good=h['signal']>=.1 and h['both']['n_groups']>=100
            dominance[seed][fam]='pattern' if good and c['difference']>=.1 and c['ci99'][0]>0 and h['pattern']['F']>=.25 else 'value' if good and c['difference']<=-.1 and c['ci99'][1]<0 and h['value']['F']>=.25 else 'inconclusive_or_mixed'
        x=r['E4']['all_six'];e4[seed]=bool(r['E4']['n_quartets']>=100 and r['E4']['signal']>=.1 and x['F']>=.5 and x['advantage']['difference']>=.1 and x['advantage']['ci95'][0]>0)
    dom_status={k:sum(sum(x[fam]==k for x in dominance.values())>=2 for fam in ['equal_mask_donors','mask','shuffle'])>=2 for k in ['pattern','value']}
    e3pass=all(sum(x[fam] for x in e3.values())>=2 and all(r['E3'][fam]['all_six']['F']>0 for r in all_results.values()) for fam in ['mask','shuffle'])
    return dict(E1=dict(per_seed=e1,late_layer_concentrated=sum(e1.values())>=2 and all(r['E1']['last_only']['F']>0 for r in all_results.values())),E2=dict(per_seed=dominance,consistent_dominance=dom_status),E3=dict(per_seed=e3,robust_selectivity=e3pass),E4=dict(per_seed=e4,interaction_followup=sum(e4.values())>=2 and all(r['E4']['all_six']['F']>0 for r in all_results.values())),interpretation='Exploratory project milestones, not paper acceptance criteria or complete causal explanations')

if __name__=='__main__':main()
