from core import *

def sanity(model,data):
    A=subset_enc(data['A'],slice(0,8)); B=subset_enc(data['B'],slice(0,8))
    ca=capture(model,A,blocks=True);cb=capture(model,B,blocks=True)
    checks={}
    for kind,selection in [('heads',{2:[1,4,7]}),('units',{2:list(range(20))}),('block',{2:[]})]:
        mask=A['response_mask'] if kind=='block' else None
        p=patched(model,A,ca,kind,selection,mask)
        checks[kind+'_self']=float(np.max(np.abs(p-ca['margin'])))
    cls=torch.zeros_like(A['response_mask']);cls[:,0]=True
    checks['final_CLS_recovery']=float(np.max(np.abs(patched(model,B,ca,'block',{5:[]},cls)-ca['margin'])))
    checks['final_response_null']=float(np.max(np.abs(patched(model,B,ca,'block',{5:[]},A['response_mask'])-cb['margin'])))
    for kind,count in [('heads',12),('units',3072)]:
        layer=2; module=module_for(model,kind,layer)
        p=patched(model,B,ca,kind,{layer:list(range(count))})
        @torch.inference_mode()
        def branch_hook(mod,args,out):
            h=out.clone();src=ca[f'{kind}_{layer}'].to(DEVICE)
            h[:,0]=torch.nn.functional.linear(src,mod.weight,mod.bias);return h
        handle=module.register_forward_hook(branch_hook)
        try:
            with torch.inference_mode():
                out=model(**batch_inputs(B,slice(None)));actual=(out.logits[:,1]-out.logits[:,0]).cpu().numpy()
        finally:handle.remove()
        checks[kind+'_full_branch_equivalence']=float(np.max(np.abs(p-actual)))
    assert max(checks.values())<1e-5,checks
    return checks

def discover(model,d,seed):
    dest=ROOT/f'results/discovery_{seed}.json'
    if dest.exists():return json.loads(dest.read_text())
    check_time();start=time.time()
    ca=capture(model,d['A']);cb=capture(model,d['B']);delta=ca['margin']-cb['margin']
    head_scores=[]
    for layer in range(6):
        for head in range(12):
            ef,er=pair_patch(model,d['A'],d['B'],ca,cb,'heads',{layer:[head]})
            head_scores.append(dict(layer=layer,head=head,F=recovery(delta,ef,er)))
        log('head_scan_layer',seed=seed,layer=layer+1)
    top=sorted(head_scores,key=lambda r:r['F'],reverse=True)[:6];heads={}
    for r in top:heads.setdefault(str(r['layer']),[]).append(r['head'])
    ef,er=pair_patch(model,d['A'],d['B'],ca,cb,'heads',heads)
    head_result=dict(selection=heads,individual_scores=head_scores,joint_discovery_F=recovery(delta,ef,er),
                     random_sets=random_selections(model,ca,'heads',heads))
    log('head_selection_frozen',seed=seed,heads=heads,F=head_result['joint_discovery_F'])
    ranks=units_rank(model,d['A'],d['B'],ca,cb)
    unit_groups=[]
    for layer in range(6):
        indices=np.argsort(ranks[layer])[::-1][:20].tolist()
        ef,er=pair_patch(model,d['A'],d['B'],ca,cb,'units',{layer:indices})
        unit_groups.append(dict(layer=layer,units=indices,F=recovery(delta,ef,er)))
    best=max(unit_groups,key=lambda r:r['F']);units={str(best['layer']):best['units']}
    unit_result=dict(selection=units,all_layers=unit_groups,joint_discovery_F=best['F'],
                     random_sets=random_selections(model,ca,'units',units))
    log('unit_selection_frozen',seed=seed,layer=best['layer']+1,F=best['F'])
    ix=np.flatnonzero(d['eligible']); A=subset_enc(d['A'],ix); B=subset_enc(d['B'],ix)
    ea=capture(model,A,blocks=True);eb=capture(model,B,blocks=True);ed=ea['margin']-eb['margin']
    evidence_scores=[]
    for layer in range(5):
        ef,er=pair_patch(model,A,B,ea,eb,'block',{layer:[]},d['evidence_mask'][ix])
        evidence_scores.append(dict(layer=layer,F=recovery(ed,ef,er)))
    best_e=max(evidence_scores,key=lambda r:r['F'])
    result=dict(seed=seed,heads=head_result,units=unit_result,
                rationale=dict(layer=best_e['layer'],all_layers=evidence_scores,n_pairs=len(ix)),
                seconds=time.time()-start,selection_note='All component and layer selection uses discovery split only.')
    save_json(dest,result)
    log('discovery_frozen',seed=seed,rationale_layer=best_e['layer']+1,seconds=result['seconds'])
    return result

def confirmation(model,d,meta,selected,seed):
    dest=ROOT/f'results/confirmation_{seed}.json'
    if dest.exists():return json.loads(dest.read_text())
    check_time();start=time.time();ca=capture(model,d['A']);cb=capture(model,d['B'])
    n=len(d['original']['input_ids']);co=subset_cache(ca,slice(0,n));cr=capture(model,d['response'])
    delta=ca['margin']-cb['margin']; dr=co['margin']-cr['margin']
    groups=np.array([r['group'] for r in meta]);rep=np.array([r['rep'] for r in meta])
    sd=float(np.std(co['margin']));result=dict(seed=seed,baseline_margin_sd=sd,
        context_signal=float(np.sqrt(np.mean(delta**2))/max(sd,1e-20)),
        response_signal=float(np.sqrt(np.mean(dr**2))/max(sd,1e-20)),directions={})
    all_arrays=dict(delta=delta,groups=groups,rep=rep,original_margin=co['margin'],response_delta=dr)
    for name,kind in [('D1','heads'),('D2','units')]:
        info=selected[kind];selection=info['selection']
        ef,er=pair_patch(model,d['A'],d['B'],ca,cb,kind,selection)
        rf,rr=pair_patch(model,d['original'],d['response'],co,cr,kind,selection)
        rfs=[];rrs=[]
        for draw,s in enumerate(info['random_sets']):
            f,r=pair_patch(model,d['A'],d['B'],ca,cb,kind,s);rfs.append(f);rrs.append(r)
            if draw%5==4:log('random_controls',seed=seed,direction=name,complete=draw+1)
        rfs=np.array(rfs);rrs=np.array(rrs)
        stats=summarize(delta,ef,er,groups,rfs,rrs)
        response_stats=summarize(dr,rf,rr,groups[:n])
        stats.update(selection=selection,response_control=response_stats,
            selectivity=stats['F']-response_stats['F'],
            donor_replicates=[recovery(delta[rep==j],ef[rep==j],er[rep==j]) for j in range(2)],
            random_sets_distinct=len({json.dumps(s,sort_keys=True) for s in info['random_sets']}))
        result['directions'][name]=stats
        all_arrays.update({f'{name}_forward':ef,f'{name}_reverse':er,f'{name}_random_forward':rfs,f'{name}_random_reverse':rrs,
                           f'{name}_response_forward':rf,f'{name}_response_reverse':rr})
        log('direction_confirmation',seed=seed,direction=name,F=stats['F'],advantage=stats['advantage'],selectivity=stats['selectivity'])
    del ca,cb,co,cr;gc.collect()
    ix=np.flatnonzero(d['eligible']);A=subset_enc(d['A'],ix);B=subset_enc(d['B'],ix)
    ca=capture(model,A,blocks=True);cb=capture(model,B,blocks=True);ed=ca['margin']-cb['margin']
    layer=selected['rationale']['layer'];selection={layer:[]}
    ef,er=pair_patch(model,A,B,ca,cb,'block',selection,d['evidence_mask'][ix])
    rfs=[];rrs=[]
    for draw in range(20):
        f,r=pair_patch(model,A,B,ca,cb,'block',selection,d['random_masks'][str(draw)][ix]);rfs.append(f);rrs.append(r)
    stats=summarize(ed,ef,er,groups[ix],np.array(rfs),np.array(rrs))
    ff,fr=pair_patch(model,A,B,ca,cb,'block',selection,A['response_mask'])
    stats.update(layer=layer,full_response_F=recovery(ed,ff,fr),
        context_signal=float(np.sqrt(np.mean(ed**2))/max(sd,1e-20)),
        donor_replicates=[recovery(ed[rep[ix]==j],ef[rep[ix]==j],er[rep[ix]==j]) for j in range(2)])
    result['directions']['D3']=stats
    all_arrays.update(D3_indices=ix,D3_forward=ef,D3_reverse=er,D3_random_forward=np.array(rfs),D3_random_reverse=np.array(rrs),D3_full_forward=ff,D3_full_reverse=fr)
    result['seconds']=time.time()-start
    np.savez_compressed(ROOT/f'results/pair_effects_{seed}.npz',**all_arrays)
    save_json(dest,result)
    log('direction_confirmation',seed=seed,direction='D3',F=stats['F'],advantage=stats['advantage'],groups=stats['n_groups'])
    return result

def decisions(results):
    decisions={}
    thresholds={'D1':.50,'D2':.25,'D3':.15}
    for name,threshold in thresholds.items():
        perseed={}
        for seed,r in results.items():
            d=r['directions'][name]
            checks=dict(signal=(d.get('context_signal',r['context_signal'])>=.10),F=d['F']>=threshold,
                        advantage=d['advantage']>=.10,advantage_ci=d['advantage_interval']['ci9833'][0]>0,
                        both_donors_positive=min(d['donor_replicates'])>0)
            if name!='D3':checks['selectivity']=d['selectivity']>=.10
            else:checks['coverage']=d['n_groups']>=50
            perseed[str(seed)]=dict(pass_all=all(checks.values()),checks={k:bool(v) for k,v in checks.items()})
        passing=sum(v['pass_all'] for v in perseed.values())
        allpositive=all(r['directions'][name]['F']>0 for r in results.values())
        inconclusive=any(not v['checks']['signal'] or not v['checks'].get('coverage',True) for v in perseed.values())
        status='continue' if passing>=2 and allpositive else 'inconclusive' if inconclusive else 'current_hypothesis_unsupported'
        decisions[name]=dict(status=status,passing_seeds=passing,all_positive=allpositive,per_seed=perseed)
    save_json(ROOT/'results/decisions.json',decisions)
    return decisions

def main():
    check_time();data,meta=prepare();all_results={};all_checks={}
    # Freeze all three seeds' selections before any new confirmation interventions.
    selected={}
    for seed in CFG['seeds']:
        model=model_at(BASE/f'checkpoints/response_context_{seed}',seed)
        all_checks[str(seed)]=sanity(model,data['discovery']);log('sanity_passed',seed=seed,checks=all_checks[str(seed)])
        selected[seed]=discover(model,data['discovery'],seed)
        del model;gc.collect();torch.cuda.empty_cache()
    save_json(ROOT/'results/implementation_checks.json',all_checks)
    for seed in CFG['seeds']:
        model=model_at(BASE/f'checkpoints/response_context_{seed}',seed)
        all_results[seed]=confirmation(model,data['confirmation'],meta['confirmation'],selected[seed],seed)
        del model;gc.collect();torch.cuda.empty_cache()
    ds=decisions(all_results)
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list(ROOT.glob('*.py'))+[ROOT/'protocol.json',ROOT/'data/prepared.pt']}
    save_json(ROOT/'results/manifest.json',manifest)
    log('experiment_complete',decisions=ds)

if __name__=='__main__':main()
