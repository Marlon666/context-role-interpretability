import gc, time
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from common import *

CONDITIONS=['compatible','role_or_fact_conflict','meaning_preserving_paraphrase','unrelated_context']

def read_cases():
    rows=[json.loads(s) for s in (ROOT/'data/synthetic_cases.jsonl').read_text(encoding='utf-8').splitlines()]
    df=pd.DataFrame(rows)
    assert df.groupby('family').split.nunique().max()==1
    main=df[df.intended_compatibility.notna()]
    assert main.groupby('response_post').intended_compatibility.mean().eq(.5).all()
    assert main.groupby('seeker_post').intended_compatibility.mean().eq(.5).all()
    assert df.groupby('group').response_post.nunique().max()==1
    return df

def auc_ci(y,p,families,draws=2000):
    y=np.asarray(y); p=np.asarray(p); families=np.asarray(families)
    groups=np.unique(families); rng=np.random.default_rng(20261023)
    ix={g:np.flatnonzero(families==g) for g in groups}
    vals=[]
    for _ in range(draws):
        sub=np.concatenate([ix[g] for g in rng.choice(groups,len(groups),replace=True)])
        vals.append(roc_auc_score(y[sub],p[sub]))
    return dict(auc=float(roc_auc_score(y,p)),ci95=np.quantile(vals,[.025,.975]).tolist(),n_families=len(groups))

def lexical(df):
    dest=ROOT/'results/synthetic_lexical.json'
    if dest.exists(): return json.loads(dest.read_text())
    df=df[df.intended_compatibility.notna()].reset_index(drop=True)
    tr=(df.split=='train').to_numpy(); va=(df.split=='val').to_numpy(); te=(df.split=='test').to_numpy()
    y=df.intended_compatibility.astype(int).to_numpy()
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True)
    vec.fit(pd.concat([df.loc[tr,'response_post'],df.loc[tr,'seeker_post']]))
    r=vec.transform(df.response_post); c=vec.transform(df.seeker_post)
    # Matched vocabulary lets the interaction control capture lexical agreement.
    features={'response_only':r,'context_only':c,'lexical_pair':hstack([r,c]).tocsr(),
              'lexical_interaction':hstack([r,c,r.multiply(c),abs(r-c)]).tocsr()}
    results={}; predictions={}
    for name,x in features.items():
        best=None
        for strength in P['probes']['C_grid']:
            clf=LogisticRegression(C=strength,max_iter=1500).fit(x[tr],y[tr])
            score=roc_auc_score(y[va],clf.decision_function(x[va]))
            if best is None or score>best[0]: best=(score,strength,clf)
        p=best[2].decision_function(x[te]); predictions[name]=p
        results[name]=dict(C=best[1],val_auc=float(best[0]),test=auc_ci(y[te],p,df.loc[te,'family']))
    np.savez_compressed(ROOT/'cache/synthetic_lexical_predictions.npz',**predictions)
    save_json(dest,results); log('synthetic_lexical_complete',results=results)
    return results

def probe_one(df,tag,path,seed=17):
    dest=ROOT/f'results/probes_{tag}.json'
    if dest.exists(): return json.loads(dest.read_text())
    check_time()
    main=df[df.intended_compatibility.notna()].reset_index(drop=True)
    cache=ROOT/f'cache/representations_{tag}.npz'
    if cache.exists():
        arrays=np.load(cache); rep=arrays['rep']; margin=arrays['margin']
    else:
        model=model_at(path,seed); margin,rep=predict(model,encode(main.to_dict('records')),representations=True)
        np.savez_compressed(cache,rep=rep,margin=margin)
        del model; gc.collect(); torch.cuda.empty_cache()
    y=main.intended_compatibility.astype(int).to_numpy()
    tr=(main.split=='train').to_numpy(); va=(main.split=='val').to_numpy(); te=(main.split=='test').to_numpy()
    # Complete grid is retained; primary choice is made WITHOUT test predictions.
    candidates=[]; fitted={}
    for layer in range(7):
        for site_i,site in enumerate(['CLS','mean_response_tokens']):
            x=rep[:,layer,site_i]; best=None
            for strength in P['probes']['C_grid']:
                clf=make_pipeline(StandardScaler(),LogisticRegression(C=strength,max_iter=2000,random_state=17))
                clf.fit(x[tr],y[tr]); score=roc_auc_score(y[va],clf.decision_function(x[va]))
                if best is None or score>best[0]: best=(score,strength,clf)
            key=f'{layer}_{site}'
            fitted[key]=best[2]
            candidates.append(dict(key=key,layer=layer,site=site,site_i=site_i,C=best[1],val_auc=float(best[0])))
    chosen=max(candidates,key=lambda c:c['val_auc'])
    save_json(ROOT/f'results/probe_selection_{tag}.json',chosen)
    for candidate in candidates:
        p=fitted[candidate['key']].decision_function(rep[te,candidate['layer'],candidate['site_i']])
        candidate['test_auc']=float(roc_auc_score(y[te],p))
    x=rep[:,chosen['layer'],chosen['site_i']]
    pred=fitted[chosen['key']].decision_function(x[te])
    shuffled=make_pipeline(StandardScaler(),LogisticRegression(C=chosen['C'],max_iter=2000,random_state=999))
    shuffled.fit(x[tr],np.random.default_rng(999).permutation(y[tr]))
    shuffle_pred=shuffled.decision_function(x[te])
    lex=np.load(ROOT/'cache/synthetic_lexical_predictions.npz')
    strongest=max(lex.files,key=lambda k:roc_auc_score(y[te],lex[k]))
    # Difference uses the same cluster bootstrap draws for paired uncertainty.
    fam=main.loc[te,'family'].to_numpy(); groups=np.unique(fam); rng=np.random.default_rng(20261023)
    iy={g:np.flatnonzero(fam==g) for g in groups}; diffs=[]
    for _ in range(2000):
        ix=np.concatenate([iy[g] for g in rng.choice(groups,len(groups),replace=True)])
        diffs.append(roc_auc_score(y[te][ix],pred[ix])-roc_auc_score(y[te][ix],lex[strongest][ix]))
    probe_test=auc_ci(y[te],pred,fam)
    lex_auc=float(roc_auc_score(y[te],lex[strongest]))
    details=pd.DataFrame(dict(case_id=main.loc[te,'case_id'],family=fam,y=y[te],probe_score=pred,
                              classifier_margin=margin[te],shuffled_score=shuffle_pred))
    details.to_csv(ROOT/f'results/probe_predictions_{tag}.csv',index=False)
    results=dict(tag=tag,selected=chosen,test=probe_test,strongest_lexical=strongest,
        lexical_test_auc=lex_auc,advantage=float(probe_test['auc']-lex_auc),
        advantage_ci95=np.quantile(diffs,[.025,.975]).tolist(),
        shuffled_test=auc_ci(y[te],shuffle_pred,fam),all_sites=candidates,
        screen_pass=bool(probe_test['auc']>=.75 and probe_test['auc']>=lex_auc+.10),
        note='Probe has additional compatibility supervision; decoding does not establish use by original classifier.')
    if tag!='pretrained':
        results['classifier_compatibility_auc']=auc_ci(y[te],margin[te],fam)
        results['by_kind']={kind:dict(probe_auc=float(roc_auc_score(y[te][main.loc[te,'kind']==kind],pred[main.loc[te,'kind']==kind])),
            classifier_auc=float(roc_auc_score(y[te][main.loc[te,'kind']==kind],margin[te][main.loc[te,'kind']==kind]))) for kind in main.kind.unique()}
    save_json(dest,results); log('probe_complete',tag=tag,selected=chosen,test=probe_test,advantage=results['advantage'])
    return results

@torch.inference_mode()
def patch_set(model,by_condition,layers,sites,batch_size=24):
    """Exact post-block activation transplantation with fixed response positions."""
    n=len(by_condition['compatible']['input_ids']); arrays={}
    for start in range(0,n,batch_size):
        sl=slice(start,start+batch_size)
        outs={c:model(**batch_inputs(enc,sl),output_hidden_states=True) for c,enc in by_condition.items()}
        rm=by_condition['compatible']['response_mask'][sl].to(DEVICE)
        for c,enc in by_condition.items():
            assert torch.equal(enc['response_mask'][sl],by_condition['compatible']['response_mask'][sl])
            assert torch.equal(enc['input_ids'][sl][rm.cpu()],by_condition['compatible']['input_ids'][sl][rm.cpu()])
            m=(outs[c].logits[:,1]-outs[c].logits[:,0]).cpu().numpy()
            arrays.setdefault('baseline_'+c,[]).append(m)
        for layer in layers:
            for site in sites:
                mask=rm if site=='response' else torch.zeros_like(rm)
                if site=='CLS': mask[:,0]=True
                for donor,recipient,key in [
                    ('compatible','role_or_fact_conflict','forward'),
                    ('role_or_fact_conflict','compatible','reverse'),
                    ('meaning_preserving_paraphrase','role_or_fact_conflict','paraphrase'),
                    ('unrelated_context','role_or_fact_conflict','unrelated'),
                    ('role_or_fact_conflict','role_or_fact_conflict','self')]:
                    donor_state=outs[donor].hidden_states[layer]
                    def hook(module,args,output):
                        assert isinstance(output,tuple) and len(output)==1
                        h=output[0].clone(); h[mask]=donor_state[mask]
                        return (h,)
                    handle=model.distilbert.transformer.layer[layer-1].register_forward_hook(hook)
                    try:
                        o=model(**batch_inputs(by_condition[recipient],sl))
                    finally: handle.remove()
                    value=(o.logits[:,1]-o.logits[:,0]).cpu().numpy()
                    arrays.setdefault(f'{layer}_{site}_{key}',[]).append(value)
    return {k:np.concatenate(v) for k,v in arrays.items()}

def enc_by_condition(df,split):
    sub=df[df.split==split]
    groups=sub[sub.condition=='compatible'].group.tolist()
    enc={}
    for c in CONDITIONS:
        rows=sub[sub.condition==c].set_index('group').loc[groups].reset_index().to_dict('records')
        enc[c]=encode(rows)
    meta=sub[sub.condition=='compatible'].set_index('group').loc[groups].reset_index()
    return enc,meta

def patch_summary(arr,meta,layer,site):
    prefix=f'{layer}_{site}_'; c=arr['baseline_compatible']; x=arr['baseline_role_or_fact_conflict']
    forward=arr[prefix+'forward']-x; reverse=arr[prefix+'reverse']-c
    effects=dict(forward=forward,reverse=reverse,symmetric=.5*(forward-reverse),
                 versus_unrelated=arr[prefix+'forward']-arr[prefix+'unrelated'],
                 versus_paraphrase=arr[prefix+'forward']-arr[prefix+'paraphrase'],
                 unrelated=arr[prefix+'unrelated']-x,
                 self_error=arr[prefix+'self']-x)
    return {k:bootstrap(v,meta.family) for k,v in effects.items()}

def patches(df):
    selection_path=ROOT/'results/patch_selection.json'
    enc_val,meta_val=enc_by_condition(df,'val')
    # Run every discovery experiment before freezing one common response site.
    val_summaries={}; means=[]
    for seed in P['seeds']:
        path=ROOT/f'cache/patch_val_{seed}.npz'
        if not path.exists():
            check_time()
            model=model_at(ROOT/f'checkpoints/response_context_{seed}',seed)
            arr=patch_set(model,enc_val,list(range(1,7)),['response','CLS'])
            np.savez_compressed(path,**arr); del model; gc.collect(); torch.cuda.empty_cache()
        arr=np.load(path)
        val_summaries[str(seed)]={f'{l}_{s}':patch_summary(arr,meta_val,l,s) for l in range(1,7) for s in ['response','CLS']}
        means.append([val_summaries[str(seed)][f'{l}_response']['symmetric']['mean'] for l in range(1,6)])
    layer=1+int(np.argmax(np.mean(means,axis=0)))
    selection=dict(layer=layer,site='response',criterion='Largest signed mean bidirectional response-patch effect across three seeds on validation families; layers 1-5 only.',validation=val_summaries)
    if selection_path.exists(): assert json.loads(selection_path.read_text())['layer']==layer
    else: save_json(selection_path,selection)
    log('patch_primary_frozen',layer=layer)
    enc_test,meta_test=enc_by_condition(df,'test')
    results={}
    for seed in P['seeds']:
        path=ROOT/f'cache/patch_test_{seed}.npz'
        if not path.exists():
            check_time()
            model=model_at(ROOT/f'checkpoints/response_context_{seed}',seed)
            arr=patch_set(model,enc_test,sorted({layer,6}),['response','CLS'])
            np.savez_compressed(path,**arr); del model; gc.collect(); torch.cuda.empty_cache()
        arr=np.load(path)
        self_error=max(float(np.max(np.abs(arr[k]-arr['baseline_role_or_fact_conflict']))) for k in arr.files if k.endswith('_self'))
        final_response_error=float(np.max(np.abs(arr['6_response_forward']-arr['baseline_role_or_fact_conflict'])))
        final_cls_error=float(np.max(np.abs(arr['6_CLS_forward']-arr['baseline_compatible'])))
        assert max(self_error,final_response_error,final_cls_error)<1e-5, (self_error,final_response_error,final_cls_error)
        sd=float(pd.read_csv(ROOT/f'results/predictions_response_context_{seed}.csv').margin.std(ddof=0))
        primary=patch_summary(arr,meta_test,layer,'response')
        results[str(seed)]=dict(primary=primary,CLS_same_layer=patch_summary(arr,meta_test,layer,'CLS'),
            baseline_compatibility_difference=bootstrap(arr['baseline_compatible']-arr['baseline_role_or_fact_conflict'],meta_test.family),
            baseline_paraphrase_shift=bootstrap(arr['baseline_compatible']-arr['baseline_meaning_preserving_paraphrase'],meta_test.family),
            natural_test_margin_sd=sd,standardized_symmetric_effect=primary['symmetric']['mean']/sd,
            checks=dict(self_patch_max_error=self_error,final_response_max_error=final_response_error,final_CLS_recovery_max_error=final_cls_error),
            by_kind={kind:patch_summary({k:arr[k][meta_test.kind.to_numpy()==kind] for k in arr.files},meta_test[meta_test.kind==kind],layer,'response') for kind in meta_test.kind.unique()})
        values={k:arr[k] for k in arr.files}; values.update(group=meta_test.group,family=meta_test.family,kind=meta_test.kind)
        pd.DataFrame(values).to_csv(ROOT/f'results/patch_predictions_{seed}.csv',index=False)
        log('patch_confirmation_complete',seed=seed,layer=layer,primary=primary['symmetric'],checks=results[str(seed)]['checks'])
    final=dict(selection=dict(layer=layer,site='response'),seeds=results)
    save_json(ROOT/'results/patch_results.json',final)
    return final

def main():
    df=read_cases(); lexical(df)
    probe_one(df,'pretrained',None)
    for seed in P['seeds']:
        for cond in ['response_context','response_only']:
            probe_one(df,f'{cond}_{seed}',ROOT/f'checkpoints/{cond}_{seed}',seed)
    patches(df)
    log('main_diagnostics_complete')

if __name__=='__main__': main()
