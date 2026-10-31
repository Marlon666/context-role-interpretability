"""Independent CPU audit of frozen three-seed native TEST confirmation outputs."""
from datetime import datetime, timezone
from pathlib import Path
import argparse, json, traceback
import numpy as np
from verify_causal import Audit, compare, all_candidates, decode_brute, span_values

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/causal_confirmation'
CONDS=('natural_a','natural_b','query','self','context','random_103','random_211','random_307','random_401')
FIELDS=('donor_exact','recipient_exact','donor_inclusion','null_prediction','extra_or_wrong','donor_natural_match')
NAMES=('query_minus_random_margin','query_delta_margin','query_minus_natural_B_rate',
       'query_minus_random_B_rate','query_B_rate','random_B_rate','context_B_rate')


def provenance(a,seed):
    a.file(__file__);a.file(ROOT/'verify_causal.py')
    freeze=a.read(ROOT/'results/causal_dev_selection_freeze.json')
    a.equal(freeze['status'],'FROZEN_BEFORE_TEST_NEURAL_INFERENCE','pre-TEST freeze status')
    selected=a.read(ROOT/'results/repeated/selected_checkpoint_manifest.json')
    a.file(ROOT/'results/repeated/selected_checkpoint_manifest.json',freeze['selected_checkpoint_manifest_sha256'])
    a.equal(selected['status'],'ALL9_DEV_SELECTIONS_LOCKED_BEFORE_TEST','all9 lock status')
    a.equal(set(selected['selected']),{f'{arm}_s{s}' for arm in ('full','frozen_encoder','roleblind') for s in (17,29,43)},'all9 locked identities')
    for path,h in selected['source_summary_hashes'].items():a.file(path,h)
    for path,h in freeze['selection_evidence'].items():a.file(ROOT/path,h)
    p=freeze['primary_selection'];a.equal(p['native_layer'],2,'fixed layer2 selected on DEV')
    a.file(ROOT/'confirmation_protocol.json',p['confirmation_protocol_sha256'])
    prep=a.read(OUT/'preparation.json');a.file(OUT/'preparation.json',p['native_test_preparation_sha256'])
    for path,h in prep['sources'].items():a.file(ROOT/path,h)
    for name,key in [('pairs.jsonl','pairs_sha256'),('excluded_pairs.jsonl','excluded_sha256'),('overlap_sensitivity.json','overlap_sha256')]:a.file(OUT/name,prep[key])
    annotation=a.read(OUT/'independent_preparation_verification.json');a.equal(annotation['status'],'PASS','independent full annotation preparation audit passed')
    a.equal(annotation['failed_checks'],0,'annotation audit no failures')
    manifest=a.read(ROOT/'data/confirmation_test/prepared_manifest.json')
    for path,h in manifest['outputs'].items():a.file(path,h)
    arr=a.npz(ROOT/'data/confirmation_test/encoded_test.npz');pairs=a.read(OUT/'pairs.jsonl',True)
    overlap=a.read(OUT/'overlap_sensitivity.json');flags={r['doc_key'] for r in overlap['records']}
    a.equal(len(flags),37,'fixed37 event overlap flag set');a.equal(overlap['selected_without_model_outputs'],True,'overlap annotation-only rule')
    directory=OUT/f'seed_{seed}';exe=a.read(directory/'execution.json');complete=a.read(directory/'completion.json')
    a.equal(exe['seed'],seed,'requested seed identity');a.equal(exe['layers'],[0,2,6],'fixed3 execution layers')
    a.equal(exe['conditions'],list(CONDS),'fixed9 conditions');a.equal(exe['precision'],'FP32','FP32 inference')
    a.equal(exe['test_selected_on_dev'],True,'TEST selection on DEV')
    a.file(ROOT/'results/causal_dev_selection_freeze.json',exe['freeze_sha256']);a.file(OUT/'preparation.json',exe['preparation_sha256'])
    rec=selected['selected'][f'full_s{seed}'];a.equal(exe['checkpoint'],rec['checkpoint'],'exact selected full checkpoint dict')
    a.equal(exe['threshold'],rec['threshold'],'exact per-seed DEV threshold')
    a.file(exe['checkpoint']['path'],exe['checkpoint']['sha256'])
    a.equal(freeze['checkpoints_and_thresholds'][f'full_s{seed}'],dict(epoch=rec['epoch'],threshold=rec['threshold'],checkpoint_sha256=rec['checkpoint']['sha256']),'freeze checkpoint/threshold binding')
    a.check(selected['created_epoch']<=freeze['created_epoch']<exe['started_epoch']<complete['completed_epoch'],'lock-freeze-inference-completion chronology')
    a.check(prep['created_epoch']<freeze['created_epoch'],'annotation preparation predates freeze')
    a.equal(complete['pairs'],len(pairs),'all pairs completed');a.equal(complete['model_unchanged'],True,'producer asserts model parameter invariance')
    a.equal(len(pairs),1496,'fixed eligible population count')
    return prep,exe,complete,arr,pairs,np.asarray([p['doc_key'] in flags for p in pairs],bool)


def raw_check(a,seed,exe,complete,arr,pairs):
    n=len(pairs);sa=np.empty((n,3,9));sb=np.empty_like(sa);norms=np.empty_like(sa)
    flags={name:np.empty((n,3,9),bool) for name in FIELDS};both=np.empty(n,bool);predictions=[None]*n
    directory=OUT/f'seed_{seed}';paths=sorted((directory/'raw').glob('batch_*.npz'))
    a.equal([p.name for p in paths],[f'batch_{i:05d}.npz' for i in range(0,n,16)],'exact complete raw batch filenames')
    seen=[];cache={};maximum=0.
    for path in paths:
        meta=a.read(path.with_suffix('.json'));a.file(path,meta['sha256']);f=a.npz(path)
        z=f['logits'];ix=f['pair_indices'];b=len(ix);seen.extend(map(int,ix))
        start=int(path.stem.split('_')[1]);a.equal(ix.tolist(),list(range(start,min(start+16,n))),'exact raw batch indices')
        a.equal(z.shape,(3,9,b,512,4),'complete FP32 logit shape');a.equal(str(z.dtype),'float32','raw FP32 dtype');a.check(np.isfinite(z).all(),'finite raw logits')
        a.equal(meta['ids'],[pairs[int(i)]['id'] for i in ix],'raw metadata IDs')
        a.equal(f['delta_norms'].shape,(3,9,b),'whole norm shape');a.equal(f['per_token_norms'].shape,(3,9,b,8),'token norm shape')
        a.equal(f['query_delta_norms'].shape,(3,b),'query norm shape')
        na,nb=z[0,0],z[0,1]
        a.array(z[:,0],np.broadcast_to(na,z[:,0].shape),'naturalA identical layer copies',0,0)
        a.array(z[:,1],np.broadcast_to(nb,z[:,1].shape),'naturalB identical layer copies',0,0)
        comparisons=[(z[:,3],np.broadcast_to(na,z[:,3].shape),'self'),(f['replay'],na,'identity replay'),
            (f['restores'],np.broadcast_to(na,f['restores'].shape),'restore'),(z[0,2],nb,'embedding donor equivalence')]
        for actual,expected,name in comparisons:
            a.array(actual,expected,name+' all logits',1e-5,0);maximum=max(maximum,float(np.max(np.abs(actual-expected))))
        for j,index in enumerate(ix):
            i=int(index);p=pairs[i];row=p['row_a'];valid=(arr['start_valid'][row]|arr['end_valid'][row]).astype(bool)
            a.array(z[2,2,j,valid],na[j,valid],'final query legal answer/null logits unchanged',1e-5,0)
            maximum=max(maximum,float(np.max(np.abs(z[2,2,j,valid]-na[j,valid]))))
            if row not in cache:cache[row]=all_candidates(arr,row)
            zz=z[:,:,j].reshape(27,512,4);pp=decode_brute(zz,cache[row],exe['threshold'],p['capacity']);predictions[i]=pp
            sa[i]=span_values(zz,p['tokens_a']).reshape(3,9);sb[i]=span_values(zz,p['tokens_b']).reshape(3,9);norms[i]=f['delta_norms'][:,:,j]
            pa,pb=pp[0],pp[1];both[i]=pa==[p['gold_a']] and pb==[p['gold_b']]
            a.equal(pp[2],pb,'embedding decoded Counter equals B');a.equal(pp[20],pa,'final query decoded Counter equals A')
            for li in range(3):
                a.equal(pp[li*9+3],pa,'self decoded Counter equals A')
                for ci in range(9):
                    pred=pp[li*9+ci]
                    values=(pred==[p['gold_b']],pred==[p['gold_a']],p['gold_b'] in pred,not pred,bool(pred) and pred!=[p['gold_b']],pred==pb)
                    for name,value in zip(FIELDS,values):flags[name][i,li,ci]=value
            sanity=np.concatenate((f['replay'][j][None],f['restores'][:,j]),axis=0)
            for pred in decode_brute(sanity,cache[row],exe['threshold'],p['capacity']):a.equal(pred,pa,'replay/restore decoded Counter equals A')
            length=len(p['role_positions']);a.array(f['per_token_norms'][:,:,j,length:],np.zeros_like(f['per_token_norms'][:,:,j,length:]),'unused token norm padding zero',0,0)
        dn=f['delta_norms'];target=f['query_delta_norms']
        a.check(np.isfinite(dn).all() and np.all(dn>=0) and np.isfinite(target).all() and np.all(target>=0),'finite nonnegative intervention norms')
        a.array(np.linalg.norm(f['per_token_norms'].astype(float),axis=-1),dn,'token norms reconstruct entire change norm',2e-5,2e-5)
        a.array(dn[:,2],target,'recorded actual query norm equals target',2e-5,2e-5)
        for ci in (5,6,7,8):a.array(dn[:,ci],target,'random change norm equals query change norm',2e-5,2e-5)
        for ci in (0,1,3):a.array(dn[:,ci],np.zeros_like(target),'natural/self norm zero',0,0)
        a.array(dn[0,4],np.zeros(b),'embedding context control has zero change',0,0)
    a.equal(sorted(seen),list(range(n)),'all1496 raw indices exactly once')
    a.near(complete['max_sanity_logit_error'],maximum,'independent maximum raw sanity error',1e-10)
    a.derived['max_raw_sanity_error']=maximum
    return dict(score_a=sa,score_b=sb,delta_norm=norms,predictions=predictions,both_correct=both,**flags)


def population(v,pairs,mask,li):
    ix=np.flatnonzero(mask)
    if not len(ix):return None
    margin=v['score_b'][ix,li]-v['score_a'][ix,li];hit=v['donor_exact'][ix,li].astype(float)
    values=np.column_stack((margin[:,2]-margin[:,5:9].mean(1),margin[:,2]-margin[:,0],hit[:,2]-hit[:,0],
        hit[:,2]-hit[:,5:9].mean(1),hit[:,2],hit[:,5:9].mean(1),hit[:,4]))
    urls=sorted({pairs[i]['source_url'] for i in ix});index={u:i for i,u in enumerate(urls)};groups=np.asarray([index[pairs[i]['source_url']] for i in ix])
    draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)))
    multiplicity=np.zeros((2000,len(urls)),np.int32)
    np.add.at(multiplicity,(np.repeat(np.arange(2000),len(urls)),draws.reshape(-1)),1)
    # Independent observation-weight implementation instead of the producer's
    # group-sum indexing implementation. Both retain entire recipient sources.
    weights=multiplicity[:,groups].astype(float);boot=(weights@values)/weights.sum(1)[:,None]
    return dict(count=len(ix),source_urls=len(urls),means=dict(zip(NAMES,values.mean(0).tolist())),
        ci95={name:np.quantile(boot[:,i],[.025,.975]).tolist() for i,name in enumerate(NAMES)},
        conditions={name:{field:float(v[field][ix,li,ci].mean()) for field in FIELDS} for ci,name in enumerate(CONDS)},
        bootstrap_replicates=2000,bootstrap_seed=1729)


def analysis_check(a,seed,v,pairs,overlap,prep):
    directory=OUT/f'seed_{seed}';saved=a.read(directory/'summary.json');seen=set();layers=[0,2,6]
    path=directory/'per_pair_metrics.jsonl';a.file(path)
    with path.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);i=int(r['pair_index']);li=layers.index(r['layer']);ci=CONDS.index(r['condition']);key=(i,li,ci)
            a.check(key not in seen,'unique per-pair metric key');seen.add(key);p=pairs[i]
            a.equal(r['id'],p['id'],'metric ID');a.equal(r['seed'],seed,'metric seed');a.equal(r['source_url'],p['source_url'],'metric source URL')
            a.equal(r['overlap_flag'],bool(overlap[i]),'fixed source overlap flag');a.equal(r['both_correct'],bool(v['both_correct'][i]),'natural-both-correct conditioning')
            a.near(r['score_a'],v['score_a'][i,li,ci],'independent spanA score');a.near(r['score_b'],v['score_b'][i,li,ci],'independent spanB score')
            a.near(r['margin'],v['score_b'][i,li,ci]-v['score_a'][i,li,ci],'independent B-minus-A margin')
            a.equal(r['prediction'],v['predictions'][i][li*9+ci],'independent exhaustive decoded prediction')
            for field in FIELDS:a.equal(r[field],bool(v[field][i,li,ci]),'independent '+field)
            a.near(r['delta_norm'],v['delta_norm'][i,li,ci],'raw norm metric binding')
    a.equal(len(seen),len(pairs)*3*9,'all pair-layer-condition metrics present once')
    summary=[]
    for li,layer in enumerate(layers):
        item=dict(layer=layer,all_eligible=population(v,pairs,np.ones(len(pairs),bool),li),both_correct=population(v,pairs,v['both_correct'],li),
            overlap_excluded_all=population(v,pairs,~overlap,li),overlap_excluded_both=population(v,pairs,~overlap&v['both_correct'],li))
        compare(a,saved['layers'][li],item,'layer'+str(layer)+'/all metrics and independent URL bootstrap');summary.append(item)
    full,correct=summary[1]['all_eligible'],summary[1]['both_correct']
    gates=dict(all_primary_ci_positive=full['ci95']['query_minus_random_margin'][0]>0,
        sufficient_both_count=correct is not None and correct['count']>=100,sufficient_both_sources=correct is not None and correct['source_urls']>=50,
        actual_B_gain=correct is not None and correct['means']['query_minus_natural_B_rate']>=.10,
        actual_B_random_gap=correct is not None and correct['means']['query_minus_random_B_rate']>=.05,
        actual_B_random_ci_positive=correct is not None and correct['ci95']['query_minus_random_B_rate'][0]>0)
    a.equal(saved['gates'],gates,'all prespecified native gates independently recomputed')
    a.equal(saved['native_claim_passed'],all(gates.values()),'per-seed native conjunction')
    a.equal(saved['seed'],seed,'summary seed');a.equal(saved['frozen_layer'],2,'summary fixed layer')
    a.equal(saved['selection_on_test'],False,'no TEST reselection');a.equal(saved['coverage'],prep['coverage'],'summary exact preparation coverage')
    a.derived.update(native_gates=gates,native_claim_passed=all(gates.values()),layers=summary,
        both_correct_fraction=float(v['both_correct'].mean()),overlap_excluded_count=int((~overlap).sum()))


def one(seed):
    a=Audit()
    try:
        prep,exe,complete,arr,pairs,overlap=provenance(a,seed);v=raw_check(a,seed,exe,complete,arr,pairs)
        analysis_check(a,seed,v,pairs,overlap,prep)
    except Exception as exc:a.check(False,'audit exception',dict(error=str(exc),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.file(path,h)
    result=dict(status='FAIL' if a.failed else 'PASS',seed=seed,checks=a.checks,failed_checks=a.failed,failures=a.failures,
        derived=a.derived,input_sha256=a.hashes,timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent full saved TEST native raw audit: freeze/checkpoint/DEV threshold binding, all indices/IDs, endpoints/replay/self/restore, saved whole/token norms, brute-force full-span decoder, every condition outcome/margin, all URL-bootstrap populations and prespecified native gates.',
        runtime=dict(device='CPU',production_modules_imported=False,transformer_forward=False,GPU_used=False),
        limitations=['No TEST encoder replay; saved norm consistency and reviewed unchanged runtime implementation are checked. Independent16-example DEV native replay separately established exact actual hidden-state and raw-logit agreement.',
            'Model parameter invariance is a runtime assertion plus checkpoint hash binding, not an independent TEST parameter trajectory replay.',
            'Native mechanism gates alone do not include full-task competence or cross-story transfer; overall project assessment must combine separate audits.',
            'Bootstrap uncertainty is over recipient sources conditional on each trained model; three fixed seeds do not characterize all training randomness.'])
    path=OUT/f'seed_{seed}/independent_verification.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf-8')
    print(json.dumps(dict(seed=seed,status=result['status'],checks=a.checks,failed=a.failed,failures=a.failures[:2],native=result['derived'].get('native_claim_passed')),ensure_ascii=False),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(17,29,43));args=parser.parse_args()
    seeds=[args.seed] if args.seed is not None else [17,29,43]
    for seed in seeds:
        if not (OUT/f'seed_{seed}/summary.json').exists():raise RuntimeError(f'Seed{seed} raw analysis not complete; wait for root notification')
    results={str(seed):one(seed) for seed in seeds}
    if args.seed is None:
        audits_pass=all(r['status']=='PASS' for r in results.values())
        conjunction=audits_pass and all(r['derived'].get('native_claim_passed',False) for r in results.values())
        out=dict(status='PASS' if audits_pass else 'FAIL',scope='Three separately audited fixed-seed native TEST results; conjunction only, no pooling across seeds.',
            all_three_native_confirmed=conjunction,seed_results={s:dict(audit_status=r['status'],checks=r['checks'],failed_checks=r['failed_checks'],native_claim_passed=r['derived'].get('native_claim_passed'),gates=r['derived'].get('native_gates')) for s,r in results.items()},
            total_checks=sum(r['checks'] for r in results.values()),timestamp_utc=datetime.now(timezone.utc).isoformat(),
            not_overall_project_decision='Full-task competence gates and cross-story claims are separate; this artifact does not claim their success.')
        (OUT/'independent_verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(out,ensure_ascii=False),flush=True)
    return 0 if all(r['status']=='PASS' for r in results.values()) else 1


if __name__=='__main__':raise SystemExit(main())
