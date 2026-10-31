"""Independent donor-content-control raw audit; no production imports or model."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,traceback
from pathlib import Path
import numpy as np
from verify_causal import Audit,compare,sha,all_candidates,decode_brute,span_values
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/lexical_control_dev'
MODES=('N','P','R')
CONDS=('natural_a','natural_b','same_role','cross_role','self','random_103','random_211','random_307','random_401')
def ctr(x):return Counter(map(tuple,x))
def seed_for(*x):return int.from_bytes(hashlib.sha256('|'.join(map(str,x)).encode()).digest()[:8],'little')


def run(a):
    a.file(__file__);a.file(ROOT/'verify_causal.py');prep=a.read(OUT/'preparation.json');execution=a.read(OUT/'execution.json');complete=a.read(OUT/'completion.json');review=a.read(OUT/'independent_code_review.json');a.equal(review['status'],'NO_BLOCKING_CODE_ISSUE','pre-execution review')
    for p,h in prep['sources'].items():a.file(ROOT/p,h)
    a.file(OUT/'preparation.json',execution['preparation_sha256']);a.file(OUT/'pairs.jsonl',prep['pairs_sha256']);a.file(execution['checkpoint']['path'],execution['checkpoint']['sha256']);a.equal(execution['checkpoint'],prep['checkpoint'],'same fixed model');a.equal(execution['conditions'],list(CONDS),'nine fixed conditions');a.equal(execution['modes'],list(MODES),'three fixed masks');a.equal((execution['layer'],execution['seed'],execution['threshold']),(2,17,0),'fixed layer seed threshold');a.check(not execution['test_inference'] and not complete['test_inference'],'DEV-only');a.check(prep['created_epoch']<execution['started_epoch']<complete['completed_epoch'],'preparation precedes new forwards');a.equal(execution['model_state_before'],complete['model_state_after'],'recorded weights unchanged');a.equal(execution['model_state_before'],prep['checkpoint']['state_hash'],'selected parameter identity');a.check(complete['all_modes_completed'],'all modes completed')
    pairs=a.read(OUT/'pairs.jsonl',True);oldpairs=a.read(ROOT/'results/cross_story_dev/pairs.jsonl',True);a.equal(pairs,[dict(p,original_pair_index=i) for i,p in enumerate(oldpairs) if p['stratum']=='opposite_order'],'exact original opposite population');base=a.read(ROOT/'data/prepared_manifest.json')
    for p,h in base['output_hashes'].items():
        if '_train.' in p or '_dev.' in p:a.file(p,h)
    dev=a.npz(ROOT/'data/encoded_dev.npz');path=ROOT/'data/encoded_train.npz';a.file(path)
    with np.load(path,allow_pickle=False) as f:ids=f['input_ids'];original_mask=f['input_mask']
    masks={'N':original_mask,'P':np.zeros_like(original_mask),'R':np.zeros_like(original_mask)};masks['P'][:,:64]=original_mask[:,:64];keep=[0,1,2,*range(3,11),63];masks['R'][:,keep]=original_mask[:,keep]
    needed={p['original_pair_index'] for p in pairs};reference={}
    for stem,h in prep['references'].items():
        mp=ROOT/'results/cross_story_dev/raw'/f'{stem}.json';meta=a.read(mp);a.file(mp,h['metadata_sha256']);rp=mp.with_suffix('.npz');a.file(rp,h['raw_sha256'])
        with np.load(rp,allow_pickle=False) as f:
            ix=f['pair_indices'];z=f['logits'][1]
            for j,k in enumerate(ix):
                if int(k) in needed:reference[int(k)]=z[:,j].copy()
    a.equal(set(reference),needed,'all original N references available')
    seen=[];records=[];normrecords={m:[] for m in MODES};candidate_cache={};visible={m:{} for m in ('P','R')};done={m:set() for m in ('P','R')};invariance={m:dict(comparisons=0,max_error=0.) for m in ('P','R')};maxsanity=maxref=0.;decoded_checks=0;both_indices=[]
    for path in sorted((OUT/'raw').glob('batch_*.npz')):
        meta=a.read(path.with_suffix('.json'));a.file(path,meta['sha256']);f=a.npz(path);z=f['logits'];index=f['pair_indices'];n=len(index);seen.extend(map(int,index));a.equal(meta['ids'],[pairs[int(i)]['id'] for i in index],'raw pair alignment');a.equal(z.shape,(3,9,n,512,4),'complete logits');a.check(z.dtype==np.float32 and np.isfinite(z).all(),'raw finite FP32');a.equal(f['donor_query_states'].shape,(3,n,2,8,768),'all saved donor states');a.check(np.isfinite(f['donor_query_states']).all() and np.isfinite(f['donor_logits']).all(),'all donor states/logits finite')
        na,nb=z[0,0],z[0,1]
        for actual,expected,label in [(z[:,0],np.broadcast_to(na,z[:,0].shape),'naturalA'),(z[:,1],np.broadcast_to(nb,z[:,1].shape),'naturalB'),(z[:,4],np.broadcast_to(na,z[:,4].shape),'self'),(f['replay'],na,'replay'),(f['restores'],np.broadcast_to(na,f['restores'].shape),'restore')]:a.array(actual,expected,label,1e-5,0);maxsanity=max(maxsanity,float(np.max(np.abs(actual.astype(float)-expected.astype(float)))))
        norms,inc,delta,pertoken=f['replacement_norms'],f['increment_from_da_norms'],f['paired_role_delta_norms'],f['per_token_replacement_norms']
        a.array(np.linalg.norm(pertoken.astype(float),axis=-1),norms,'per-token reconstruct whole replacement norm',2e-5,2e-5);a.array(inc[:,2],np.zeros_like(delta),'same-role begins at DA',0,0);a.array(inc[:,3],delta,'cross-role increment norm DB-DA',2e-5,2e-5);a.array(inc[:,4],norms[:,2],'self minus DA equals recipient-DA',2e-5,2e-5)
        for ci in (0,1,4):a.array(norms[:,ci],np.zeros_like(delta),'natural/self zero replacement',0,0)
        for ci in range(5,9):a.array(inc[:,ci],delta,'each random increment matches own mode delta',2e-5,2e-5)
        for j,ii in enumerate(index):
            i=int(ii);p=pairs[i];a.array(z[0,:,j],reference[p['original_pair_index']],'N all9 reproduce frozen old logits',1e-5,0);maxref=max(maxref,float(np.max(np.abs(z[0,:,j].astype(float)-reference[p['original_pair_index']].astype(float)))))
            row=p['row_a'];candidate_cache.setdefault(row,all_candidates(dev,row));zz=z[:,:,j].reshape(27,512,4);pp=decode_brute(zz,candidate_cache[row],0,p['capacity']);sa=span_values(zz,p['tokens_a']).reshape(3,9);sb=span_values(zz,p['tokens_b']).reshape(3,9);n_a,n_b,n_same,n_cross=pp[0],pp[1],pp[2],pp[3];both=ctr(n_a)==ctr([p['gold_a']]) and ctr(n_b)==ctr([p['gold_b']]);both_indices.append(i) if both else None
            a.equal(ctr(decode_brute(f['replay'][j][None],candidate_cache[row],0,p['capacity'])[0]),ctr(n_a),'replay Counter');decoded_checks+=1
            for mi,mode in enumerate(MODES):
                a.equal(ctr(decode_brute(f['restores'][mi,j][None],candidate_cache[row],0,p['capacity'])[0]),ctr(n_a),'restore Counter');decoded_checks+=1;conditions={}
                for ci,name in enumerate(CONDS):
                    pred=pp[mi*9+ci]
                    if name=='self':a.equal(ctr(pred),ctr(n_a),'self Counter');decoded_checks+=1
                    conditions[name]=dict(score_a=float(sa[mi,ci]),score_b=float(sb[mi,ci]),margin=float(sb[mi,ci]-sa[mi,ci]),prediction=pred,A_exact=ctr(pred)==ctr([p['gold_a']]),B_exact=ctr(pred)==ctr([p['gold_b']]))
                length=len(p['role_positions']);states=f['donor_query_states'][mi,j,:,:length];a.array(f['donor_query_states'][mi,j,:,length:],np.zeros_like(f['donor_query_states'][mi,j,:,length:]),'state padding zero',0,0);a.array(pertoken[mi,:,j,length:],np.zeros_like(pertoken[mi,:,j,length:]),'norm padding zero',0,0)
                dn=float(np.linalg.norm(states[1].astype(float)-states[0].astype(float)));a.near(float(delta[mi,j]),dn,'actual saved DB-DA vector norm',2e-5)
                for seed in (103,211,307,401):
                    rng=np.random.default_rng(seed_for(p['directed_recipient_id'],p['donor_pair_id'],p['stratum'],2,seed));noise=rng.standard_normal(states[0].shape).astype(np.float32);noise=noise*(np.float32(dn)/max(np.linalg.norm(noise),np.float32(1e-30)));v=states[0]+noise;actual=float(np.linalg.norm(v.astype(float)-states[0].astype(float)));a.near(float(inc[mi,CONDS.index(f'random_{seed}'),j]),actual,'independent common Gaussian DA-centered increment',2e-5)
                a.equal(int(f['donor_active_key_counts'][mi,j]),int(masks[mode][p['donor_row_a']].sum()),'actual mode active key count')
                for di,field in enumerate(('donor_row_a','donor_row_b')):
                    dr=p[field]
                    if mode!='N' and dr not in done[mode]:
                        active=np.flatnonzero(masks[mode][dr]);key=(tuple(map(int,active)),tuple(map(int,ids[dr,active])));state=states[di]
                        if key in visible[mode]:
                            err=float(np.max(np.abs(state.astype(float)-visible[mode][key].astype(float))));a.check(err<=1e-5,'same visible pattern produces same role state');invariance[mode]['comparisons']+=1;invariance[mode]['max_error']=max(invariance[mode]['max_error'],err);maxsanity=max(maxsanity,err)
                        else:visible[mode][key]=state.copy()
                        done[mode].add(dr)
                pred=conditions['cross_role']['prediction'];records.append(dict(pair_index=i,id=p['id'],mode=mode,source_url=p['canonical_source_url'],natural_both_correct=both,natural_B_correct=ctr(n_b)==ctr([p['gold_b']]),natural_B_nonempty=bool(n_b),natural_B_prediction=n_b,N_cross_B=ctr(n_cross)==ctr([p['gold_b']]),N_same_A=ctr(n_same)==ctr([p['gold_a']]),agreement_N_cross=ctr(pred)==ctr(n_cross),agreement_natural_B=ctr(pred)==ctr(n_b),conditions=conditions))
                normrecords[mode].append(dict(pair_index=i,active_keys=int(masks[mode][p['donor_row_a']].sum()),state_A_RMS=float(np.sqrt(np.mean(states[0].astype(float)**2))),state_B_RMS=float(np.sqrt(np.mean(states[1].astype(float)**2))),paired_delta_norm=dn,same_replacement_norm=float(norms[mi,2,j]),cross_replacement_norm=float(norms[mi,3,j])))
    a.equal(sorted(seen),list(range(len(pairs))),'every pair exactly once');compare(a,a.read(OUT/'per_case_metrics.jsonl',True),records,'all independently decoded records');savednorm=a.read(OUT/'norm_diagnostics.json')
    for mode,rr in normrecords.items():
        a.equal(len(savednorm[mode]),len(rr),'complete norm diagnostics')
        for actual,want in zip(savednorm[mode],rr):
            for key,value in want.items():
                if key in ('pair_index','active_keys'):a.equal(actual[key],value,'norm identity/'+key)
                else:a.near(actual[key],value,'independent state norm/'+key,2e-5)
    for mode in ('P','R'):invariance[mode].update(unique_visible_patterns=len(visible[mode]),unique_donor_rows=len(done[mode]))
    compare(a,complete['visible_pattern_invariance'],invariance,'mask-key-state invariance counts and max error');a.near(complete['max_N_reference_error'],maxref,'max original N reference error');a.near(complete['max_sanity_error'],max(maxsanity,maxref),'max complete sanity error');summary=a.read(OUT/'summary.json');a.equal(summary['decoded_sanity_checks'],decoded_checks,'complete decoded sanity checks');a.equal(len(both_indices),320,'fixed natural both-correct320');a.equal(len({pairs[i]['canonical_source_url'] for i in both_indices}),94,'fixed natural both-correct94URLs')
    a.derived.update(modes=list(MODES),directions=len(pairs),fixed_both_correct=len(both_indices),fixed_both_correct_urls=94,max_reference_error=maxref,max_sanity_error=max(maxsanity,maxref),visible_pattern_invariance=invariance,all_raw_records_recomputed=True)


def main():
    a=Audit()
    try:run(a)
    except Exception as exc:a.check(False,'audit exception',dict(error=str(exc),traceback=traceback.format_exc()))
    for p,h in list(a.hashes.items()):a.equal(sha(p),h,'input unchanged during audit/'+p)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,derived=a.derived,input_sha256=a.hashes,runtime=dict(device='CPU',GPU_used=False,model_forward=False,production_modules_imported=False,TEST_outputs_read=False),limits=['All saved donor state differences and Gaussian DA-centered norm controls were recomputed; transformer hidden states were not independently forward-replayed.','Statistical population/bootstrap/decision audit is a separate independently authored artifact.','Successful masking control supports alternative donor-input sufficiency, not absence of natural context use or recipient-context use.'],timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'independent_raw_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf8');print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,first_failures=a.failures[:3],derived=a.derived),ensure_ascii=False,default=str));return int(bool(a.failed))


if __name__=='__main__':raise SystemExit(main())
