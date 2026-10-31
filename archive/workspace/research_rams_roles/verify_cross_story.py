"""Independent cross-story DEV audit; CPU only and no production imports.

The auditor authored the base training runner, but neither cross_story_runner
nor its analysis. Exhaustive decoder/Audit utilities are independently authored
verification utilities, not production algorithms.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json,traceback
from pathlib import Path
from urllib.parse import urlsplit,parse_qsl,urlencode
import numpy as np
from verify_causal import Audit,compare,all_candidates,decode_brute,span_values,sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/cross_story_dev'
LAYERS=(0,2,6)
CONDS=('natural_a','natural_b','same_role','cross_role','self','random_103','random_211','random_307','random_401')
METRICS=('role_margin','specificity_margin','same_role_A_retention','cross_B_rate','same_B_rate','random_B_rate','cross_minus_same_B','cross_minus_random_B','cross_A_retention','natural_A_B_rate','cross_minus_natural_B')


def canonical(url):
    u=urlsplit(url);host=(u.hostname or '').casefold().removeprefix('www.')
    params=sorted((k,v) for k,v in parse_qsl(u.query,keep_blank_values=True) if not k.casefold().startswith('utm_') and k.casefold() not in ('fbclid','gclid'))
    return host+u.path.rstrip('/')+('?' + urlencode(params) if params else '')


def fingerprint(*items):return int.from_bytes(hashlib.sha256('|'.join(map(str,items)).encode()).digest()[:8],'little')
def surface(words,span):return ' '.join(words[span[0]:span[1]+1]).casefold().strip()
def counter(xs):return Counter(map(tuple,xs))


def inputs(a):
    a.file(__file__);a.file(ROOT/'verify_causal.py');protocol=a.read(ROOT/'cross_story_protocol.json');prep=a.read(OUT/'preparation.json');execution=a.read(OUT/'execution.json');complete=a.read(OUT/'completion.json')
    for path,digest in prep['hashes'].items():a.file(ROOT/path,digest)
    for name in ('training_protocol','native_screen_protocol','annotation_coverage','annotation_code','train_bank','selected_annotation_pairs'):
        a.file(ROOT.parent/protocol['dependencies'][name],protocol['dependencies'][name+'_sha256'])
    a.file(OUT/'preparation.json',execution['preparation_sha256']);a.file(ROOT/'cross_story_protocol.json',execution['protocol_sha256']);a.file(execution['checkpoint']['path'],execution['checkpoint']['sha256']);a.file(ROOT/'results/causal_dev/summary.json',execution['native_selection_sha256'])
    selected=a.read(ROOT/'results/summary.json')['selected']['full'];a.equal(selected['checkpoint'],execution['checkpoint'],'same seed17 selected checkpoint');a.equal(selected['threshold'],execution['threshold'],'unchanged DEV threshold');a.equal(execution['inherited_layer'],2,'fixed inherited internal layer');a.equal(execution['layers'],list(LAYERS),'fixed layers');a.equal(execution['conditions'],list(CONDS),'fixed conditions');a.equal(execution['random_seeds'],[103,211,307,401],'fixed four random controls')
    a.check(prep['created_epoch']<execution['started_epoch']<complete['completed_epoch'],'preparation before outputs');a.check(not execution['test_inference'] and not complete['test_inference'],'DEV only');a.equal(complete['model_state_before'],complete['model_state_after'],'recorded parameter invariance');a.equal(complete['model_state_before'],execution['checkpoint']['state_hash'],'recorded selected model state')
    original=a.read(ROOT/'cross_story_protocol_initial_before_native_result.json')
    for key in ('minimum_both_correct_directed_cases','minimum_both_correct_recipient_source_urls','minimum_same_role_A_retention','minimum_exact_B_gain_cross_role_minus_same_role','minimum_exact_B_gain_cross_role_minus_random'):a.equal(protocol['decision'][key],original['decision'][key],'unchanged initial decision/'+key)
    baseprep=a.read(ROOT/'data/prepared_manifest.json')
    for path,digest in baseprep['output_hashes'].items():a.file(path,digest)
    datasets={}
    for split in ('train','dev'):
        datasets[split]=dict(arrays=a.npz(ROOT/f'data/encoded_{split}.npz'),rows=a.read(ROOT/f'data/rows_{split}.jsonl',True),queries=a.read(ROOT/f'data/queries_{split}.jsonl',True),events=a.read(ROOT/f'data/events_{split}.jsonl',True))
    bank=a.read(ROOT/'cross_story_annotation_bank_train.jsonl',True);recipients=a.read(ROOT/'cross_story_annotation_recipients_dev.jsonl',True);bm={r['id']:r for r in bank};rm={r['id']:r for r in recipients};pairs=a.read(OUT/'pairs.jsonl',True)
    a.equal(len({p['id'] for p in pairs}),len(pairs),'unique directed case IDs');a.equal(complete['cases'],len(pairs),'complete case count');a.check(not prep['coverage']['selection_uses_predictions'],'annotation-only selection recorded')
    train_urls={canonical(e['source_url']) for e in datasets['train']['events']};dev_urls={canonical(e['source_url']) for e in datasets['dev']['events']};a.check(not train_urls&dev_urls,'canonical source split disjoint')
    byschema=defaultdict(list)
    key=lambda p:(p['event_type'],tuple(p['roles']),p['capacity'],tuple(p['role_positions']))
    for d in bank:byschema[key(d)].append(d)
    expected={};excluded=[]
    for r in recipients:
        candidates=[d for d in byschema[key(r)] if canonical(d['source_url'])!=canonical(r['source_url']) and d['text_digest']!=r['text_digest'] and not set(d['surfaces'])&set(r['surfaces'])]
        for order in ('opposite_order','same_order'):
            options=[d for d in candidates if (d['order']!=r['order'])==(order=='opposite_order')]
            if options:
                chosen=min(options,key=lambda d:(fingerprint(31337,r['id'],order,d['id']),d['id']));expected[(r['id'],order)]=(chosen['id'],len(options))
            else:excluded.append((r['id'],order))
    observed=defaultdict(list)
    for p in pairs:
        r,d=rm[p['recipient_pair_id']],bm[p['donor_pair_id']];observed[(r['id'],p['stratum'])].append(p)
        a.equal((p['donor_pair_id'],p['available_donors']),expected[(r['id'],p['stratum'])],'independent deterministic donor selection');a.equal(key(r),key(d),'same role/event schema across stories');a.equal(d['split'],'train','donor TRAIN only');a.equal(r['split'],'dev','recipient DEV only');a.equal(p['role_pair'],r['roles'],'lexicographic role pair')
        for field,expected_value in [('source_url',r['source_url']),('donor_source_url',d['source_url']),('canonical_source_url',canonical(r['source_url'])),('donor_canonical_source_url',canonical(d['source_url'])),('doc_key',r['doc_key']),('donor_doc_key',d['doc_key']),('recipient_order',r['order']),('donor_order',d['order']),('capacity',r['capacity']),('role_positions',r['role_positions'])]:a.equal(p[field],expected_value,'pair metadata/'+field)
        a.check(p['canonical_source_url']!=p['donor_canonical_source_url'],'different canonical stories');a.equal((p['recipient_order']!=p['donor_order']),p['stratum']=='opposite_order','opposite/same answer order')
        a.check(not set(r['surfaces'])&set(d['surfaces']),'disjoint complete answer surfaces');ai=r['roles'].index(p['role_a']);bi=r['roles'].index(p['role_b']);a.check(ai!=bi,'different queried roles')
        for who,split,prefix,manifest in [('recipient','dev','',r),('donor','train','donor_',d)]:
            data=datasets[split];arr=data['arrays'];rr=[]
            for suffix,j in [('a',ai),('b',bi)]:
                row=p[prefix+'row_'+suffix];rr.append(row);q=data['queries'][data['rows'][row]['query_index']]
                a.equal(row,manifest['row_indices'][j],who+'/same-story prepared row');a.equal(q['doc_key'],manifest['doc_key'],who+'/same event doc');a.equal(q['role'],p['role_'+suffix],who+'/role identity');a.equal(q['gold_spans'],[p[prefix+'gold_'+suffix]],who+'/single gold exact');a.equal(q['capacity'],p['capacity'],who+'/capacity')
            ra,rb=rr;outside=np.ones(512,bool);outside[p['role_positions']]=False
            a.array(arr['input_ids'][ra,outside],arr['input_ids'][rb,outside],who+'/nonrole inputs identical',0,0)
            for field in ('input_mask','start_word','end_word','word_sentence','start_valid','end_valid'):a.array(arr[field][ra],arr[field][rb],who+'/alignment/'+field,0,0)
        arr=datasets['dev']['arrays'];row=p['row_a']
        for suffix in ('a','b'):
            g=p['gold_'+suffix];tokens=[int(np.flatnonzero(arr['start_word'][row]==g[0])[0]),int(np.flatnonzero(arr['end_word'][row]==g[1])[0])];a.equal(p['tokens_'+suffix],tokens,'recipient gold subtoken endpoints')
    a.equal(set(observed),set(expected),'all eligible recipient-strata exactly included');saved_excluded=a.read(OUT/'exclusions.jsonl',True);a.equal(sorted((x['recipient_pair_id'],x['stratum']) for x in saved_excluded),sorted(excluded),'all empty donor strata retained as exclusions')
    for group,pp in observed.items():
        a.equal(len(pp),2,'both directions present');a.equal(pp[0]['donor_pair_id'],pp[1]['donor_pair_id'],'same TRAIN donor reused for both directions')
        a.equal((pp[0]['row_a'],pp[0]['row_b'],pp[0]['donor_row_a'],pp[0]['donor_row_b']),(pp[1]['row_b'],pp[1]['row_a'],pp[1]['donor_row_b'],pp[1]['donor_row_a']),'exact reversed recipient/donor directions')
    a.derived['pair_selection']=dict(bank_unordered=len(bank),recipient_unordered=len(recipients),directed=len(pairs),excluded_unordered_strata=len(excluded),canonical_split_overlap=0,donor_choice_recomputed_without_model_outputs=True)
    return protocol,prep,execution,complete,datasets,pairs


def raw_records(a,execution,complete,data,pairs):
    dev,train=data['dev'],data['train'];arr=dev['arrays'];events={e['doc_key']:e for e in dev['events']};seen=[];records=[];cache={};donor_cache={};maxerror=0.;sanity_decodes=0
    for path in sorted((OUT/'raw').glob('batch_*.npz')):
        meta=a.read(path.with_suffix('.json'));a.file(path,meta['sha256']);f=a.npz(path);z=f['logits'];indices=f['pair_indices'];n=len(indices);seen.extend(map(int,indices))
        a.equal(z.shape,(3,9,n,512,4),'complete raw dimensions');a.check(np.isfinite(z).all(),'finite raw logits');a.equal(meta['ids'],[pairs[int(i)]['id'] for i in indices],'raw IDs map exactly');a.equal(f['replacement_norms'].shape,(3,9,n),'replacement norm shape');a.equal(f['increment_from_da_norms'].shape,(3,9,n),'DA increment shape');a.equal(f['paired_role_delta_norms'].shape,(3,n),'paired delta shape')
        na,nb=z[0,0],z[0,1]
        for actual,expected,label in [(z[:,0],np.broadcast_to(na,z[:,0].shape),'natural A repeated'),(z[:,1],np.broadcast_to(nb,z[:,1].shape),'natural B repeated'),(z[:,4],np.broadcast_to(na,z[:,4].shape),'self'),(f['replay'],na,'replay'),(f['restores'],np.broadcast_to(na,f['restores'].shape),'restores'),(z[0,2],na,'embedding same-role'),(z[0,3],nb,'embedding cross-role')]:
            a.array(actual,expected,label+' raw',1e-5,0);maxerror=max(maxerror,float(np.max(np.abs(actual.astype(float)-expected.astype(float)))))
        norms=f['replacement_norms'];inc=f['increment_from_da_norms'];paired=f['paired_role_delta_norms'];token=f['per_token_replacement_norms']
        for name,v in [('replacement',norms),('increment',inc),('paired',paired),('token',token)]:a.check(np.isfinite(v).all() and np.all(v>=0),name+' norm nonnegative finite')
        a.array(np.linalg.norm(token.astype(float),axis=-1),norms,'per-token L2 reconstructs total replacement',2e-5,2e-5)
        a.array(inc[:,2],np.zeros_like(paired),'same role starts exactly at DA',0,0);a.array(inc[:,3],paired,'cross role DB minus DA norm',2e-5,2e-5);a.array(inc[:,4],norms[:,2],'self minus DA equals DA minus recipient',2e-5,2e-5)
        for ci in range(5,9):a.array(inc[:,ci],paired,'random DA increment matches DB-DA',2e-5,2e-5)
        for ci in (0,1,4):a.array(norms[:,ci],np.zeros_like(paired),'natural/self replacement norm zero',0,0)
        a.array(norms[0,2],np.zeros(n),'layer0 DA equals RA',0,0)
        for ci in range(2,9):
            a.check(np.all(norms[:,ci]+1e-4>=np.abs(norms[:,2]-inc[:,ci])) and np.all(norms[:,ci]<=norms[:,2]+inc[:,ci]+1e-4),'DA-centered replacement triangle bounds')
        for j,index in enumerate(indices):
            i=int(index);p=pairs[i];row=p['row_a'];valid=(arr['start_valid'][row]|arr['end_valid'][row]).astype(bool)
            for ci in range(2,9):
                a.array(z[2,ci,j,valid],na[j,valid],'final layer eligible logits unchanged',1e-5,0);maxerror=max(maxerror,float(np.max(np.abs(z[2,ci,j,valid].astype(float)-na[j,valid].astype(float)))))
            if row not in cache:cache[row]=all_candidates(arr,row)
            zz=z[:,:,j].reshape(27,512,4);predictions=decode_brute(zz,cache[row],execution['threshold'],p['capacity']);sa=span_values(zz,p['tokens_a']).reshape(3,9);sb=span_values(zz,p['tokens_b']).reshape(3,9)
            pred_a,pred_b=predictions[0],predictions[1];both=counter(pred_a)==counter([p['gold_a']]) and counter(pred_b)==counter([p['gold_b']]);donor=[]
            for ci,suffix in enumerate(('a','b')):
                dr=p['donor_row_'+suffix]
                if dr not in donor_cache:donor_cache[dr]=all_candidates(train['arrays'],dr)
                donor.append(decode_brute(f['donor_natural_logits'][j,ci][None],donor_cache[dr],execution['threshold'],p['capacity'])[0])
            donor_both=counter(donor[0])==counter([p['donor_gold_a']]) and counter(donor[1])==counter([p['donor_gold_b']]);words=[w for s in events[p['doc_key']]['sentences'] for w in s]
            a.equal(counter(decode_brute(f['replay'][j][None],cache[row],execution['threshold'],p['capacity'])[0]),counter(pred_a),'replay decoded equality');sanity_decodes+=1
            a.array(token[:,:,j,len(p['role_positions']):],np.zeros_like(token[:,:,j,len(p['role_positions']):]),'unused role-site padding norms zero',0,0)
            for li,layer in enumerate(LAYERS):
                a.equal(counter(decode_brute(f['restores'][li,j][None],cache[row],execution['threshold'],p['capacity'])[0]),counter(pred_a),'restore decoded equality');sanity_decodes+=1;conditions={}
                for ci,name in enumerate(CONDS):
                    pred=predictions[li*9+ci]
                    if name=='self' or (layer==6 and ci>=2) or (layer==0 and name=='same_role'):a.equal(counter(pred),counter(pred_a),'self/endpoint decoded A');sanity_decodes+=1
                    if layer==0 and name=='cross_role':a.equal(counter(pred),counter(pred_b),'embedding decoded B');sanity_decodes+=1
                    conditions[name]=dict(score_a=float(sa[li,ci]),score_b=float(sb[li,ci]),margin=float(sb[li,ci]-sa[li,ci]),prediction=pred,A_exact=counter(pred)==counter([p['gold_a']]),B_exact=counter(pred)==counter([p['gold_b']]),B_inclusion=p['gold_b'] in pred,null_prediction=not pred,not_target_nonempty=bool(pred) and counter(pred)!=counter([p['gold_b']]),donor_surface_copy=any(surface(words,span) in p['donor_surfaces'] for span in pred),replacement_norm=float(norms[li,ci,j]),increment_from_da_norm=float(inc[li,ci,j]))
                records.append(dict(pair_index=i,id=p['id'],directed_recipient_id=p['directed_recipient_id'],stratum=p['stratum'],layer=layer,source_url=p['canonical_source_url'],donor_source_url=p['donor_canonical_source_url'],role_pair=p['role_pair'],event_type=p['event_type'],role_a=p['role_a'],role_b=p['role_b'],natural_both_correct=both,donor_both_correct=donor_both,donor_natural_predictions=donor,copy_opportunities=p['donor_copy_opportunities'],paired_role_delta_norm=float(paired[li,j]),conditions=conditions))
    a.equal(sorted(seen),list(range(len(pairs))),'all raw pair indices once and only once');a.near(complete['max_sanity_logit_error'],maxerror,'actual maximum sanity error');a.derived['raw_sanity_max_error']=maxerror;a.derived['decoded_sanity_checks']=sanity_decodes
    saved=a.read(OUT/'per_case_metrics.jsonl',True);compare(a,saved,records,'all independently rebuilt per-case records')
    return records


def values(rows):
    out=[]
    for r in rows:
        c=r['conditions'];cross=c['cross_role'];same=c['same_role'];rand=[c[x] for x in CONDS[5:]];rb=sum(x['B_exact'] for x in rand)/4;rm=sum(x['margin'] for x in rand)/4;nb=c['natural_a']['B_exact'];cb=cross['B_exact'];sb=same['B_exact']
        out.append([cross['margin']-same['margin'],cross['margin']-rm,same['A_exact'],cb,sb,rb,int(cb)-int(sb),cb-rb,cross['A_exact'],nb,int(cb)-int(nb)])
    return np.asarray(out,dtype=float)


def bootstrap(v,urls):
    unique=sorted(set(urls));lookup={u:i for i,u in enumerate(unique)};ids=np.asarray([lookup[u] for u in urls]);draws=np.random.default_rng(1729).integers(len(unique),size=(2000,len(unique)));counts=np.zeros((2000,len(unique)),dtype=np.int32)
    np.add.at(counts,(np.repeat(np.arange(2000),len(unique)),draws.ravel()),1)
    weights=counts[:,ids].astype(float)
    return (weights@v)/weights.sum(1)[:,None]


def describe(a,rows,bootname=None):
    if not rows:return dict(count=0,recipient_source_urls=0,metrics=None)
    v=values(rows);out=dict(count=len(rows),recipient_source_urls=len({r['source_url'] for r in rows}),donor_source_urls=len({r['donor_source_url'] for r in rows}),metrics=dict(zip(METRICS,v.mean(0).tolist())))
    fields=('A_exact','B_exact','B_inclusion','null_prediction','not_target_nonempty','replacement_norm','increment_from_da_norm','donor_surface_copy')
    out['conditions']={name:{field:sum(r['conditions'][name][field] for r in rows)/len(rows) for field in fields} for name in CONDS};out['donor_both_naturally_correct_fraction']=sum(r['donor_both_correct'] for r in rows)/len(rows);out['copy_opportunity_cases']=sum(any(r['copy_opportunities']) for r in rows)
    if bootname:
        b=bootstrap(v,[r['source_url'] for r in rows]);out.update(conditional_ci95={k:np.quantile(b[:,j],[.025,.975]).tolist() for j,k in enumerate(METRICS)},bootstrap_replicates=2000,conditional_on_fixed_train_bank=True)
        saved=a.npz(OUT/f'bootstrap_{bootname}.npz');a.equal(saved['metric_names'].tolist(),list(METRICS),'bootstrap metric order/'+bootname);a.array(saved['samples'],b,'independent URL-multiplicity bootstrap/'+bootname,1e-10,1e-8)
    return out


def statistics(a,protocol,prep,pairs,records):
    saved=a.read(OUT/'summary.json');layers={}
    for layer in LAYERS:
        layers[str(layer)]={}
        for order in ('opposite_order','same_order'):
            selected=[r for r in records if r['layer']==layer and r['stratum']==order];both=[r for r in selected if r['natural_both_correct']]
            layers[str(layer)][order]=dict(all_eligible=describe(a,selected,f'{layer}_{order}_all' if layer==2 else None),recipient_both_correct=describe(a,both,f'{layer}_{order}_both' if layer==2 else None),both_correct_fraction=len(both)/len(selected) if selected else None)
    compare(a,saved['layers'],layers,'all layers/order/population statistics');compare(a,saved['coverage'],prep['coverage'],'analysis coverage');a.equal(saved['decoded_sanity_checks'],a.derived['decoded_sanity_checks'],'decode sanity count');a.check(not saved['test_inference'] and not saved['confirmatory'] and saved['conditional_on_fixed_train_bank'],'DEV/fixed-bank limitations retained')
    internal=[r for r in records if r['layer']==2];strata={}
    for field in ('role_pair','event_type','role_a'):
        groups=defaultdict(list)
        for r in internal:groups[(r['stratum'],json.dumps(r[field],ensure_ascii=False))].append(r)
        strata[field]={order+'::'+label:dict(all_eligible=describe(a,rr),recipient_both_correct=describe(a,[r for r in rr if r['natural_both_correct']])) for (order,label),rr in groups.items()}
    strata['fixed_descriptive_role_pairs']={'|'.join(sorted(roles)):{s:describe(a,[r for r in internal if set(r['role_pair'])==set(roles) and r['stratum']==s]) for s in ('opposite_order','same_order')} for roles in (('origin','destination'),('giver','recipient'),('communicator','recipient'))}
    compare(a,a.read(OUT/'descriptive_strata.json'),strata,'all descriptive strata')
    matched=defaultdict(dict)
    for r in internal:matched[r['directed_recipient_id']][r['stratum']]=r
    paired=[r for r in matched.values() if 'opposite_order' in r and 'same_order' in r];order_comparison=dict(count=len(paired),metrics=None)
    if paired:
        v=values([r['opposite_order'] for r in paired])-values([r['same_order'] for r in paired]);urls=[r['opposite_order']['source_url'] for r in paired];b=bootstrap(v,urls)
        order_comparison.update(recipient_source_urls=len(set(urls)),metrics=dict(zip(METRICS,v.mean(0).tolist())),conditional_ci95={k:np.quantile(b[:,j],[.025,.975]).tolist() for j,k in enumerate(METRICS)})
        bb=a.npz(OUT/'bootstrap_matched_order_difference.npz');a.equal(bb['metric_names'].tolist(),list(METRICS),'matched metric names');a.array(bb['samples'],b,'paired opposite-minus-same URL bootstrap',1e-10,1e-8)
    compare(a,saved['matched_order_difference'],order_comparison,'matched opposite-minus-same outcomes')
    policy=protocol['decision'];primary=layers['2']['opposite_order'];allr=primary['all_eligible'];both=primary['recipient_both_correct'];bm=both['metrics'];am=allr['metrics']
    gates=dict(support_directions=both['count']>=policy['minimum_both_correct_directed_cases'],support_recipient_urls=both['recipient_source_urls']>=policy['minimum_both_correct_recipient_source_urls'],same_role_retains_A=bm is not None and bm['same_role_A_retention']>=policy['minimum_same_role_A_retention'],B_gain_vs_same_role=bm is not None and bm['cross_minus_same_B']>=policy['minimum_exact_B_gain_cross_role_minus_same_role'],B_gain_vs_random=bm is not None and bm['cross_minus_random_B']>=policy['minimum_exact_B_gain_cross_role_minus_random'],all_role_margin_positive=am is not None and am['role_margin']>0,all_specificity_margin_positive=am is not None and am['specificity_margin']>0)
    compare(a,saved['decision'],dict(passed=all(gates.values()),gates=gates),'predeclared DEV gates exact')
    reuse=Counter(p['donor_pair_id'] for p in pairs);a.equal(saved['donor_reuse_histogram'],{str(k):v for k,v in sorted(Counter(reuse.values()).items())},'donor reuse histogram');a.equal(saved['maximum_donor_reuse_directions'],max(reuse.values()),'donor reuse maximum')
    a.derived.update(decision=dict(passed=all(gates.values()),gates=gates),layers=layers,matched_order_difference=order_comparison)


def main():
    a=Audit()
    try:
        protocol,prep,execution,complete,data,pairs=inputs(a);records=raw_records(a,execution,complete,data,pairs);statistics(a,protocol,prep,pairs,records)
    except Exception as error:a.check(False,'audit exception',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    for path,digest in list(a.hashes.items()):a.equal(sha(path),digest,'input immutable during audit/'+path)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,derived=a.derived,input_sha256=a.hashes,authorship='Auditor authored base training runner but not cross-story runner, pair selection or analysis. No production math imported; independent exhaustive-decoder verification utilities reused.',runtime=dict(device='CPU',GPU_used=False,production_modules_imported=False,model_forward=False,test_neural_outputs_read=False),limitations=['Whole-run norm checks compare saved per-token/total/paired norms and DA-centered algebra. Hidden tensors were not saved by the full run; independent first-batch GPU replay is a separate supporting artifact, not full-run hidden-state replay.','Eligible-bank completeness is additionally assessed by the separately authored independent_pair_review.json; this script checks actual pair metadata and independently reconstructs deterministic donor choices from the fixed bank.','Source bootstrap is conditional on the TRAIN donor bank, deterministic assignment and DEV-selected checkpoint/layer; no unseen-donor or independent TEST claim.','A passed implementation audit or empirical DEV gate does not establish a unique abstract role representation, publication novelty or a guaranteed CS230 grade.'],timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf8');print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,first_failures=a.failures[:3],decision=a.derived.get('decision')),ensure_ascii=False,default=str));return int(bool(a.failed))


if __name__=='__main__':raise SystemExit(main())
