"""Independent CPU cross-story TEST raw/statistics audit; preserves DEV audit.

Reuses verification-only exhaustive math from verify_cross_story, never imports
the cross-story production runner/engine. All TEST decisions remain frozen.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json,traceback
from pathlib import Path
import numpy as np
import verify_cross_story as vc
from verify_causal import Audit as BaseAudit,compare,sha,endpoints

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/cross_story_confirmation'
FREEZE_SHA='1312c0c4cab98af967464ef06b01dd439b4f620e8571fe0940e01887bfa6f2d5'
SEEDS=(17,29,43)


class Audit(BaseAudit):
    def __init__(self):super().__init__();self.pair_docs={};self.flagged=set()
    def read(self,path,lines=False):
        value=super().read(path,lines)
        if Path(path).name=='per_case_metrics.jsonl':
            # Validate the added TEST overlap flag independently, then supply
            # the unchanged DEV record schema to the verification-only math.
            for r in value:self.equal(r['overlap_flag'],self.pair_docs[r['id']] in self.flagged,'per-case frozen overlap label')
            return [{k:v for k,v in r.items() if k!='overlap_flag'} for r in value]
        return value


def preparation(a):
    for name in ('verify_cross_story_confirmation.py','verify_cross_story.py','verify_causal.py'):a.file(ROOT/name)
    freeze=a.read(ROOT/'results/causal_dev_selection_freeze.json');a.file(ROOT/'results/causal_dev_selection_freeze.json',FREEZE_SHA);selected=a.read(ROOT/'results/repeated/selected_checkpoint_manifest.json');a.file(ROOT/'results/repeated/selected_checkpoint_manifest.json',freeze['selected_checkpoint_manifest_sha256']);prep=a.read(OUT/'preparation.json');protocol=a.read(ROOT/'cross_story_confirmation_protocol.json')
    a.file(OUT/'preparation.json',freeze['primary_selection']['cross_story_test_preparation_sha256']);a.file(ROOT/'cross_story_confirmation_protocol.json',freeze['primary_selection']['cross_story_confirmation_protocol_sha256']);a.equal(freeze['primary_selection']['native_layer'],2,'master selected layer2');a.check(prep['created_epoch']<freeze['created_epoch'],'pre-neural TEST cross-story preparation');a.check(not prep['test_model_forward'] and not prep['model_outputs_read'],'annotation-only preparation')
    for name,h in prep['sources'].items():a.file(ROOT/name,h)
    for name,h in prep['outputs'].items():a.file(OUT/name,h)
    for name,h in selected['source_summary_hashes'].items():a.file(name,h)
    a.file(ROOT/'results/cross_story_dev/summary.json',freeze['primary_selection']['cross_story_dev_summary_sha256']);a.file(ROOT/'cross_story_protocol.json',freeze['primary_selection']['cross_story_dev_protocol_sha256']);a.equal(protocol['seeds'],list(SEEDS),'allthree seeds predetermined');a.equal(protocol['layers'],list(vc.LAYERS),'fixed endpoint/internal layers');a.equal(protocol['internal_layer'],2,'no TEST layer search')
    nativeprep=a.read(ROOT/'results/causal_confirmation/preparation.json');overlap=a.read(OUT/'overlap_sensitivity.json');a.file(OUT/'overlap_sensitivity.json',nativeprep['overlap_sha256']);a.flagged={r['doc_key'] for r in overlap['records']};a.equal(len(a.flagged),37,'same37 pre-neural overlap events')
    data={}
    for logical,directory,split in [('dev',ROOT/'data/confirmation_test','test'),('train',ROOT/'data','train')]:
        data[logical]=dict(arrays=a.npz(directory/f'encoded_{split}.npz'),rows=a.read(directory/f'rows_{split}.jsonl',True),queries=a.read(directory/f'queries_{split}.jsonl',True),events=a.read(directory/f'events_{split}.jsonl',True))
    for manifest in (a.read(ROOT/'data/prepared_manifest.json'),a.read(ROOT/'data/confirmation_test/prepared_manifest.json')):
        for path,h in manifest.get('outputs',manifest.get('output_hashes',{})).items():a.file(path,h)
    bank=a.read(ROOT/'cross_story_annotation_bank_train.jsonl',True);recipients=a.read(OUT/'eligible_recipients.jsonl',True);pairs=a.read(OUT/'pairs.jsonl',True);saved_selected=a.read(OUT/'selected_donors.jsonl',True);bm={r['id']:r for r in bank};rm={r['id']:r for r in recipients};a.pair_docs={p['id']:p['doc_key'] for p in pairs}
    rolefield=a.read(ROOT/'data/prepared_manifest.json')['configuration']['query_field_positions']['role']
    for logical,split,manifest in [('dev','test',recipients),('train','train',bank)]:
        dataset=data[logical];arr=dataset['arrays'];queries=dataset['queries'];rows=dataset['rows'];events={e['doc_key']:e for e in dataset['events']}
        for r in manifest:
            ai,bi=r['query_indices'];qa,qb=queries[ai],queries[bi];a.equal(qa['doc_key'],qb['doc_key'],'annotation roles belong to same event');a.check(qa['role']<qb['role'],'annotation lexicographic distinct roles');a.equal(qa['capacity'],qb['capacity'],'annotation equal capacity');a.equal(len(qa['gold_spans']),1,'annotation first role single gold');a.equal(len(qb['gold_spans']),1,'annotation second role single gold');ga,gb=qa['gold_spans'][0],qb['gold_spans'][0];a.check(max(ga[0],gb[0])>min(ga[1],gb[1]),'annotation gold nonoverlap')
            aw={rows[i]['window_index']:i for i in qa['window_rows']};bw={rows[i]['window_index']:i for i in qb['window_rows']};choices=[wi for wi in sorted(aw.keys()&bw.keys()) if endpoints(arr,aw[wi],ga) is not None and endpoints(arr,aw[wi],gb) is not None];a.check(bool(choices),'annotation fully contained common window');wi=choices[0];ra,rb=aw[wi],bw[wi];positions=[j for j in rolefield if arr['input_mask'][ra,j]];a.array(arr['input_mask'][ra],arr['input_mask'][rb],'annotation equal active role length/mask',0,0);event=events[qa['doc_key']];words=[w for sentence in event['sentences'] for w in sentence]
            expected=dict(id=f'{split}:{qa["doc_key"]}::{qa["role"]}|{qb["role"]}::w{wi}',split=split,doc_key=qa['doc_key'],source_url=event['source_url'],event_type=event['event_type'],roles=[qa['role'],qb['role']],capacity=qa['capacity'],role_positions=positions,query_indices=[ai,bi],row_indices=[ra,rb],window_index=wi,gold_spans=[ga,gb],surfaces=[vc.surface(words,ga),vc.surface(words,gb)],order=1 if ga[0]<gb[0] else -1,text_digest=hashlib.sha256(' '.join(words).casefold().encode()).hexdigest())
            a.equal(r,expected,'all annotation source/surface/digest/role/window metadata rebuilt');a.equal(qa['source_url'],event['source_url'],'query source matches original event');a.equal(qb['source_url'],event['source_url'],'second query source matches event');a.equal(qa['event_type'],event['event_type'],'query event schema matches original');a.equal(qb['event_type'],event['event_type'],'second query event schema matches original')
    native_pairs=a.read(ROOT/'results/causal_confirmation/pairs.jsonl',True)
    a.equal({(r['doc_key'],tuple(r['roles']),r['window_index']) for r in recipients},{(p['doc_key'],tuple(sorted((p['role_a'],p['role_b']))),p['window_index']) for p in native_pairs},'recipient universe agrees independently audited complete native pair preparation')
    grouped=defaultdict(list);key=lambda p:(p['event_type'],tuple(p['roles']),p['capacity'],tuple(p['role_positions']))
    for d in bank:grouped[key(d)].append(d)
    chosen=[];excluded=[]
    for r in recipients:
        valid=[d for d in grouped[key(r)] if vc.canonical(d['source_url'])!=vc.canonical(r['source_url']) and d['text_digest']!=r['text_digest'] and not set(d['surfaces'])&set(r['surfaces'])]
        for st in ('opposite_order','same_order'):
            options=[d for d in valid if (d['order']!=r['order'])==(st=='opposite_order')]
            if not options:excluded.append(dict(recipient_pair_id=r['id'],stratum=st,reason='no_eligible_fixed_train_donor'));continue
            d=min(options,key=lambda d:(vc.fingerprint(31337,r['id'],st,d['id']),d['id']));chosen.append(dict(recipient_id=r['id'],recipient_source_url=r['source_url'],recipient_event_type=r['event_type'],donor_id=d['id'],donor_source_url=d['source_url'],stratum=st,available_donors=len(options)))
    compare(a,saved_selected,chosen,'all deterministic donor selections without model outputs');compare(a,a.read(OUT/'exclusions.jsonl',True),excluded,'all missing donor strata');selection={(x['recipient_id'],x['stratum']):x for x in chosen};directions=defaultdict(list);recipient_events={e['doc_key']:e for e in data['dev']['events']}
    for p in pairs:
        r,d=rm[p['recipient_pair_id']],bm[p['donor_pair_id']];s=selection[(r['id'],p['stratum'])];a.equal(p['donor_pair_id'],s['donor_id'],'frozen donor identity');a.equal(p['available_donors'],s['available_donors'],'all eligible donor count');a.equal(key(r),key(d),'same role/event schema');a.equal(r['split'],'test','TEST recipient');a.equal(d['split'],'train','TRAIN donor');a.equal(p['canonical_source_url'],vc.canonical(r['source_url']),'canonical recipient URL');a.equal(p['donor_canonical_source_url'],vc.canonical(d['source_url']),'canonical donor URL');a.check(p['canonical_source_url']!=p['donor_canonical_source_url'],'distinct sources');a.equal(r['order']!=d['order'],p['stratum']=='opposite_order','answer-order stratum');a.check(not set(r['surfaces'])&set(d['surfaces']),'disjoint answer surfaces')
        for field,want in [('source_url',r['source_url']),('donor_source_url',d['source_url']),('doc_key',r['doc_key']),('donor_doc_key',d['doc_key']),('event_type',r['event_type']),('role_pair',r['roles']),('role_positions',r['role_positions']),('capacity',r['capacity']),('recipient_order',r['order']),('donor_order',d['order']),('window_index',r['window_index']),('donor_window_index',d['window_index'])]:a.equal(p[field],want,'directed case metadata/'+field)
        ai=r['roles'].index(p['role_a']);bi=1-ai;a.equal(p['role_b'],r['roles'][bi],'paired opposite query direction');directions[(r['id'],p['stratum'])].append(p)
        a.equal(p['donor_surfaces'],[d['surfaces'][ai],d['surfaces'][bi]],'directed donor answer surfaces')
        directed=f'{r["id"]}::{r["roles"][ai]}=>{r["roles"][bi]}';a.equal(p['directed_recipient_id'],directed,'directed recipient ID for deterministic noise');a.equal(p['id'],directed+f'::stratum={p["stratum"]}::donor={d["id"]}','full deterministic case ID')
        words=[w for sentence in recipient_events[r['doc_key']]['sentences'] for w in sentence];window=data['dev']['rows'][r['row_indices'][0]];visible=' '+' '.join(words[window['start_word']:window['end_word_exclusive']]).casefold()+' ';a.equal(p['donor_copy_opportunities'],[(' '+d['surfaces'][j]+' ') in visible for j in (ai,bi)],'donor-name copy opportunities in actual visible recipient text')
        for logical,prefix,manifest in [('dev','',r),('train','donor_',d)]:
            arr=data[logical]['arrays'];rr=[]
            for suffix,j in [('a',ai),('b',bi)]:
                row=p[prefix+'row_'+suffix];rr.append(row);q=data[logical]['queries'][data[logical]['rows'][row]['query_index']];a.equal(row,manifest['row_indices'][j],'prepared row identity');a.equal(q['doc_key'],manifest['doc_key'],'same event for donor/recipient role pair');a.equal(q['role'],p['role_'+suffix],'role query identity');a.equal(q['gold_spans'],[p[prefix+'gold_'+suffix]],'single gold exact');a.equal(q['capacity'],p['capacity'],'capacity exact')
            outside=np.ones(512,bool);outside[p['role_positions']]=False;a.array(arr['input_ids'][rr[0],outside],arr['input_ids'][rr[1],outside],'same story nonrole inputs',0,0)
            for field in ('input_mask','start_word','end_word','word_sentence','start_valid','end_valid'):a.array(arr[field][rr[0]],arr[field][rr[1]],'within-story '+field,0,0)
        for suffix in ('a','b'):a.equal(p['tokens_'+suffix],list(endpoints(data['dev']['arrays'],p['row_a'],p['gold_'+suffix])),'recipient gold token endpoints')
    a.equal(len(pairs),2*len(chosen),'both directions for every stratum');a.equal(len(a.pair_docs),len(pairs),'all IDs unique')
    for pp in directions.values():a.equal(len(pp),2,'two directions');a.equal(pp[0]['donor_pair_id'],pp[1]['donor_pair_id'],'same donor in reverse direction')
    a.equal(len(pairs),prep['coverage']['directed_cases'],'complete prepared population');a.equal(sum(p['doc_key'] in a.flagged for p in pairs),prep['coverage']['overlap_flagged_directed_cases'],'all flagged pair directions');a.check(not prep['coverage']['selection_uses_neural_outputs'],'no output-based donor filter')
    a.derived['coverage']=prep['coverage'];return freeze,selected,prep,protocol,data,pairs


def decision(pop,policy,clean):
    overall=pop['overlap_excluded_all' if clean else 'all_eligible'];both=pop['overlap_excluded_both' if clean else 'recipient_both_correct'];m=both['metrics'];am=overall['metrics'];aci=overall.get('conditional_ci95',{});bci=both.get('conditional_ci95',{})
    gates=dict(support_directions=both['count']>=policy['minimum_recipient_both_correct_directed_cases'],support_recipient_urls=both['recipient_source_urls']>=policy['minimum_recipient_both_correct_source_urls'],same_role_A_retention=m is not None and m['same_role_A_retention']>=policy['minimum_C_A_exact_A_retention'],B_gain_vs_same=m is not None and m['cross_minus_same_B']>=policy['minimum_C_B_minus_C_A_exact_B_rate'],B_gain_vs_random=m is not None and m['cross_minus_random_B']>=policy['minimum_C_B_minus_random_exact_B_rate'],all_role_margin_CI_positive=am is not None and aci.get('role_margin',[-np.inf])[0]>0,all_specificity_margin_CI_positive=am is not None and aci.get('specificity_margin',[-np.inf])[0]>0,both_B_gain_vs_random_CI_positive=m is not None and bci.get('cross_minus_random_B',[-np.inf])[0]>0)
    return dict(passed=all(gates.values()),gates=gates)


def analyze_seed(a,seed,freeze,selected,prep,protocol,data,pairs):
    directory=OUT/f'seed_{seed}';vc.OUT=directory;execution=a.read(directory/'execution.json');complete=a.read(directory/'completion.json');saved=a.read(directory/'summary.json');rec=selected['selected'][f'full_s{seed}'];a.equal(execution['checkpoint'],rec['checkpoint'],'seed selected full checkpoint');a.file(rec['checkpoint']['path'],rec['checkpoint']['sha256']);a.equal(execution['threshold'],rec['threshold'],'same DEV-selected threshold');a.equal(execution['freeze_sha256'],FREEZE_SHA,'same immutable master freeze');a.file(OUT/'preparation.json',execution['preparation_sha256']);a.file(ROOT/'cross_story_confirmation_protocol.json',execution['protocol_sha256']);a.equal(execution['seed'],seed,'correct seed');a.equal(execution['layers'],list(vc.LAYERS),'only frozen layers');a.equal(execution['conditions'],list(vc.CONDS),'all nine conditions');a.check(execution['test_selected_on_dev'] and execution['recipient_split']=='test' and execution['fixed_train_donor_bank'],'fixed TEST procedure');a.check(freeze['created_epoch']<execution['started_epoch']<complete['completed_epoch'],'freeze before seed TEST execution');a.equal(complete['cases'],len(pairs),'all cases');a.equal(complete['model_state_before'],rec['checkpoint']['state_hash'],'selected model hash');a.equal(complete['model_state_after'],complete['model_state_before'],'recorded no parameter update')
    records=vc.raw_records(a,execution,complete,data,pairs)
    for r in records:r['overlap_flag']=a.pair_docs[r['id']] in a.flagged
    layers={}
    for layer in vc.LAYERS:
        layers[str(layer)]={}
        for st in ('opposite_order','same_order'):
            rows=[r for r in records if r['layer']==layer and r['stratum']==st];both=[r for r in rows if r['natural_both_correct']];clean=[r for r in rows if not r['overlap_flag']];pop={'all_eligible':rows,'recipient_both_correct':both,'overlap_excluded_all':clean,'overlap_excluded_both':[r for r in clean if r['natural_both_correct']]}
            layers[str(layer)][st]={name:vc.describe(a,rr,f'{layer}_{st}_{name}' if layer==2 else None) for name,rr in pop.items()};layers[str(layer)][st]['both_correct_fraction']=len(both)/len(rows) if rows else None
    compare(a,saved['layers'],layers,'all TEST order/layer/full/overlap populations')
    internal=[r for r in records if r['layer']==2];strata={}
    for field in ('role_pair','event_type','role_a'):
        groups=defaultdict(list)
        for r in internal:groups[(r['stratum'],json.dumps(r[field],ensure_ascii=False))].append(r)
        strata[field]={st+'::'+label:dict(all_eligible=vc.describe(a,rr),recipient_both_correct=vc.describe(a,[r for r in rr if r['natural_both_correct']])) for (st,label),rr in groups.items()}
    strata['fixed_descriptive_role_pairs']={'|'.join(sorted(roles)):{st:vc.describe(a,[r for r in internal if set(r['role_pair'])==set(roles) and r['stratum']==st]) for st in ('opposite_order','same_order')} for roles in (('origin','destination'),('giver','recipient'),('communicator','recipient'))};compare(a,a.read(directory/'descriptive_strata.json'),strata,'every prespecified descriptive stratum')
    groups=defaultdict(dict)
    for r in internal:groups[r['directed_recipient_id']][r['stratum']]=r
    paired=[v for v in groups.values() if len(v)==2];matched=dict(count=len(paired),metrics=None)
    if paired:
        v=vc.values([r['opposite_order'] for r in paired])-vc.values([r['same_order'] for r in paired]);urls=[r['opposite_order']['source_url'] for r in paired];samples=vc.bootstrap(v,urls);matched.update(recipient_source_urls=len(set(urls)),metrics=dict(zip(vc.METRICS,v.mean(0).tolist())),conditional_ci95={k:np.quantile(samples[:,j],[.025,.975]).tolist() for j,k in enumerate(vc.METRICS)});bb=a.npz(directory/'bootstrap_matched_order_difference.npz');a.equal(bb['metric_names'].tolist(),list(vc.METRICS),'matched statistic names');a.array(bb['samples'],samples,'matched opposite-minus-same bootstrap',1e-10,1e-8)
    compare(a,saved['matched_order_difference'],matched,'matched order comparison');main=decision(layers['2']['opposite_order'],protocol['per_seed_confirmation'],False);clean=decision(layers['2']['opposite_order'],protocol['per_seed_confirmation'],True);compare(a,saved['decision'],main,'every fixed confirmatory gate');compare(a,saved['overlap_sensitivity_decision'],clean,'every sensitivity gate');compare(a,saved['coverage'],prep['coverage'],'population coverage');a.equal(saved['decoded_sanity_checks'],a.derived['decoded_sanity_checks'],'decoded sanity count');a.equal(saved['freeze_sha256'],FREEZE_SHA,'summary frozen study');a.check(saved['no_test_selection'] and saved['conditional_on_fixed_train_bank'],'no selection and fixed bank limits')
    reuse=Counter(p['donor_pair_id'] for p in pairs);a.equal(saved['donor_reuse_histogram'],{str(k):v for k,v in sorted(Counter(reuse.values()).items())},'donor reuse histogram');a.equal(saved['maximum_donor_reuse_directions'],max(reuse.values()),'donor reuse max')
    return dict(decision=main,sensitivity_decision=clean,layers=layers,matched_order_difference=matched,raw_sanity_max_error=a.derived['raw_sanity_max_error'],decoded_sanity_checks=a.derived['decoded_sanity_checks'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--preparation-only',action='store_true');args=parser.parse_args();a=Audit();results={}
    try:
        freeze,selected,prep,protocol,data,pairs=preparation(a)
        for seed in ([] if args.preparation_only else ([args.seed] if args.seed else SEEDS)):results[str(seed)]=analyze_seed(a,seed,freeze,selected,prep,protocol,data,pairs)
        if args.seed is None and not args.preparation_only:
            combined=a.read(OUT/'summary.json');a.equal(combined['seeds'],list(SEEDS),'all three seeds retained');a.equal(combined['confirmed_across_three_seeds'],all(r['decision']['passed'] for r in results.values()),'conjunction of every seed decision');a.equal(combined['sensitivity_all_seeds_pass'],all(r['sensitivity_decision']['passed'] for r in results.values()),'conjunction of all sensitivity decisions');compare(a,combined['per_seed_decisions'],{s:r['decision'] for s,r in results.items()},'combined original seed decisions');compare(a,combined['per_seed_sensitivity'],{s:r['sensitivity_decision'] for s,r in results.items()},'combined sensitivity decisions')
            for seed,h in combined['result_hashes'].items():a.file(OUT/f'seed_{seed}/summary.json',h)
    except Exception as error:a.check(False,'audit exception',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.equal(sha(path),h,'input unchanged during audit/'+path)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,seeds=results,derived=a.derived,input_sha256=a.hashes,authorship='Auditor authored base training runner but neither cross-story runner nor its analysis. Verification-only exhaustive decoding/Counter/URL bootstrap utilities reused; no production math imported.',runtime=dict(device='CPU',GPU_used=False,model_forward=False,production_runner_imported=False,TEST_outputs_read=True),limitations=['Saved norm consistency is checked for every TEST case; hidden tensors/noise directions are not independently replayed for the full TEST population. DEV first-batch independent GPU replay supports implementation, not all TEST activation bytes.','Bootstrap intervals condition on the fixed TRAIN donor bank, deterministic assignment and three fixed trained models.','Role-word, answer-type and event-schema explanations remain possible; opposite order is one controlled alternative, not a unique abstract-role proof.'],timestamp_utc=datetime.now(timezone.utc).isoformat())
    result['preparation_only']=args.preparation_only;result['runtime']['TEST_outputs_read']=not args.preparation_only
    path=OUT/('preparation_verification.json' if args.preparation_only else (f'seed_{args.seed}/independent_verification.json' if args.seed else 'independent_verification.json'));path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf8');print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,first_failures=a.failures[:3],decisions={s:r['decision'] for s,r in results.items()}),ensure_ascii=False,default=str));return int(bool(a.failed))


if __name__=='__main__':raise SystemExit(main())
