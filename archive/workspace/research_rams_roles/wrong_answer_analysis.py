"""Post-hoc CPU analysis of natural-B error reproduction; frozen experiments untouched."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,os,traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/wrong_answer_analysis'
RANDOM=('random_103','random_211','random_307','random_401')
METRICS=('match_natural_B','accuracy_gold_B','null_output','same_nonempty_B_error','same_null_B_error','other_nonempty_error')
POPULATIONS=('all_eligible','natural_B_wrong','natural_B_correct','natural_both_correct',
    'natural_B_wrong_nonempty','natural_B_wrong_null','natural_B_wrong_nonempty_and_A_different',
    'natural_B_wrong_nonempty_and_reference_different')
ERROR_TYPES=('correct','null_error','overlap_boundary_error','gold_A_error','other_disjoint_error')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical_prediction(pred):
    return tuple(sorted(Counter(tuple(map(int,span)) for span in pred).items()))


def serial(counter):return [dict(span=list(span),count=int(n)) for span,n in counter]


class Analysis:
    def __init__(self):self.hashes={};self.checks=0
    def require(self,value,name):
        self.checks+=1
        if not bool(value):raise AssertionError(name)
    def file(self,path,expected=None):
        p=Path(path).resolve();digest=sha(p);self.hashes[str(p)]=digest
        if expected is not None:self.require(digest==expected,'hash mismatch: '+str(p))
        return p
    def read(self,path,lines=False):
        p=self.file(path)
        with p.open(encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()] if lines else json.load(f)


def load_dataset(a,kind,seed):
    native=kind=='native_test';test=kind!='cross_story_dev'
    base=ROOT/('results/causal_confirmation' if native else 'results/cross_story_confirmation' if test else 'results/cross_story_dev')
    directory=base/f'seed_{seed}' if test else base
    source=directory/('per_pair_metrics.jsonl' if native else 'per_case_metrics.jsonl')
    summary=a.read(directory/'summary.json');execution=a.read(directory/'execution.json')
    a.require(execution['precision']=='FP32','FP32 original execution')
    a.require(execution['layers']==[0,2,6],'fixed layer2 and endpoints')
    if native:a.require(summary['seed']==seed and summary['frozen_layer']==2,'native seed/layer')
    elif test:a.require(summary['seed']==seed,'cross TEST seed')
    pairs=a.read(base/'pairs.jsonl',True)
    event_path=ROOT/('data/confirmation_test/events_test.jsonl' if test else 'data/events_dev.jsonl')
    events={e['doc_key']:e for e in a.read(event_path,True)}
    a.file(source)
    audit_path=directory/'independent_verification.json'
    if not audit_path.exists() and not native:audit_path=base/'independent_verification.json'
    audit_status='not_yet_available'
    if audit_path.exists():
        audited=a.read(audit_path);a.require(audited['status']=='PASS','source experiment audit must PASS when available')
        a.require(str(source.resolve()) in audited['input_sha256'],'audit must cover exact input metric file')
        a.file(source,audited['input_sha256'][str(source.resolve())]);audit_status='PASS_exact_metric_hash'
    else:
        a.require(kind=='cross_story_test','native TEST and cross DEV require completed independent audit')
    byindex=defaultdict(dict)
    with source.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['layer']!=2:continue
            i=int(r['pair_index']);p=pairs[i]
            a.require(r['id']==p['id'],'case identity alignment')
            if native:
                a.require(r['condition'] not in byindex[i],'unique native condition')
                byindex[i][r['condition']]=r
            else:
                a.require(not byindex[i],'unique cross-story layer2 case')
                byindex[i]=r
    a.require(set(byindex)==set(range(len(pairs))),'complete original case index coverage')
    names=execution['conditions'];target='query' if native else 'cross_role';reference='natural_a' if native else 'same_role'
    result=[]
    for i,p in enumerate(pairs):
        r=byindex[i];conditions=r if native else r['conditions']
        a.require(set(conditions)==set(names),'complete conditions')
        predictions={name:canonical_prediction(v['prediction']) for name,v in conditions.items()}
        ga,gb=canonical_prediction([p['gold_a']]),canonical_prediction([p['gold_b']]);na,nb=predictions['natural_a'],predictions['natural_b']
        correct=nb==gb;both=correct and na==ga;empty=not nb
        a.require(p['capacity']==1,'actual eligible population is one span')
        a.require(all(sum(n for _,n in value)<=1 for value in predictions.values()),'complete outputs obey one-span capacity')
        e=events[p['doc_key']];sentence=e['word_sentence_ids'];tr=e['trigger']
        a.require(sentence[tr[0]]==sentence[tr[1]],'trigger lies within one sentence')
        a.require(sentence[p['gold_b'][0]]==sentence[p['gold_b'][1]],'goldB lies within one sentence')
        relation='same_sentence' if sentence[tr[0]]==sentence[p['gold_b'][0]] else 'cross_sentence'
        if correct:error_type='correct'
        elif empty:error_type='null_error'
        elif any(max(span[0],p['gold_b'][0])<=min(span[1],p['gold_b'][1]) for span,_ in nb):error_type='overlap_boundary_error'
        elif nb==ga:error_type='gold_A_error'
        else:error_type='other_disjoint_error'
        url=p['source_url'] if native else p['canonical_source_url']
        if native:
            for name,row in r.items():
                a.require(row['source_url']==url and row['seed']==seed,'native metadata identity')
                a.require(row['both_correct']==both,'saved conditioning matches recomputed Counters')
                a.require(row['donor_exact']==(predictions[name]==gb),'saved B correctness matches Counter')
                a.require(row['donor_natural_match']==(predictions[name]==nb),'saved naturalB match agrees complete Counter')
        else:
            a.require(r['source_url']==url and r['natural_both_correct']==both,'cross case source/conditioning')
            for name,row in conditions.items():a.require(row['B_exact']==(predictions[name]==gb),'saved cross B correctness matches Counter')
        scores={}
        for name,pred in predictions.items():
            match=pred==nb;accuracy=pred==gb
            scores[name]=np.asarray([match,accuracy,not pred,not correct and not empty and match,
                not correct and empty and not pred,bool(pred) and not accuracy and not match],float)
        scores['random_mean']=np.mean([scores[name] for name in RANDOM],axis=0)
        result.append(dict(id=p['id'],pair_index=i,doc_key=p['doc_key'],source_url=url,
            recipient_pair_id=p.get('recipient_pair_id',f'{p["doc_key"]}::{"|".join(sorted((p["role_a"],p["role_b"])))}::w{p["window_index"]}'),
            directed_recipient_id=p.get('directed_recipient_id',p['id']),stratum=p.get('stratum','same_story'),
            role_direction=p['role_a']+'=>'+p['role_b'],gold_B_sentence_relation=relation,natural_B_error_type=error_type,
            natural_B_correct=correct,natural_A_correct=na==ga,natural_B_null=empty,natural_both_correct=both,
            natural_A_equals_natural_B=na==nb,reference_equals_natural_B=predictions[reference]==nb,
            predictions=predictions,gold_a=ga,gold_b=gb,scores=scores))
    provenance=dict(kind=kind,seed=seed,layer=2,threshold=execution['threshold'],target_condition=target,reference_condition=reference,
        source_metric_file=str(source),original_independent_audit=audit_status,source_URL_definition='original source_url, as in frozen native analysis' if native else 'canonical_source_url, as in frozen cross-story analysis')
    return result,names+['random_mean'],target,reference,provenance


def vectors(records,names,target,reference):
    labels=[name+'/'+metric for name in names for metric in METRICS]
    data=np.array([[v for name in names for v in r['scores'][name]] for r in records],float)
    contrasts=[]
    for baseline in ('natural_a',reference,'random_mean'):
        if baseline not in contrasts:contrasts.append(baseline)
    for baseline in contrasts:
        for metric in ('match_natural_B','accuracy_gold_B','same_nonempty_B_error','same_null_B_error'):
            j=METRICS.index(metric);data=np.column_stack((data,[r['scores'][target][j]-r['scores'][baseline][j] for r in records]))
            labels.append(target+'_minus_'+baseline+'/'+metric)
    return data,labels


def population(records,names,target,reference):
    if not records:return dict(directed_cases=0,source_URLs=0,events=0,unordered_recipient_pairs=0,unique_directed_recipient_questions=0,statistics=None)
    data,labels=vectors(records,names,target,reference);urls=sorted({r['source_url'] for r in records});lookup={url:i for i,url in enumerate(urls)}
    groups=np.asarray([lookup[r['source_url']] for r in records]);sums=np.zeros((len(urls),data.shape[1]));np.add.at(sums,groups,data)
    sizes=np.bincount(groups,minlength=len(urls));draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)))
    draws_count=np.zeros((2000,len(urls)),np.int32);np.add.at(draws_count,(np.repeat(np.arange(2000),len(urls)),draws.ravel()),1)
    samples=(draws_count@sums)/(draws_count@sizes)[:,None];means=data.mean(0);counts=data.sum(0)
    stats={label:dict(mean=float(means[j]),numerator_sum=float(counts[j]),denominator_directed_cases=len(records),
        ci95=np.quantile(samples[:,j],[.025,.975]).tolist()) for j,label in enumerate(labels)}
    return dict(directed_cases=len(records),source_URLs=len(urls),events=len({r['doc_key'] for r in records}),
        unordered_recipient_pairs=len({r['recipient_pair_id'] for r in records}),unique_directed_recipient_questions=len({r['directed_recipient_id'] for r in records}),
        statistics=stats,natural_B_error_type_counts=dict(Counter(r['natural_B_error_type'] for r in records)),
        role_direction_counts=dict(sorted(Counter(r['role_direction'] for r in records).items())),
        bootstrap=dict(replicates=2000,seed=1729,cluster='recipient source URL',estimand='directed-case weighted mean; sample URL clusters with replacement and retain all their cases',
            uncertainty='conditional on this trained model, existing cases and fixed donor assignment; exploratory post-hoc intervals, no multiplicity correction'))


def selector(r,name):
    wrong=not r['natural_B_correct'];nonempty=not r['natural_B_null']
    return dict(all_eligible=True,natural_B_wrong=wrong,natural_B_correct=not wrong,natural_both_correct=r['natural_both_correct'],
        natural_B_wrong_nonempty=wrong and nonempty,natural_B_wrong_null=wrong and not nonempty,
        natural_B_wrong_nonempty_and_A_different=wrong and nonempty and not r['natural_A_equals_natural_B'],
        natural_B_wrong_nonempty_and_reference_different=wrong and nonempty and not r['reference_equals_natural_B'])[name]


def write_result(kind,seed):
    a=Analysis();a.file(__file__)
    records,names,target,reference,provenance=load_dataset(a,kind,seed)
    result=dict(status='POST_HOC_EXPLORATORY_ANALYSIS',provenance=provenance,
        definitions=dict(match_natural_B='Exact complete multiset/Counter equality with the model output from its unmodified roleB question; not accuracy.',
            accuracy_gold_B='Exact complete Counter equality with the one human-labelled goldB span in the recipient story.',
            null_output='The complete output is empty; target goldB is nonempty in every eligible case.',
            same_nonempty_B_error='Natural B is wrong and nonempty, and this condition reproduces exactly that full erroneous span Counter.',
            same_null_B_error='Natural B is wrong and empty, and this condition is also empty. Report separately, not as specific entity/error copying.',
            other_nonempty_error='Condition gives a nonempty wrong Counter different from natural B.',
            random_mean='Average four fixed random controls within each directed case. Fractional numerators are sums of within-case averages, not extra independent observations.',
            sentence_stratum='Compare the HUMAN goldB span sentence to the supplied event trigger sentence, not the predicted answer sentence.',
            overlap_boundary_error='Natural-B wrong nonempty span overlaps the goldB word interval. This may be a span-boundary/granularity error, not necessarily wrong-entity reasoning.',
            gold_A_error='Natural-B wrong Counter is exactly the other labelled roleA answer.',
            other_disjoint_error='Natural-B nonempty error neither overlaps goldB nor equals goldA; not automatically an incorrect person because roles also include locations/artifacts/etc.'),
        strata={},limitations=[
            'This diagnostic was chosen after seeing the experiment, is not a frozen success gate, and does not create an independent confirmatory claim.',
            'Matching the natural-B error supports transfer of the model behavior/computation under the intervention; it does not prove literal copying of an answer or an abstract semantic variable.',
            'Joint empty outputs are separated from nonempty error reproduction. Boundary-overlap errors are separated from disjoint errors.',
            'Within a story, multiple role switches may share the same natural-B question. Source-cluster uncertainty preserves this dependence; the directed-case denominator is not a count of independent questions.',
            'Cross-story donor states come from TRAIN, and roles include more than people. Opposite/same-order cases are reported separately rather than pooled.',
            'No model, prompt, checkpoint, threshold, donor assignment or original result was modified.'])
    for stratum in sorted({r['stratum'] for r in records}):
        subset=[r for r in records if r['stratum']==stratum];blocks={}
        for sentence_relation in ('all_sentences','same_sentence','cross_sentence'):
            rr=[r for r in subset if sentence_relation=='all_sentences' or r['gold_B_sentence_relation']==sentence_relation]
            blocks[sentence_relation]={name:population([r for r in rr if selector(r,name)],names,target,reference) for name in POPULATIONS}
        blocks['error_type_diagnostics']={name:population([r for r in subset if r['natural_B_error_type']==name],names,target,reference) for name in ERROR_TYPES}
        allb=blocks['all_sentences'];a.require(allb['natural_B_wrong']['directed_cases']+allb['natural_B_correct']['directed_cases']==len(subset),'correct/wrong partitions entire population')
        a.require(allb['natural_B_wrong_nonempty']['directed_cases']+allb['natural_B_wrong_null']['directed_cases']==allb['natural_B_wrong']['directed_cases'],'empty/nonempty partitions all errors')
        result['strata'][stratum]=blocks
    for path,h in list(a.hashes.items()):a.require(sha(path)==h,'input unchanged during post-hoc analysis')
    result.update(input_sha256=a.hashes,consistency_checks=a.checks,timestamp_utc=datetime.now(timezone.utc).isoformat(),
        runtime=dict(device='CPU',GPU_used=False,model_forward=False,production_modules_imported=False))
    out=OUT/f'{kind}_seed_{seed}.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    rows=[]
    for r in records:
        rows.append({k:v for k,v in r.items() if k not in ('predictions','gold_a','gold_b','scores')}|
            dict(prediction_Counters={name:serial(p) for name,p in r['predictions'].items()},gold_A_Counter=serial(r['gold_a']),gold_B_Counter=serial(r['gold_b']),
                condition_indicators={name:dict(zip(METRICS,map(float,values))) for name,values in r['scores'].items()}))
    (OUT/f'{kind}_seed_{seed}_cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    highlights={}
    for stratum,blocks in result['strata'].items():
        highlights[stratum]={}
        for pop in ('all_eligible','natural_B_wrong','natural_B_wrong_nonempty','natural_B_wrong_null','natural_B_correct','natural_both_correct','natural_B_wrong_nonempty_and_A_different'):
            p=blocks['all_sentences'][pop];stats=p['statistics']
            highlights[stratum][pop]=dict(cases=p['directed_cases'],URLs=p['source_URLs'],
                target_match_B=None if stats is None else stats[target+'/match_natural_B'],
                target_accuracy=None if stats is None else stats[target+'/accuracy_gold_B'],
                baseline_match_B=None if stats is None else stats['natural_a/match_natural_B'],
                random_match_B=None if stats is None else stats['random_mean/match_natural_B'])
    print(json.dumps(dict(kind=kind,seed=seed,checks=a.checks,highlights=highlights),ensure_ascii=False),flush=True)
    return out


def raw_sample_verification():
    """Independent exhaustive raw decoder on fixed first16 cases of every report."""
    a=Analysis();a.file(__file__);summaries={}
    for report in sorted(OUT.glob('*_seed_*.json')):
        info=a.read(report);kind=info['provenance']['kind'];seed=info['provenance']['seed'];native=kind=='native_test';test=kind!='cross_story_dev'
        base=ROOT/('results/causal_confirmation' if native else 'results/cross_story_confirmation' if test else 'results/cross_story_dev')
        directory=base/f'seed_{seed}' if test else base;rawpath=directory/'raw/batch_00000.npz'
        metadata=a.read(rawpath.with_suffix('.json'));a.file(rawpath,metadata['sha256'])
        with np.load(rawpath,allow_pickle=False) as f:logits=f['logits'].copy();indices=f['pair_indices'].copy()
        a.require(indices.tolist()==list(range(16)),'fixed first16 raw cases, no selection by output')
        pairs=a.read(base/'pairs.jsonl',True);rows=a.read(OUT/f'{kind}_seed_{seed}_cases.jsonl',True)
        a.require(metadata['ids']==[pairs[i]['id'] for i in indices],'raw sample IDs')
        path=ROOT/('data/confirmation_test/encoded_test.npz' if test else 'data/encoded_dev.npz');a.file(path)
        with np.load(path,allow_pickle=False) as f:arr={k:f[k].copy() for k in ('start_word','end_word','word_sentence')}
        exe=a.read(directory/'execution.json');names=exe['conditions'];threshold=info['provenance']['threshold'];counter_checks=0
        for j,i in enumerate(indices):
            p=pairs[int(i)];row=rows[int(i)];a.require(row['id']==p['id'],'derived sample row ID')
            ra=p['row_a'];ss=np.flatnonzero(arr['start_word'][ra]>=0);ee=np.flatnonzero(arr['end_word'][ra]>=0)
            st,en=np.meshgrid(ss,ee,indexing='ij');valid=(st<=en)&(arr['word_sentence'][ra,st]==arr['word_sentence'][ra,en]);st,en=st[valid],en[valid]
            predictions={}
            for ci,name in enumerate(names):
                z=logits[1,ci,j].astype(float);candidates=[]
                for slot in (0,1):
                    scores=z[st,2*slot]+z[en,2*slot+1];best=int(np.argmax(scores));s,e=int(st[best]),int(en[best]);value=float(scores[best]-z[0,2*slot]-z[0,2*slot+1])
                    candidates.append((value,int(arr['start_word'][ra,s]),int(arr['end_word'][ra,e]),slot))
                candidates.sort(key=lambda x:(-x[0],x[1],x[2],x[3]));spans=[[s,e] for score,s,e,slot in candidates if score>threshold][:p['capacity']]
                predictions[name]=canonical_prediction(spans)
                a.require(serial(predictions[name])==row['prediction_Counters'][name],'independent raw complete Counter exact');counter_checks+=1
            nb=predictions['natural_b'];gb=canonical_prediction([p['gold_b']]);ga=canonical_prediction([p['gold_a']]);correct=nb==gb;empty=not nb
            a.require(row['natural_B_correct']==correct and row['natural_B_null']==empty,'raw-derived naturalB correct/null flags')
            a.require(row['natural_both_correct']==(correct and predictions['natural_a']==ga),'raw-derived bothcorrect')
            a.require(row['natural_A_equals_natural_B']==(predictions['natural_a']==nb),'raw-derived original shared output flag')
            for name,pred in predictions.items():
                expected=dict(zip(METRICS,map(float,[pred==nb,pred==gb,not pred,not correct and not empty and pred==nb,
                    not correct and empty and not pred,bool(pred) and pred!=gb and pred!=nb])))
                a.require(row['condition_indicators'][name]==expected,'independent raw reproduction/accuracy/error indicators')
        summaries[f'{kind}_seed_{seed}']=dict(fixed_directed_cases=16,complete_condition_Counters_checked=counter_checks,status='PASS')
    for path,h in list(a.hashes.items()):a.require(sha(path)==h,'raw sample inputs unchanged')
    result=dict(status='PASS',checks=a.checks,datasets=summaries,input_sha256=a.hashes,
        selection='Fixed first16 original cases, all nine conditions at frozen layer2; no correctness or effect filtering.',
        method='Independent exhaustive enumeration of every valid same-sentence start/end pair for each slot, original DEV threshold, complete Counter comparison and fresh indicator reconstruction.',
        runtime=dict(device='CPU',model_forward=False,GPU_used=False,production_modules_imported=False),timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'raw_sample_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(raw_sample_status='PASS',checks=a.checks,datasets=summaries)),flush=True)


def concise_summary():
    summary={}
    for path in sorted(OUT.glob('*_seed_*.json')):
        d=json.loads(path.read_text(encoding='utf-8'));target=d['provenance']['target_condition'];values={}
        for stratum,blocks in d['strata'].items():
            values[stratum]={}
            for relation in ('all_sentences','same_sentence','cross_sentence'):
                allpop=blocks[relation]['all_eligible'];wrong=blocks[relation]['natural_B_wrong_nonempty'];p=allpop['statistics'];w=wrong['statistics']
                values[stratum][relation]=dict(eligible_directions=allpop['directed_cases'],eligible_source_URLs=allpop['source_URLs'],
                    natural_B_gold_span_recall=None if p is None else p['natural_b/accuracy_gold_B'],
                    intervention_accuracy=None if p is None else p[target+'/accuracy_gold_B'],
                    entire_output_matches_natural_B=None if p is None else p[target+'/match_natural_B'],
                    nonempty_B_error_directions=wrong['directed_cases'],nonempty_B_error_source_URLs=wrong['source_URLs'],
                    nonempty_B_error_reproduction=None if w is None else w[target+'/match_natural_B'],
                    nonempty_B_error_repair=None if w is None else w[target+'/accuracy_gold_B'],
                    random_error_reproduction=None if w is None else w['random_mean/match_natural_B'])
            values[stratum]['error_types']={name:dict(directions=v['directed_cases'],source_URLs=v['source_URLs'],
                reproduction=None if v['statistics'] is None else v['statistics'][target+'/match_natural_B']) for name,v in blocks['error_type_diagnostics'].items()}
        summary[path.stem]=values
    out=dict(status='POST_HOC_EXPLORATORY',reports=summary,
        recall_definition='Because every eligible directed case has one nonempty human goldB span, exact natural-B accuracy equals goldB span recall in this restricted paired population. This is NOT complete-task RAMS recall.',
        sentence_definition='Sentence of human goldB relative to supplied trigger; no claim about why cross-sentence cases differ.')
    (OUT/'concise_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--include-cross-test',action='store_true');parser.add_argument('--cross-test-only',action='store_true');parser.add_argument('--raw-sample-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.raw_sample_only:
        raw_sample_verification();concise_summary();return
    targets=[] if args.cross_test_only else [('native_test',s) for s in (17,29,43)]+[('cross_story_dev',17)]
    if args.include_cross_test or args.cross_test_only:targets += [('cross_story_test',s) for s in (17,29,43)]
    outputs=[]
    try:
        for kind,seed in targets:outputs.append(write_result(kind,seed))
    except Exception as exc:
        (OUT/'analysis_failure.json').write_text(json.dumps(dict(error=str(exc),traceback=traceback.format_exc()),indent=2)+'\n',encoding='utf-8')
        raise
    index=dict(status='POST_HOC_EXPLORATORY_ANALYSIS',script_sha256=sha(__file__),
        reports={p.name:sha(p) for p in sorted(OUT.glob('*_seed_*.json'))},
        note='Derived exploratory results only; original protocols, data, outputs and predeclared decisions are unchanged.',
        timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'analysis_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    concise_summary()


if __name__=='__main__':main()
