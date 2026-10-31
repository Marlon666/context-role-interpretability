"""CPU-only TEST raw/task audit with separate decoder, Counter and bootstrap math.

Runner-authored secondary checks for inference outputs; independently authored
review of the task-analysis implementation. Official RAMS scorer is also rerun.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from collections import Counter
from datetime import datetime,timezone
import contextlib,importlib.util,io,json,math,re,sys,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from verify_causal import Audit as BaseAudit,compare,sha
from check_pilot_results import brute_candidates,direct_predictions,score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/confirmation_test'
DATA=ROOT/'data/confirmation_test'
SOURCE=ROOT.parent/'research_scope_review/sources/rams/RAMS_1.0c'
FREEZE_SHA='1312c0c4cab98af967464ef06b01dd439b4f620e8571fe0940e01887bfa6f2d5'
SEEDS=(17,29,43)
ARMS=('full','frozen_encoder','roleblind')


class Audit(BaseAudit):
    def near(self,x,y,name,atol=1e-10,rtol=1e-8):
        self.check(math.isfinite(float(x)) and math.isfinite(float(y)) and math.isclose(float(x),float(y),rel_tol=rtol,abs_tol=atol),name,dict(actual=float(x),expected=float(y)))


def preparation(a):
    a.file(__file__);a.file(ROOT/'verify_causal.py');a.file(ROOT/'check_pilot_results.py')
    path=ROOT/'results/causal_dev_selection_freeze.json';a.file(path,FREEZE_SHA);freeze=a.read(path);selected=a.read(ROOT/'results/repeated/selected_checkpoint_manifest.json');execution=a.read(OUT/'execution_manifest.json');summary=a.read(OUT/'summary.json');prep=a.read(DATA/'prepared_manifest.json')
    a.equal(freeze['status'],'FROZEN_BEFORE_TEST_NEURAL_INFERENCE','pre-TEST freeze status');a.file(ROOT/'results/repeated/selected_checkpoint_manifest.json',freeze['selected_checkpoint_manifest_sha256']);a.file(ROOT/'results/repeated/selected_checkpoint_manifest.json',execution['selected_checkpoint_manifest_sha256']);a.file(DATA/'prepared_manifest.json',execution['test_preparation_manifest_sha256'])
    for name,h in freeze['selection_evidence'].items():a.file(ROOT/name,h)
    for name,h in selected['source_summary_hashes'].items():a.file(name,h)
    a.file(ROOT/'analyze_test_task.py',freeze['primary_selection']['task_analysis_code_sha256']);a.file(ROOT/'confirmation_protocol.json',freeze['primary_selection']['confirmation_protocol_sha256']);a.file(ROOT/'results/causal_confirmation/preparation.json',freeze['primary_selection']['native_test_preparation_sha256'])
    a.equal(execution['causal_dev_freeze_sha256'],FREEZE_SHA,'executed actual frozen study');a.equal(summary['causal_dev_freeze_sha256'],FREEZE_SHA,'summary actual frozen study');a.check(selected['created_epoch']<freeze['created_epoch']<execution['created_epoch']<summary['completed_epoch'],'DEV lock then freeze then TEST chronology');a.check(execution['selected_on_dev'] and summary['all_selections_from_dev'] and not execution['test_threshold_search'] and not summary['test_threshold_search'],'no TEST model or threshold selection')
    expected={f'{arm}_s{seed}' for seed in SEEDS for arm in ARMS};a.equal(set(selected['selected']),expected,'all9 locked selections');a.equal(set(summary['models']),expected,'all9 TEST results')
    for name,h in prep['outputs'].items():a.file(name,h)
    a.file(SOURCE/'data/test.jsonlines',prep['source_sha256']);a.file(ROOT/'prepare_data.py',prep['base_preparation_code_sha256']);a.file(ROOT/'repeat_runner.py',prep['new_preparation_code_sha256']);a.file(ROOT/'results/repeated/preparation_manifest.json',prep['repetition_preparation_sha256']);a.check(prep['created_epoch']<freeze['created_epoch'] and not prep['test_neural_inference'],'TEST preparation annotation-only before freeze')
    arrays=a.npz(DATA/'encoded_test.npz');rows=a.read(DATA/'rows_test.jsonl',True);queries=a.read(DATA/'queries_test.jsonl',True);events=a.read(DATA/'events_test.jsonl',True)
    a.equal(len(events),871,'complete official TEST events');a.equal(len({e['source_url'] for e in events}),400,'complete TEST URL groups');a.equal(sum(len(e['gold_links']) for e in events),2023,'complete original gold Counter entries');a.equal(len(queries),3261,'all ontology queries including null');a.equal(len(rows),3277,'all TEST windows')
    return freeze,selected,execution,summary,arrays,rows,queries,events


def scorer(a):
    directory=SOURCE/'scorer'
    for name in ('scorer.py','constraints.py','scoring_utils.py','event_role_multiplicities.txt'):a.file(directory/name)
    sys.path.insert(0,str(directory));spec=importlib.util.spec_from_file_location('official_rams_test_audit',directory/'scorer.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def raw_audit(a,freeze,selected,summary,arrays,rows,queries,events):
    official=scorer(a);predictions={};metrics={};counts={};a.need=a.check
    for tag,rec in selected['selected'].items():
        arm,seed,epoch=rec['arm'],rec['seed'],rec['epoch'];etag=f'{tag}_epoch{epoch}';ev=a.read(OUT/'evaluation'/f'{etag}_test.json');compare(a,summary['models'][tag],ev,tag+'/summary equals saved evaluation')
        frozen=freeze['checkpoints_and_thresholds'][tag];a.equal((ev['arm'],ev['seed'],ev['epoch'],ev['threshold']),(arm,seed,epoch,rec['threshold']),tag+'/all choices from locked DEV');a.equal((epoch,rec['threshold'],rec['checkpoint']['sha256']),(frozen['epoch'],frozen['threshold'],frozen['checkpoint_sha256']),tag+'/exact pre-TEST snapshot binding');a.file(rec['checkpoint']['path'],rec['checkpoint']['sha256'])
        a.equal(ev['split'],'test',tag+'/TEST split');a.check(ev['threshold_grid'] is None and not ev['test_threshold_search'] and not ev['threshold_selected_on_dev'],tag+'/fixed threshold no TEST grid');a.equal(ev['state_before'],rec['checkpoint']['state_hash'],tag+'/selected state identity');a.equal(ev['state_after'],ev['state_before'],tag+'/evaluation weights immutable')
        path=OUT/'raw'/f'{etag}_test.npz';a.file(path,ev['raw_sha256']);f=a.npz(path);meta=a.read(path.with_suffix('.json'));a.equal(meta['ids'],[r['id'] for r in rows],tag+'/all raw rows exactly once');a.equal((meta['seed'],meta['split'],meta['checkpoint_state_hash']),(seed,'test',ev['state_before']),tag+'/raw provenance');a.equal(f['logits'].shape,(len(rows),512,4),tag+'/complete logits');a.check(np.isfinite(f['logits']).all(),tag+'/finite raw logits');a.check(meta['evaluation_precision']=='FP32' and meta['evaluation_batch_size']==16 and meta['unmasked_logits'],tag+'/fixed numerical evaluation')
        cp=OUT/'candidates'/f'{etag}_test_windows.jsonl';a.file(cp,ev['candidates_sha256']);saved=a.read(cp,True);a.equal([r['id'] for r in saved],meta['ids'],tag+'/all candidates aligned');candidates,loss=brute_candidates(a,f['logits'],arrays,rows,saved);a.array(f['per_row_loss'],loss,tag+'/independent PIT loss',2e-6,2e-6);a.near(ev['loss'],float(loss.mean()),tag+'/mean PIT loss',2e-6)
        a.file(OUT/'candidates'/f'{etag}_test_aggregated.jsonl',ev['aggregated_sha256']);pred=direct_predictions(candidates,queries,rec['threshold']);ours=score(pred,events);compare(a,ev['metrics']['primary'],ours,tag+'/raw Counter primary');predictions[tag]=pred;metrics[tag]=ours
        pp=OUT/'predictions'/f'{etag}_test_official.jsonl';a.file(pp,ev['prediction_sha256']);rows_saved=a.read(pp,True);a.equal([r['doc_key'] for r in rows_saved],[e['doc_key'] for e in events],tag+'/all official records')
        for r in rows_saved:
            actual=Counter()
            for group in r['predictions']:
                for span in group[1:]:actual[(tuple(group[0]),tuple(span[:2]),span[2])]+=1
            a.equal(actual,pred.get(r['doc_key'],Counter()),tag+'/independent decoded official Counter')
        args=SimpleNamespace(gold_file=str(SOURCE/'data/test.jsonlines'),pred_file=str(pp),ontology_file=str(SOURCE/'scorer/event_role_multiplicities.txt'),reuse_gold_format=False)
        with contextlib.redirect_stdout(io.StringIO()):official_result=official.Scorer(args).evaluate(constrained_decoding=False)
        for field in ('precision','recall','f1'):a.near(official_result['metrics'][field]/100,ours[field],tag+'/fresh official scorer/'+field)
        compare(a,ev['official_reconciliation']['independent_fraction'],ours,tag+'/saved official reconciliation');a.check(ev['official_reconciliation']['matched'] and not ev['official_reconciliation']['constrained_decoding'],tag+'/scorer no second constraint filtering')
        event_rows=[]
        for e in events:
            gold=Counter((tuple(e['trigger']),tuple(x['span']),x['role']) for x in e['gold_links']);guess=pred.get(e['doc_key'],Counter());event_rows.append((sum((gold&guess).values()),sum(guess.values()),sum(gold.values())))
        counts[tag]=np.asarray(event_rows,dtype=np.int64)
    a.derived['primary_by_model']=metrics
    return predictions,counts


def overlap(a,events):
    path=ROOT/'results/causal_confirmation/overlap_sensitivity.json';record=a.read(path);prep=a.read(ROOT/'results/causal_confirmation/preparation.json');a.file(path,prep['overlap_sha256']);train=a.read(ROOT/'data/events_train.jsonl',True)
    def normalized(e):return re.sub(r'\W+',' ',' '.join(w for sentence in e['sentences'] for w in sentence).casefold()).split()
    bank=set()
    for e in train:
        tokens=normalized(e);bank.update(tuple(tokens[i:i+25]) for i in range(max(0,len(tokens)-24)))
    expected=[]
    for e in events:
        tokens=normalized(e)
        for i in range(max(0,len(tokens)-24)):
            window=tuple(tokens[i:i+25])
            if window in bank:expected.append(dict(doc_key=e['doc_key'],source_url=e['source_url'],first_shared_25_words=' '.join(window)));break
    compare(a,record['records'],expected,'annotation-only25word overlap reconstruction');a.equal(record['train_shingles'],len(bank),'all TRAIN25word shingles');a.equal(len(expected),37,'predeclared37 flagged events');a.check(record['selected_without_model_outputs'],'overlap not selected by accuracy');return {r['doc_key'] for r in expected}


def analysis(a,events,queries,predictions,counts,flagged):
    saved=a.read(OUT/'task_analysis.json');populations={}
    for name,ix in [('all_official',np.arange(len(events))),('overlap_excluded',np.asarray([i for i,e in enumerate(events) if e['doc_key'] not in flagged]))]:
        urls=sorted({events[i]['source_url'] for i in ix});lookup={u:i for i,u in enumerate(urls)};gid=np.asarray([lookup[events[i]['source_url']] for i in ix]);draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)));multiplicity=np.zeros((2000,len(urls)),np.int64);np.add.at(multiplicity,(np.repeat(np.arange(2000),len(urls)),draws.ravel()),1);weights=multiplicity[:,gid];models={};boots={}
        for tag,fullcounts in counts.items():
            cc=fullcounts[ix];totals=cc.sum(0);sample=weights@cc;a.check(np.all(sample[:,1]+sample[:,2]>0),name+'/'+tag+'/nonzero bootstrap denominators');bf=2*sample[:,0]/(sample[:,1]+sample[:,2]);boots[tag]=bf;models[tag]=dict(correct=int(totals[0]),predicted=int(totals[1]),gold=int(totals[2]),f1=float(2*totals[0]/(totals[1]+totals[2])),ci95=np.quantile(bf,[.025,.975]).tolist())
        contrasts={}
        for seed in SEEDS:
            f,b=f'full_s{seed}',f'roleblind_s{seed}';contrasts[f'full_minus_roleblind_s{seed}']=dict(difference=models[f]['f1']-models[b]['f1'],ci95=np.quantile(boots[f]-boots[b],[.025,.975]).tolist())
        averages={}
        for arm in ARMS:
            tags=[f'{arm}_s{s}' for s in SEEDS];vs=[models[t]['f1'] for t in tags];samples=sum(boots[t] for t in tags)/3;averages[arm]=dict(mean_f1=float(np.mean(vs)),seed_range=[min(vs),max(vs)],example_bootstrap_ci95=np.quantile(samples,[.025,.975]).tolist())
        populations[name]=dict(events=len(ix),source_urls=len(urls),models=models,contrasts=contrasts,three_fixed_seed_means=averages)
    compare(a,saved['populations'],populations,'whole official/overlap task Counter and paired URL bootstrap')
    main=populations['all_official'];gates={str(seed):dict(full_f1_at_least_40=main['models'][f'full_s{seed}']['f1']>=.4,full_roleblind_gap_at_least_10=main['contrasts'][f'full_minus_roleblind_s{seed}']['difference']>=.1) for seed in SEEDS};compare(a,saved['task_gates'],gates,'per-seed fixed task gates');a.equal(saved['task_all_seeds_pass'],all(all(g.values()) for g in gates.values()),'conjunction of every seed gate');a.equal(saved['overlap_flagged_events'],37,'sensitivity37');a.check(not saved['selection_on_test'],'no TEST-driven selection')
    bydoc={e['doc_key']:e for e in events}
    for tag,pred in predictions.items():
        categories=Counter()
        for q in queries:
            g=Counter(map(tuple,q['gold_spans']));p=Counter()
            for (_,span,role),n in pred.get(q['doc_key'],Counter()).items():
                if role==q['role']:p[span]+=n
            if not g:kind='null_correct' if not p else 'null_false_positive'
            elif p==g:kind='positive_exact_counter'
            elif not p:kind='positive_empty_miss'
            else:
                correct=bool(p&g);other={tuple(x['span']) for x in bydoc[q['doc_key']]['gold_links'] if x['role']!=q['role']};partial=any(s<=b and a<=e for s,e in p for a,b in g)
                if not correct and set(p)<=other:kind='positive_only_other_role_gold'
                elif not correct and partial:kind='positive_partial_overlap'
                else:kind='positive_other'
            categories[kind]+=1
        compare(a,saved['error_breakdown'][tag]['counts'],dict(categories),tag+'/mutually exclusive error categories');a.equal(saved['error_breakdown'][tag]['total_queries'],len(queries),tag+'/all query error categories')
    a.derived.update(populations=populations,task_gates=gates,task_all_seeds_pass=all(all(v.values()) for v in gates.values()),overlap_flagged_events=len(flagged))


def main():
    a=Audit()
    try:
        freeze,selected,execution,summary,arrays,rows,queries,events=preparation(a);predictions,counts=raw_audit(a,freeze,selected,summary,arrays,rows,queries,events);flagged=overlap(a,events);analysis(a,events,queries,predictions,counts,flagged)
    except Exception as error:a.check(False,'audit exception',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.equal(sha(path),h,'inputs unchanged during audit/'+path)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,derived=a.derived,input_sha256=a.hashes,authorship='Inference runner author secondary raw audit; independently authored verification of root task analyzer. Separate brute-force/Counter/URL-multiplicity math, plus fresh official scorer. Not an independent-author review of the training/inference runner.',runtime=dict(device='CPU',GPU_used=False,model_forward=False,production_runner_imported=False,official_scorer_executed=True,TEST_outputs_read=True),limitations=['Endpoint checkpoint/raw identities checked, not an independent transformer forward replay.','Intervals are source-URL uncertainty conditional on the three fixed trained models, not training-seed-population intervals.','Full task TEST competence is separate from native/cross-story intervention success and does not establish a causal interpretation by itself.'],timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'verification_test_task.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf8');print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,first_failures=a.failures[:3],task_gates=a.derived.get('task_gates'),models=a.derived.get('primary_by_model')),ensure_ascii=False,default=str));return int(bool(a.failed))


if __name__=='__main__':raise SystemExit(main())
