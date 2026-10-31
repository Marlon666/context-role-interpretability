"""Independent fixed TEST selection binding and official RAMS scorer review."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,sys,traceback
from verify_causal import Audit
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/confirmation_test'
SOURCE=ROOT.parent/'research_scope_review/sources/rams/RAMS_1.0c'


def main():
    a=Audit()
    try:
        a.file(__file__)
        for name in ('scorer.py','scoring_utils.py','constraints.py','event_role_multiplicities.txt'):a.file(SOURCE/'scorer'/name)
        a.file(SOURCE/'data/test.jsonlines')
        sys.path.insert(0,str(SOURCE/'scorer'))
        from scorer import Scorer
        freeze=a.read(ROOT/'results/causal_dev_selection_freeze.json')
        selected=a.read(ROOT/'results/repeated/selected_checkpoint_manifest.json')
        exe=a.read(OUT/'execution_manifest.json');summary=a.read(OUT/'summary.json')
        manifest=a.read(ROOT/'data/confirmation_test/prepared_manifest.json')
        a.file(ROOT/'results/causal_dev_selection_freeze.json',exe['causal_dev_freeze_sha256'])
        a.file(ROOT/'results/causal_dev_selection_freeze.json',summary['causal_dev_freeze_sha256'])
        a.file(ROOT/'results/repeated/selected_checkpoint_manifest.json',exe['selected_checkpoint_manifest_sha256'])
        a.file(ROOT/'results/repeated/selected_checkpoint_manifest.json',freeze['selected_checkpoint_manifest_sha256'])
        a.file(ROOT/'data/confirmation_test/prepared_manifest.json',exe['test_preparation_manifest_sha256'])
        a.file(SOURCE/'data/test.jsonlines',manifest['source_sha256'])
        a.equal(freeze['status'],'FROZEN_BEFORE_TEST_NEURAL_INFERENCE','fixed pre-TEST freeze')
        a.equal(selected['status'],'ALL9_DEV_SELECTIONS_LOCKED_BEFORE_TEST','fixed nine selections')
        a.check(selected['created_epoch']<=freeze['created_epoch']<exe['created_epoch']<summary['completed_epoch'],'selection-freeze-TEST chronology')
        a.equal(exe['selected_on_dev'],True,'DEV-only checkpoint choice');a.equal(exe['test_threshold_search'],False,'no TEST threshold search')
        a.equal(summary['test_threshold_search'],False,'summary no TEST threshold search');a.equal(summary['all_selections_from_dev'],True,'summary selections DEV only')
        for path,h in selected['source_summary_hashes'].items():a.file(path,h)
        prior=a.read(ROOT/'results/repeated/independent_selection_review.json');a.equal(prior['status'],'PASS','prior independent all-nine actual checkpoint selection audit')
        a.file(ROOT/'results/repeated/independent_selection_review.json',freeze['selection_evidence']['results/repeated/independent_selection_review.json'])
        rows=a.read(ROOT/'data/confirmation_test/rows_test.jsonl',True);events=a.read(ROOT/'data/confirmation_test/events_test.jsonl',True)
        a.equal(len(rows),3277,'complete TEST model rows');a.equal(len(events),871,'complete official TEST events')
        expected={f'{arm}_s{seed}' for arm in ('full','frozen_encoder','roleblind') for seed in (17,29,43)}
        a.equal(set(summary['models']),expected,'exact nine TEST outputs');a.equal(set(selected['selected']),expected,'exact nine locked models')
        scores={}
        for tag in sorted(expected):
            rec=selected['selected'][tag];arm,seed,epoch=rec['arm'],rec['seed'],rec['epoch']
            etag=f'{tag}_epoch{epoch}_test';ev=a.read(OUT/'evaluation'/f'{etag}.json')
            a.equal(summary['models'][tag],ev,tag+'/summary exact evaluation record')
            a.equal([ev['arm'],ev['seed'],ev['epoch'],ev['split'],ev['threshold']],[arm,seed,epoch,'test',rec['threshold']],tag+'/fixed selected arm seed epoch threshold')
            a.equal(ev['threshold_grid'],None,tag+'/no TEST threshold grid');a.equal(ev['test_threshold_search'],False,tag+'/no TEST search')
            a.equal(ev['threshold_selected_on_dev'],False,tag+'/TEST runner does not rerun DEV threshold optimization')
            a.equal(ev['state_before'],rec['checkpoint']['state_hash'],tag+'/evaluated exact selected weights')
            a.equal(ev['state_after'],ev['state_before'],tag+'/evaluation weights unchanged')
            a.file(rec['checkpoint']['path'],rec['checkpoint']['sha256'])
            a.equal(freeze['checkpoints_and_thresholds'][tag],dict(epoch=epoch,threshold=rec['threshold'],checkpoint_sha256=rec['checkpoint']['sha256']),tag+'/freeze complete binding')
            raw=OUT/'raw'/f'{etag}.npz';a.file(raw,ev['raw_sha256'])
            a.equal(Path(ev['raw_path']).resolve(),raw.resolve(),tag+'/record points to correct raw file')
            meta=a.read(raw.with_suffix('.json'))
            a.equal(meta['ids'],[r['id'] for r in rows],tag+'/raw metadata includes all rows in order')
            a.equal(meta['checkpoint_state_hash'],rec['checkpoint']['state_hash'],tag+'/raw selected checkpoint state')
            a.equal([meta['seed'],meta['split'],meta['evaluation_precision'],meta['evaluation_batch_size'],meta['unmasked_logits']],
                    [seed,'test','FP32',16,True],tag+'/raw metadata fixed inference recipe')
            a.equal(meta['logit_order'],['slot0_start','slot0_end','slot1_start','slot1_end'],tag+'/raw score channels')
            pred=OUT/'predictions'/f'{etag}_official.jsonl';a.file(pred,ev['prediction_sha256'])
            lines=a.read(pred,True);a.equal([p['doc_key'] for p in lines],[e['doc_key'] for e in events],tag+'/all TEST event predictions exactly once')
            args=argparse.Namespace(gold_file=str(SOURCE/'data/test.jsonlines'),pred_file=str(pred),reuse_gold_format=False,
                                    ontology_file=str(SOURCE/'scorer/event_role_multiplicities.txt'))
            result=Scorer(args).evaluate(constrained_decoding=False)
            totals=result['role_table'][1];ours=dict(correct=int(totals['CORRECT']),predicted=int(totals['CORRECT']+totals['OVERPRED']),gold=int(totals['CORRECT']+totals['MISSING']))
            for key,value in ours.items():a.equal(ev['metrics']['primary'][key],value,tag+'/official Counter '+key)
            a.equal(ours['gold'],2023,tag+'/complete original2023 gold entries')
            for key in ('precision','recall','f1'):
                ours[key]=result['metrics'][key]/100
                a.near(ev['metrics']['primary'][key],ours[key],tag+'/fresh official '+key)
                a.near(ev['official_reconciliation']['official_percent'][key],result['metrics'][key],tag+'/recorded official '+key)
            scores[tag]=ours
        a.derived['official_test_scores']=scores
        a.derived['task_gate_by_seed']={str(seed):dict(full_f1=scores[f'full_s{seed}']['f1'],
            full_minus_roleblind=scores[f'full_s{seed}']['f1']-scores[f'roleblind_s{seed}']['f1'],
            passed=scores[f'full_s{seed}']['f1']>=.4 and scores[f'full_s{seed}']['f1']-scores[f'roleblind_s{seed}']['f1']>=.1) for seed in (17,29,43)}
    except Exception as exc:a.check(False,'review exception',dict(error=str(exc),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.file(path,h)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,derived=a.derived,
        input_sha256=a.hashes,timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent reviewer, not runner author. Verifies all9 freeze/DEV checkpoint/threshold/raw metadata/evaluation/prediction bindings and reruns official RAMS Scorer on all9 complete TEST prediction files with constrained_decoding=False.',
        runtime=dict(device='CPU',GPU_used=False,transformer_forward=False,production_modules_imported=False,official_scorer_executed=True),
        limitations=['Does not repeat full raw-logit decoding/PIT/bootstrap audit performed separately.','Fresh official scorer execution uses the original supplied RAMS reference implementation, not a new independent scoring algorithm.','Task competence and role sensitivity are not mechanism evidence.'])
    path=OUT/'independent_selection_scorer_review.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,failures=a.failures[:2],derived=a.derived),ensure_ascii=False))
    return 1 if a.failed else 0


if __name__=='__main__':raise SystemExit(main())
