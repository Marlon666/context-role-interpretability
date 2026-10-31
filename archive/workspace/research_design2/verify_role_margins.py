"""Independent CPU audit of the frozen role-margin supplement.

Imports only the independent verifier's statistics/data checks, never the
experiment's metrics, dataset, engine, or role-margin analysis module.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import traceback
import numpy as np

import verify_design2 as independent

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
SPLITS = ('test','permutation','paraphrase')
SEEDS = (17,29)
ARMS = ('main_only','generic','order','source')


def method(arm,seed,spec='full'):
    return f'{arm}_s{seed}_step300_{spec}'


def plan(split):
    full = ['base']+[method(arm,seed) for seed in SEEDS for arm in ARMS]
    arms = ('main_only','source') if split == 'test' else ('main_only',)
    return full+[method(arm,seed,spec) for arm in arms for seed in SEEDS for spec in ('context_only','answer_only')], arms


def verify(a):
    saved = a.read(OUT/'role_margin_summary.json')
    prereg = a.read(OUT/'role_margin_preregistration.json')
    original_prereg = a.read(OUT/'role_margin_preregistration_initial.json')
    core = prereg['frozen']
    independent.check_hash(a,ROOT/'analyze_role_margins.py',core['source_sha256'],'frozen_supplement_source')
    independent.check_hash(a,ROOT/'metrics.py',core['metrics_sha256'],'frozen_metrics_source')
    independent.check_hash(a,ROOT/'protocol.json',core['protocol_sha256'],'frozen_primary_protocol')
    protocol = a.read(ROOT/'protocol.json')
    a.equal('statistics_seed',protocol['evaluation']['statistics_seed'],20261101)
    a.equal('statistics_draws',protocol['evaluation']['bootstrap'],5000)
    a.equal('preregistration_no_test_outputs_flag',prereg['test_outputs_present'],False)
    events = a.read(OUT/'events.jsonl','rows')
    test_events = [r for r in events if r['event'] == 'evaluation_start' and r.get('split') == 'test']
    a.check('first_test_event_present',bool(test_events))
    first_test = min(r['time'] for r in test_events)
    frozen_time = datetime.fromisoformat(prereg['frozen_at_utc']).timestamp()
    draft_time = datetime.fromisoformat(original_prereg['frozen_at_utc']).timestamp()
    a.check('final_freeze_strictly_before_first_test_inference',frozen_time < first_test)
    a.check('preserved_initial_draft_precedes_final_freeze',draft_time <= frozen_time)
    integrity = a.read(OUT/'integrity.json')
    index = a.read(OUT/'summary_index.json')
    a.equal('primary_integrity.complete',integrity,{'original_parameters_byte_identical':True,
            'test_base_replay_exact':True,'frozen_sources_data_schedules_unchanged':True})
    a.equal('primary_index_hash',integrity['summary_index_sha256'],independent.sha(OUT/'summary_index.json'))
    a.equal('supplement_metadata',saved,{'complete':True,
            'preregistration_sha256':independent.sha(OUT/'role_margin_preregistration.json'),
            'source_sha256':independent.sha(ROOT/'analyze_role_margins.py'),
            'primary_integrity_sha256':independent.sha(OUT/'integrity.json'),
            'changes_primary_decisions':False,'interpretation':core['interpretation']})
    const = independent.constants(a.read(ROOT/'dataset.py','text'))
    consumed = {}; expected_splits = {}; descriptive = {}
    for split in SPLITS:
        path = ROOT/'data'/f'{split}.jsonl'
        allrows = a.read(path,'rows');consumed[str(path.relative_to(ROOT))] = independent.sha(path)
        source_rows = [r for r in allrows if r['task'] == 'source']
        independent.verify_rows(a,source_rows,const,'semantic_source_rows.'+split)
        # Reconstruct the semantic conflict directly from the two assignments.
        rows = [r for r in source_rows if r['owner_slots'].index(r['target_slot']) != r['reporter_slots'].index(r['target_slot'])]
        a.equal(split+'.all_gold_conflict_row_count',len(rows),{'test':1296,'permutation':864,'paraphrase':288}[split])
        a.equal(split+'.all_available_option_orders',sorted({r['order'] for r in rows}),[0] if split == 'paraphrase' else [0,1,2])
        names,arms = plan(split)
        a.check(split+'.exact_model_set',set(saved['splits'][split]['means']) == set(names))
        values = {}; means = {}; invalid_counts = {}; third_winner_counts = {}
        for key in names:
            info = index['evaluations'][split][key]
            ppath = ROOT/info['predictions']
            independent.check_hash(a,ppath,info['predictions_sha256'],split+'.'+key+'.raw_hash')
            predictions = a.read(ppath,'rows');consumed[str(ppath.relative_to(ROOT))] = independent.sha(ppath)
            pi = independent.verify_predictions(a,predictions,allrows,split+'.'+key)
            value = []
            for r in rows:
                source_index = r['option_event_indices'].index(r['reporter_slots'].index(r['target_slot']))
                owner_index = r['option_event_indices'].index(r['owner_slots'].index(r['target_slot']))
                a.check(split+'.'+key+'.distinct_event_indices.'+r['id'],source_index != owner_index)
                logits = pi[r['id']]['logits']
                margin = float(logits[source_index])-float(logits[owner_index])
                a.check(split+'.'+key+'.finite_margin.'+r['id'],math.isfinite(margin))
                value.append(margin)
            array = np.asarray(value,dtype=np.float64);values[key] = array
            means[key] = independent.ratio(rows,array)
            order_means = {str(order):float(np.mean([v for r,v in zip(rows,value) if r['order'] == order]))
                           for order in sorted({r['order'] for r in rows})}
            means[key].update(mean_by_option_order=order_means,
                              range_over_option_order_means=[min(order_means.values()),max(order_means.values())])
            invalid_counts[key] = sum(pi[r['id']]['invalid'] or pi[r['id']]['tie'] for r in rows)
            third_winner_counts[key] = sum(not pi[r['id']]['invalid'] and not pi[r['id']]['tie'] and
                pi[r['id']]['pred_event_index'] not in (r['gold_events']['source'],r['gold_events']['support']) for r in rows)
        matrices = {}
        for arm in arms:
            matrices[arm] = {}
            for seed in SEEDS:
                cells = {'00':'base','11':method(arm,seed),'10':method(arm,seed,'context_only'),'01':method(arm,seed,'answer_only')}
                diffs = {}
                for left,right in (('11','00'),('10','00'),('01','00'),('10','11'),('01','11'),('01','10')):
                    diffs[left+'_minus_'+right] = independent.ratio(rows,values[cells[left]]-values[cells[right]])
                interaction = values[cells['11']]-values[cells['10']]-values[cells['01']]+values[cells['00']]
                matrices[arm][str(seed)] = {'cells':{cell:means[key] for cell,key in cells.items()},
                    'differences':diffs,'interaction_full_minus_context_minus_answer_plus_base':independent.ratio(rows,interaction)}
        expected_splits[split] = {'n_source_conflict_rows':len(rows),'bases':len({r['block_id'] for r in rows}),
                                  'families':len({r['family'] for r in rows}),'means':means,'matrices':matrices}
        a.equal('all_statistics.'+split,saved['splits'][split],expected_splits[split])
        descriptive[split] = {'selected_rows':len(rows),'models':len(names),
                              'retained_invalid_or_tie_counts':invalid_counts,'third_event_winner_counts':third_winner_counts,
                              'selection_uses_only_gold_conflict':True,
                              'means':{key:value['estimate'] for key,value in means.items()}}
        print(json.dumps({'verified_margin_split':split,'checks':a.checks,'failed':a.failed}),flush=True)
    a.check('exact_consumed_raw_input_set',set(saved['input_sha256']) == set(consumed))
    a.equal('exact_consumed_raw_input_hashes',saved['input_sha256'],consumed)
    a.hashes[str((ROOT/'verify_design2.py').resolve())] = independent.sha(ROOT/'verify_design2.py')
    a.derived.update(split_descriptions=descriptive,
                     final_freeze_utc=prereg['frozen_at_utc'],first_test_inference_utc=datetime.fromtimestamp(first_test,timezone.utc).isoformat(),
                     preserved_initial_draft_utc=original_prereg['frozen_at_utc'],
                     primary_decisions_recomputed_or_changed_by_this_supplement=False)


def finish(a):
    passed = bool(a.checks) and not a.failed and not a.missing
    result = {'status':'PASS' if passed else 'FAIL','scope':'complete_result_audit',
              'scope_detail':'Frozen descriptive role-margin supplement only; not a new primary gate or whole-study success decision.',
              'checks':a.checks,'failed_checks':a.failed,'failures':a.failures,'missing_inputs':a.missing,
              'input_sha256':a.hashes,'derived':a.derived,'verifier_sha256':independent.sha(__file__),
              'timestamp_utc':datetime.now(timezone.utc).isoformat(),
              'runtime':'CPU only; independent text/label/output reconstruction and family/base bootstrap; no experiment-module imports or model loading',
              'limitations':[
                  'The original next-token ABC logits are saved GPU observations; this audit does not rerun neural inference.',
                  'Margin equals the source-versus-experienced-event token log-probability ratio, not accuracy or calibrated probability of a correct answer.',
                  'A third option or a non-ABC token may still win; all such rows remain included when semantic gold events conflict.',
                  'BF16 quantization and changes in logit scale limit interpretation of effect magnitude.',
                  'Per-order means are descriptive; the paraphrase challenge contains only option order0.',
                  'The supplement includes stage hybrids but no Q/V or global-scale margin comparisons; it cannot establish margin-specific selectivity.',
                  'The metric was motivated by development observations and frozen before heldout test inference; it remains separate from the original primary decisions.',
                  'Few grammar families and reused paraphrase contexts limit inference beyond this synthetic construction.',
                  'Passing this audit establishes calculation consistency, not a discovered role circuit or a successful repair.']}
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'verification_role_margins.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':result['status'],'checks':a.checks,'failed':a.failed,'missing':len(a.missing),'path':str(path)},ensure_ascii=False))
    return 2 if a.missing else 0 if passed else 1


def main():
    a = independent.Audit()
    try:
        verify(a)
    except FileNotFoundError as exc:
        name = str(exc.filename or exc)
        if name not in a.missing:
            a.missing.append(name)
        a.check('required_artifact_missing',False,path=name)
    except Exception as exc:
        a.check('verifier_exception',False,error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
    return finish(a)


if __name__ == '__main__':
    raise SystemExit(main())
