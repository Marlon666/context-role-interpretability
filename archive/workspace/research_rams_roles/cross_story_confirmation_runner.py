"""Independently guarded three-seed TEST confirmation; prepare is annotation-only."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json
import time
import numpy as np
import repeat_runner as repeat
import cross_story_runner as dev
import cross_story_engine as engine
from cross_story_coverage import analyze as select_annotation_donors
from prepare_data import ROOT,dump,dump_lines,read_json,read_lines,sha
from training_runner import load_data

OUT=ROOT/'results/cross_story_confirmation'
PROTOCOL=ROOT/'cross_story_confirmation_protocol.json'
SEEDS=(17,29,43)

def test_data():
    repeat.validate_test_preparation();directory=ROOT/'data/confirmation_test'
    with np.load(directory/'encoded_test.npz',allow_pickle=False) as archive:arrays={k:archive[k].copy() for k in archive.files}
    return dict(arrays=arrays,events=read_lines(directory/'events_test.jsonl'),queries=read_lines(directory/'queries_test.jsonl'),rows=read_lines(directory/'rows_test.jsonl'))

def prepare():
    if (OUT/'preparation.json').exists():raise RuntimeError('Already prepared; no silent replacement')
    policy=read_json(PROTOCOL)
    assert sha(ROOT/'cross_story_protocol.json')==policy['dev_protocol_sha256']
    assert sha(ROOT/'cross_story_runner.py')==policy['dev_runner_sha256']
    train=load_data('train');ddata=load_data('dev');tdata=test_data()
    bank=engine.eligible_from_data(train,'train');assert bank==read_lines(ROOT/'cross_story_annotation_bank_train.jsonl')
    oldrecipients=engine.eligible_from_data(ddata,'dev');assert oldrecipients==read_lines(ROOT/'cross_story_annotation_recipients_dev.jsonl')
    _,oldselected=select_annotation_donors(oldrecipients,bank,True)
    oldcases=engine.compile_cases(oldrecipients,bank,oldselected,ddata,train)
    assert oldcases==read_lines(ROOT/'results/cross_story_dev/pairs.jsonl'),'Parameterized helper must reproduce frozen DEV case manifest exactly'
    recipients=engine.eligible_from_data(tdata,'test');stats,selected=select_annotation_donors(recipients,bank,True)
    cases=engine.compile_cases(recipients,bank,selected,tdata,train)
    present={(s['recipient_id'],s['stratum']) for s in selected}
    exclusions=[dict(recipient_pair_id=r['id'],stratum=s,reason='no_eligible_fixed_train_donor')
        for r in recipients for s in ('opposite_order','same_order') if (r['id'],s) not in present]
    overlap=read_json(ROOT/'results/causal_confirmation/overlap_sensitivity.json');assert overlap['selected_without_model_outputs'] and overlap['flagged_events']==37
    flagged={r['doc_key'] for r in overlap['records']};assert len(flagged)==37 and flagged<={e['doc_key'] for e in tdata['events']}
    for name,rows in (('eligible_recipients.jsonl',recipients),('selected_donors.jsonl',selected),('pairs.jsonl',cases),('exclusions.jsonl',exclusions)):dump_lines(OUT/name,rows)
    dump(OUT/'overlap_sensitivity.json',overlap)
    sources=[PROTOCOL,Path(__file__),ROOT/'cross_story_engine.py',ROOT/'cross_story_protocol.json',ROOT/'cross_story_runner.py',ROOT/'cross_story_coverage.py',
        ROOT/'causal_runner.py',ROOT/'training_runner.py',ROOT/'prepare_data.py',ROOT/'repeat_runner.py',ROOT/'data/prepared_manifest.json',
        ROOT/'data/confirmation_test/prepared_manifest.json',ROOT/'cross_story_annotation_bank_train.jsonl',ROOT/'results/causal_confirmation/overlap_sensitivity.json']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    outputs={name:sha(OUT/name) for name in ('eligible_recipients.jsonl','selected_donors.jsonl','pairs.jsonl','exclusions.jsonl','overlap_sensitivity.json')}
    coverage=dict(annotation_selected=stats,test_base_unordered_pairs=len(recipients),fixed_train_bank_unordered_pairs=len(bank),directed_cases=len(cases),
        excluded_unordered_strata=len(exclusions),overlap_flagged_test_events=37,overlap_flagged_directed_cases=sum(p['doc_key'] in flagged for p in cases),
        dev_helper_parity_cases=len(oldcases),canonical_source_overlap=0,selection_uses_neural_outputs=False)
    dump(OUT/'preparation.json',dict(status='CPU_PREPARED_PENDING_INDEPENDENT_AUDIT_AND_MASTER_FREEZE',created_epoch=time.time(),
        sources=hashes,outputs=outputs,coverage=coverage,test_model_forward=False,model_outputs_read=False))
    print(json.dumps(coverage),flush=True)

def validate():
    prep=read_json(OUT/'preparation.json')
    for path,digest in prep['sources'].items():assert sha(ROOT/path)==digest,path
    for path,digest in prep['outputs'].items():assert sha(OUT/path)==digest,path
    repeat.validate_test_preparation()
    return prep

def guard():
    prep=validate();selected,freeze,freeze_path=repeat.test_guard();primary=freeze['primary_selection']
    assert primary['native_layer']==2
    expected={'cross_story_confirmation_protocol_sha256':sha(PROTOCOL),'cross_story_test_preparation_sha256':sha(OUT/'preparation.json'),
        'cross_story_dev_summary_sha256':sha(ROOT/'results/cross_story_dev/summary.json'),'cross_story_dev_protocol_sha256':sha(ROOT/'cross_story_protocol.json')}
    for key,value in expected.items():assert primary[key]==value,key
    assert read_json(ROOT/'results/cross_story_dev/summary.json')['decision']['passed'],'Failed DEV cross-story gate blocks TEST'
    assert prep['created_epoch']<=freeze['created_epoch']
    current=sha(freeze_path)
    previous=[(ROOT/'results/confirmation_test/execution_manifest.json','causal_dev_freeze_sha256')]
    previous += [(ROOT/f'results/causal_confirmation/seed_{seed}/execution.json','freeze_sha256') for seed in SEEDS]
    previous += [(OUT/f'seed_{seed}/execution.json','freeze_sha256') for seed in SEEDS]
    for path,key in previous:
        if path.exists():assert read_json(path)[key]==current,('Master freeze changed after a TEST execution',str(path))
    return selected,freeze,freeze_path

def run(seed):
    selected,freeze,freeze_path=guard();rec=selected['selected'][f'full_s{seed}'];out=OUT/f'seed_{seed}'
    rdata=test_data();ddata=load_data('train');pairs=read_lines(OUT/'pairs.jsonl')
    engine.execute_cases(rdata,ddata,pairs,rec,out,dict(seed=seed,freeze_sha256=sha(freeze_path),preparation_sha256=sha(OUT/'preparation.json'),
        protocol_sha256=sha(PROTOCOL),inherited_layer=2,test_selected_on_dev=True,recipient_split='test',fixed_train_donor_bank=True))

def decision(population,policy,clean=False):
    a=population['overlap_excluded_all' if clean else 'all_eligible'];b=population['overlap_excluded_both' if clean else 'recipient_both_correct']
    am,bm=a['metrics'],b['metrics'];aci=a.get('conditional_ci95',{});bci=b.get('conditional_ci95',{})
    checks=dict(support_directions=b['count']>=policy['minimum_recipient_both_correct_directed_cases'],
        support_recipient_urls=b['recipient_source_urls']>=policy['minimum_recipient_both_correct_source_urls'],
        same_role_A_retention=bm is not None and bm['same_role_A_retention']>=policy['minimum_C_A_exact_A_retention'],
        B_gain_vs_same=bm is not None and bm['cross_minus_same_B']>=policy['minimum_C_B_minus_C_A_exact_B_rate'],
        B_gain_vs_random=bm is not None and bm['cross_minus_random_B']>=policy['minimum_C_B_minus_random_exact_B_rate'],
        all_role_margin_CI_positive=am is not None and aci.get('role_margin',[-np.inf])[0]>0,
        all_specificity_margin_CI_positive=am is not None and aci.get('specificity_margin',[-np.inf])[0]>0,
        both_B_gain_vs_random_CI_positive=bm is not None and bci.get('cross_minus_random_B',[-np.inf])[0]>0)
    return dict(passed=all(checks.values()),gates=checks)

def analyze(seed):
    guard();out=OUT/f'seed_{seed}';assert (out/'completion.json').exists()
    execution=read_json(out/'execution.json');pairs=read_lines(OUT/'pairs.jsonl');rdata=test_data();ddata=load_data('train')
    flagged={r['doc_key'] for r in read_json(OUT/'overlap_sensitivity.json')['records']}
    records,checks=engine.records_from_raw(out,pairs,rdata,ddata,execution['threshold'],flagged)
    dump_lines(out/'per_case_metrics.jsonl',records);summaries,matched=engine.summarize(records,out)
    policy=read_json(PROTOCOL)['per_seed_confirmation'];population=summaries['2']['opposite_order']
    reuse=Counter(p['donor_pair_id'] for p in pairs)
    result=dict(status='TEST_ANALYSIS_PENDING_INDEPENDENT_AUDIT',seed=seed,inherited_layer=2,layers=summaries,
        decision=decision(population,policy),overlap_sensitivity_decision=decision(population,policy,True),matched_order_difference=matched,
        decoded_sanity_checks=checks,coverage=read_json(OUT/'preparation.json')['coverage'],
        donor_reuse_histogram=dict(sorted(Counter(reuse.values()).items())),maximum_donor_reuse_directions=max(reuse.values(),default=0),
        freeze_sha256=execution['freeze_sha256'],preparation_sha256=execution['preparation_sha256'],conditional_on_fixed_train_bank=True,
        no_test_selection=True,limitations=read_json(PROTOCOL)['scientific_limits'])
    dump(out/'summary.json',result);print(json.dumps(dict(seed=seed,decision=result['decision'],sensitivity=result['overlap_sensitivity_decision'])),flush=True)

def collect():
    guard();results={seed:read_json(OUT/f'seed_{seed}/summary.json') for seed in SEEDS}
    assert len({r['freeze_sha256'] for r in results.values()})==1 and len({r['preparation_sha256'] for r in results.values()})==1
    result=dict(status='THREE_SEED_TEST_SUMMARY_PENDING_INDEPENDENT_AUDIT',seeds=list(SEEDS),
        confirmed_across_three_seeds=all(r['decision']['passed'] for r in results.values()),
        per_seed_decisions={s:r['decision'] for s,r in results.items()},
        sensitivity_all_seeds_pass=all(r['overlap_sensitivity_decision']['passed'] for r in results.values()),
        per_seed_sensitivity={s:r['overlap_sensitivity_decision'] for s,r in results.items()},
        result_hashes={str(s):sha(OUT/f'seed_{s}/summary.json') for s in SEEDS},
        limitations=read_json(PROTOCOL)['scientific_limits'],full_task_competence_reported_separately=True)
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)

def self_check():
    p=read_json(PROTOCOL)['per_seed_confirmation'];m=dict(same_role_A_retention=.75,cross_minus_same_B=.10,cross_minus_random_B=.05,role_margin=1,specificity_margin=1)
    sub=dict(count=100,recipient_source_urls=50,metrics=m,conditional_ci95={'role_margin':[.01,2],'specificity_margin':[.01,2],'cross_minus_random_B':[.01,.1]})
    population={'all_eligible':sub,'recipient_both_correct':sub,'overlap_excluded_all':sub,'overlap_excluded_both':sub}
    assert decision(population,p)['passed']
    sub['conditional_ci95']['role_margin']=[0,2];assert not decision(population,p)['passed']
    dev.self_check();print(json.dumps(dict(status='CONFIRMATION_CPU_SELF_CHECK_PASS',no_model_forward=True)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('prepare','run','analyze','collect','self-check'));parser.add_argument('--seed',type=int,choices=SEEDS);args=parser.parse_args()
    if args.phase in ('run','analyze'):
        for seed in ([args.seed] if args.seed is not None else SEEDS):{'run':run,'analyze':analyze}[args.phase](seed)
    else:{'prepare':prepare,'collect':collect,'self-check':self_check}[args.phase]()
