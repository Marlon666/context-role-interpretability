"""Prospectively fixed CPU analysis. No model/torch/training imports.

Reuses audited generic statistics from the previous study, whose source hash is
included in this study's analysis freeze. New quartet arithmetic and all gates
are defined here and follow this study's prospectively fixed protocols.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'research_context_training'
spec = importlib.util.spec_from_file_location('audited_context_statistics', PREVIOUS / 'analyze_results.py')
stats = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stats
spec.loader.exec_module(stats)
np = stats.np
Reader, Bootstrap, Natural = stats.Reader, stats.Bootstrap, stats.Natural
average, sha, dump = stats.average, stats.sha, stats.dump
SEEDS = (17, 29, 43)
ARMS = ('response_only', 'context_CE', 'context_CE_plus_correspondence')
POLICIES = ('random', 'hard')
CONDITIONS = ('baseline', 'gate0', 'random_norm_101', 'random_norm_202',
              'blind_context_mean', 'uniform_context', 'restore_original', 'baseline_replay')
QCONDITIONS = ('baseline', 'gate0', 'blind_context_mean', 'uniform_context')
RESULTS = ROOT / 'results'
DRAWS, BOOT_SEED = 5000, 20261106


class Correspondence(stats.Correspondence):
    def __init__(self, quartets, margins, banks):
        self.quartets = quartets
        self.scores = np.asarray(margins, dtype=np.float64).reshape(len(quartets), 4)
        assert np.isfinite(self.scores).all()
        self.stats, self.interactions, self.values = {}, {}, {}
        for p in POLICIES:
            ix = [i for i, q in enumerate(quartets) if q['policy'] == p]
            s = self.scores[ix]
            interaction = (s[:, 0]-s[:, 2])-(s[:, 1]-s[:, 3])
            value = (interaction > 0).astype(float)+.5*(interaction == 0)
            self.interactions[p], self.values[p] = interaction, value
            self.stats[p] = dict(quartet_accuracy=banks[p].mean(value),
                                 mean_interaction=banks[p].mean(interaction),
                                 tie_rate=banks[p].mean(interaction == 0))


def source_hashes():
    paths = [ROOT/n for n in ('analyze_results.py', 'protocol.json', 'causal_protocol.json',
                              'engine.py', 'training_runner.py', 'data/prepared_manifest.json')]
    paths.append(PREVIOUS/'analyze_results.py')
    return {str(p.resolve()): sha(p) for p in paths}


def freeze():
    path = ROOT/'analysis_freeze.json'
    current = source_hashes()
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert old['sources'] == current
        return old
    assert not (RESULTS/'execution_manifest.json').exists()
    assert not list((RESULTS/'predictions').glob('*.jsonl'))
    out = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), sources=current,
               draws=DRAWS, seed=BOOT_SEED,
               scope='Before new fusion training/predictions; previous test already examined; exploratory extension')
    dump(path, out)
    return out


def equivalence(value):
    return value['ci95'][0] >= -.02 and value['ci95'][1] <= .02


def gain_check(contrast):
    v = contrast['fixed_seed_mean']['macro_f1']
    return dict(mean_gain_at_least_2pp=v['estimate'] >= .02,
                paired_CI_lower_positive=v['ci95'][0] > 0,
                no_seed_reversal_over_1pp=all(contrast['seeds'][str(s)]['metrics']['macro_f1']['estimate'] >= -.01 for s in SEEDS))


def decisions(result):
    aux = ARMS[2]
    qc = result['quartet_fixed_seed_mean']['test'][aux]
    checks = {}
    for p in POLICIES:
        e = qc['baseline']['membership'][p]['quartet_accuracy']
        gain = result['quartet_intervention_effects'][aux]['gate0']['membership'][p]['fixed_seed_mean']
        checks[p+'_accuracy_floor'] = e['estimate'] >= .75
        checks[p+'_CI_above_chance'] = e['ci95'][0] > .5
        checks[p+'_every_seed_above_chance'] = all(result['quartets']['test'][f'{aux}_s{s}']['baseline']['membership'][p]['quartet_accuracy']['estimate'] > .5 for s in SEEDS)
        checks[p+'_context_gain'] = gain['estimate'] >= .20 and gain['ci95'][0] > 0
    checks['exact_gate0_invariance'] = result['engineering']['gate0_all_quartet_logits_exact']
    auxpass = all(checks.values())
    contrasts = result['natural_contrasts']['test']
    positive = gain_check(contrasts['context_CE_minus_response_only'])
    positive['actual_context_CE_benefit_over_blind'] = result['mechanism_fixed_seed_mean']['context_CE']['blind_context_mean']['ce_cost']['ci95'][0] > 0
    useful = gain_check(contrasts[aux+'_minus_context_CE'])
    useful['auxiliary_learning'] = auxpass
    useful['actual_context_CE_benefit_over_blind'] = result['mechanism_fixed_seed_mean'][aux]['blind_context_mean']['ce_cost']['ci95'][0] > 0
    # Conservative operationalization of "not harmed beyond2points": establish noninferiority.
    useful['noninferior_to_response_only_2pp'] = contrasts[aux+'_minus_response_only']['fixed_seed_mean']['macro_f1']['ci95'][0] >= -.02
    hist = contrasts['response_only_minus_historical_response_only']['fixed_seed_mean']['macro_f1']
    dis = dict(auxiliary_learning=auxpass,
               response_only_at_least_70=result['natural_fixed_seed_mean']['test']['response_only']['macro_f1']['estimate'] >= .70,
               historical_response_only_noninferiority=hist['ci95'][0] >= -.02,
               full_vs_gate0_equivalent=equivalence(result['mechanism_fixed_seed_mean'][aux]['gate0']['macro_f1_loss']),
               full_vs_blind_equivalent=equivalence(result['mechanism_fixed_seed_mean'][aux]['blind_context_mean']['macro_f1_loss']),
               full_vs_independent_RO_equivalent=equivalence(contrasts[aux+'_minus_response_only']['fixed_seed_mean']['macro_f1']))
    out = {name: dict(passed=all(values.values()), conditions=values) for name, values in (
        ('auxiliary_learning', checks), ('positive_context_use_route', positive),
        ('auxiliary_usefulness_route', useful), ('bounded_dissociation_route', dis))}
    out['historical_baseline_status'] = ('NONINFERIOR_ESTABLISHED' if hist['ci95'][0] >= -.02 else
                                         'DEFICIT_OVER_2PP_SUPPORTED' if hist['ci95'][1] < -.02 else 'NONINFERIORITY_NOT_ESTABLISHED')
    out['scope'] = 'Local planning thresholds, not official CS230 numeric grading standards. Auxiliary alone cannot pass the project gate.'
    out['strong_project_evidence_route_passed'] = any(out[k]['passed'] for k in ('positive_context_use_route', 'auxiliary_usefulness_route', 'bounded_dissociation_route'))
    return out


def self_check():
    rows = [dict(id=str(i), label=i % 2, group=i//2) for i in range(8)]
    b = Bootstrap([r['group'] for r in rows], draws=100, seed=BOOT_SEED)
    good = Natural(rows, np.array([[0, 2*r['label']-1] for r in rows]), b)
    assert good.metrics['macro_f1'].value == 1
    assert np.all((good.metrics['macro_f1']-good.metrics['macro_f1']).draws == 0)
    q = [dict(id=p+str(i), policy=p) for p in POLICIES for i in range(3)]
    qb = {p: Bootstrap([x['id'] for x in q if x['policy'] == p], draws=100, seed=BOOT_SEED) for p in POLICIES}
    # Large differing reply scores must yield EXACT zero after same-response subtraction.
    cs = Correspondence(q, np.tile([1e8, .1, 1e8, .1], len(q)), qb)
    assert all(np.all(cs.interactions[p] == 0) for p in POLICIES)
    pos = Correspondence(q, np.tile([1, 0, 0, 1], len(q)), qb)
    assert all(pos.stats[p]['quartet_accuracy'].value == 1 for p in POLICIES)
    assert equivalence(dict(ci95=[-.019, .019]))
    assert not equivalence(dict(ci95=[-.021, .019]))
    return dict(status='PASS', scope='CPU synthetic statistics and exact quartet tie fixtures')


def analyze():
    reader = Reader()
    frozen = reader.json(ROOT/'analysis_freeze.json')
    assert frozen['sources'] == source_hashes()
    p = reader.json(ROOT/'protocol.json')
    integrity = reader.json(RESULTS/'integrity.json')
    assert integrity['status'] == 'PASS'
    locked = reader.json(RESULTS/'final_checkpoint_manifest.json')
    out = dict(created_utc=datetime.now(timezone.utc).isoformat(), natural={}, natural_fixed_seed_mean={},
               quartets={}, quartet_fixed_seed_mean={}, natural_contrasts={}, mechanisms={},
               mechanism_fixed_seed_mean={}, quartet_intervention_effects={}, training={},
               bootstrap={}, engineering=dict(gate0_all_quartet_logits_exact=True, blind_all_quartet_logits_exact=True))
    nat, qs, rows, quartets, banks, qbanks = {}, {}, {}, {}, {}, {}
    for split in ('val', 'test'):
        rows[split] = reader.jsonl(Path(p['data_root'])/f'natural_{split}.jsonl')
        quartets[split] = reader.jsonl(Path(p['data_root'])/f'quartets_{split}.jsonl')
        flat = [r for q in quartets[split] for r in q['rows']]
        banks[split] = Bootstrap([r['group'] for r in rows[split]], draws=DRAWS, seed=BOOT_SEED)
        qbanks[split] = {pol: Bootstrap([q['id'] for q in quartets[split] if q['policy'] == pol], draws=DRAWS, seed=BOOT_SEED) for pol in POLICIES}
        out['bootstrap'][split] = dict(natural=banks[split].metadata(), quartets={pol:b.metadata() for pol,b in qbanks[split].items()})
        nat[split], qs[split], out['natural'][split], out['quartets'][split] = {}, {}, {}, {}
        for arm in ARMS:
            for s in SEEDS:
                tag = f'{arm}_s{s}'
                raw = stats.aligned_predictions(reader, rows[split], RESULTS/'predictions'/f'{tag}_{split}_natural.jsonl')
                n = nat[split][tag] = Natural(rows[split], raw['empathy'], banks[split])
                out['natural'][split][tag] = n.json()
                qs[split][tag], out['quartets'][split][tag] = {}, {}
                for condition in (QCONDITIONS if split == 'test' else ('baseline',)):
                    suffix = '' if condition == 'baseline' else '_'+condition
                    raw = stats.aligned_predictions(reader, flat, RESULTS/'predictions'/f'{tag}_{split}_correspondence{suffix}.jsonl')
                    qheads = {h:Correspondence(quartets[split], raw[h][:,1]-raw[h][:,0], qbanks[split]) for h in ('empathy', 'membership')}
                    qs[split][tag][condition] = qheads
                    out['quartets'][split][tag][condition] = {h:v.json(h) for h,v in qheads.items()}
                    if condition in ('gate0', 'blind_context_mean'):
                        for h in qheads:
                            arr = raw[h].reshape(-1,4,2)
                            exact = np.array_equal(arr[:,0],arr[:,2]) and np.array_equal(arr[:,1],arr[:,3])
                            key = 'gate0_all_quartet_logits_exact' if condition == 'gate0' else 'blind_all_quartet_logits_exact'
                            out['engineering'][key] &= exact
        out['natural_fixed_seed_mean'][split] = {a:{k:average(nat[split][f'{a}_s{s}'].metrics[k] for s in SEEDS).json() for k in n.metrics} for a in ARMS}
        out['quartet_fixed_seed_mean'][split] = {a:{c:{h:{pol:{k:average(qs[split][f'{a}_s{s}'][c][h].stats[pol][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for pol in POLICIES} for h in ('empathy','membership')} for c in (QCONDITIONS if split == 'test' else ('baseline',))} for a in ARMS}
        out['natural_contrasts'][split] = {f'{left}_minus_{right}':stats.fixed_seed_contrast({s:nat[split][f'{left}_s{s}'] for s in SEEDS}, {s:nat[split][f'{right}_s{s}'] for s in SEEDS}) for left,right in ((ARMS[1],ARMS[0]), (ARMS[2],ARMS[1]), (ARMS[2],ARMS[0]))}
    historical = {}
    for s in SEEDS:
        path = reader.record(Path(p['old_root'])/'results'/f'predictions_response_only_{s}.csv')
        with path.open(encoding='utf-8', newline='') as f:
            records = list(csv.DictReader(f))
        lookup = {r['pair']:r for r in records}
        assert len(lookup) == len(records) == len(rows['test'])
        margins = []
        for row in rows['test']:
            r = lookup[row['pair']]
            assert int(r['label']) == row['label'] and int(r['group']) == row['group']
            margins.append(float(r['margin']))
        historical[s] = Natural(rows['test'], np.column_stack([np.zeros(len(margins)), margins]), banks['test'])
    out['historical_response_only'] = {str(s):v.json() for s,v in historical.items()}
    out['natural_contrasts']['test']['response_only_minus_historical_response_only'] = stats.fixed_seed_contrast({s:nat['test'][f'response_only_s{s}'] for s in SEEDS}, historical)
    mechanisms = {}
    for a in ARMS:
        for s in SEEDS:
            tag = f'{a}_s{s}'
            record = reader.json(RESULTS/'training'/f'{tag}.json')
            assert record['complete'] and record['steps'] == 400 and len(record['training']) == 400
            assert record['checkpoint_sha256'] == locked['checkpoints'][tag]['sha256'] and not record['selected_on_test']
            out['training'][tag] = dict(dev=record['dev'], seconds=record['seconds'], loss_windows=[dict(end=end, **{k:float(np.mean([r[k] for r in record['training'][end-100:end]])) for k in ('main_loss','aux_loss','combined_loss')}) for end in (100,200,300,400)])
            arrays = reader.npz(RESULTS/'mechanism'/f'{tag}.npz')
            meta = reader.json(RESULTS/'mechanism'/f'{tag}.json')
            assert [r['id'] for r in meta['rows']] == [r['id'] for r in rows['test']]
            assert set(arrays) == {f'{c}__{h}_logits' for c in CONDITIONS for h in ('empathy','membership')}
            assert all(meta['checks'].values())
            for c in ('restore_original','baseline_replay'):
                for h in ('empathy','membership'):
                    assert np.array_equal(arrays[f'{c}__{h}_logits'],arrays[f'baseline__{h}_logits'])
            mm = mechanisms[tag] = {c:Natural(rows['test'],arrays[f'{c}__empathy_logits'],banks['test']) for c in CONDITIONS}
            out['mechanisms'][tag] = dict(conditions={c:dict(natural=mm[c].json(),effect_vs_baseline=stats.intervention_effect(mm['baseline'],mm[c])) for c in CONDITIONS}, checks=meta['checks'],
                ordinary_vs_mechanism=dict(max_logit_difference=float(np.max(np.abs(mm['baseline'].logits-nat['test'][tag].logits))),prediction_disagreements=int(np.sum(mm['baseline'].pred != nat['test'][tag].pred))))
        out['mechanism_fixed_seed_mean'][a] = {}
        for c in CONDITIONS:
            clean = {s:mechanisms[f'{a}_s{s}']['baseline'] for s in SEEDS}
            alt = {s:mechanisms[f'{a}_s{s}'][c] for s in SEEDS}
            out['mechanism_fixed_seed_mean'][a][c] = dict(
                macro_f1_loss=average(clean[s].metrics['macro_f1']-alt[s].metrics['macro_f1'] for s in SEEDS).json(),
                ce_cost=average(alt[s].metrics['cross_entropy']-clean[s].metrics['cross_entropy'] for s in SEEDS).json(),
                accuracy_loss=average(clean[s].metrics['accuracy']-alt[s].metrics['accuracy'] for s in SEEDS).json(),
                correct_to_wrong=average(banks['test'].mean(clean[s].correct & ~alt[s].correct) for s in SEEDS).json(),
                wrong_to_correct=average(banks['test'].mean(~clean[s].correct & alt[s].correct) for s in SEEDS).json())
        # Report each random control above; their predeclared mean is secondary.
        out['mechanism_fixed_seed_mean'][a]['random_controls_mean'] = {
            'macro_f1_loss':average(mechanisms[f'{a}_s{s}']['baseline'].metrics['macro_f1']-mechanisms[f'{a}_s{s}'][c].metrics['macro_f1'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json(),
            'ce_cost':average(mechanisms[f'{a}_s{s}'][c].metrics['cross_entropy']-mechanisms[f'{a}_s{s}']['baseline'].metrics['cross_entropy'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json()}
        out['quartet_intervention_effects'][a] = {c:{h:stats.fixed_aux_contrast({s:qs['test'][f'{a}_s{s}']['baseline'][h] for s in SEEDS},{s:qs['test'][f'{a}_s{s}'][c][h] for s in SEEDS}) for h in ('empathy','membership')} for c in QCONDITIONS[1:]}
    out['lexical_baselines'] = reader.json(PREVIOUS/'lexical_baselines.json')
    out['decisions'] = decisions(out)
    out['limitations'] = p['development_evidence'] | dict(construct='Human expression labels and provenance labels are not semantic context-fit labels.', methods='Existing dual encoders/crossattention/auxiliary classification/ablation; controlled application, not a novel algorithm.', intervals='Paired data bootstrap of three fixed runs; no population-of-training-seeds uncertainty or familywise guarantee.')
    out['integrity'] = dict(runner=integrity, source_frozen=True, independent_audit_required=True, self_check=self_check())
    out['consumed_hashes'] = reader.hashes
    out['analysis_source_sha256'] = sha(Path(__file__))
    dump(RESULTS/'analysis_summary.json', out)
    print(json.dumps(dict(output=str(RESULTS/'analysis_summary.json'), decisions=out['decisions']), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    elif args.freeze:
        self_check()
        print(json.dumps(freeze()))
    else:
        analyze()
