"""Paired TRAIN-held-out analysis of context-feature transfer; CPU only.

Frozen before this study's new neural outputs. This is an exploratory extension:
the old test data/results have already informed earlier research iterations.
The positive-control main head predicts provenance, never human empathy labels.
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
spec = importlib.util.spec_from_file_location('transfer_audited_statistics', PREVIOUS/'analyze_results.py')
stats = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stats
spec.loader.exec_module(stats)
np = stats.np
Reader, Bootstrap, Natural = stats.Reader, stats.Bootstrap, stats.Natural
average, sha, dump = stats.average, stats.sha, stats.dump
SEEDS = (17, 29, 43)
EMPATHY_ARMS = ('response_only', 'transfer_main', 'transfer_retain')
ARMS = EMPATHY_ARMS + ('pairing_control',)
POLICIES = ('random', 'hard')
CONDITIONS = ('baseline', 'gate0', 'random_norm_101', 'random_norm_202',
              'blind_context_mean', 'initial_h', 'restore_original', 'baseline_replay')
QCONDITIONS = ('baseline', 'gate0', 'blind_context_mean', 'initial_h')
RESULTS = ROOT/'results'
DRAWS, BOOT_SEED = 5000, 20261110


class Correspondence(stats.Correspondence):
    def __init__(self, quartets, logits, banks):
        self.quartets = quartets
        logits = np.asarray(logits, dtype=np.float64)
        assert logits.shape == (4*len(quartets), 2) and np.isfinite(logits).all()
        self.scores = (logits[:,1]-logits[:,0]).reshape(len(quartets), 4)
        self.stats, self.interactions, self.values = {}, {}, {}
        for p in POLICIES:
            s = self.scores[[i for i,q in enumerate(quartets) if q['policy'] == p]]
            interaction = (s[:,0]-s[:,2])-(s[:,1]-s[:,3])
            value = (interaction > 0).astype(float)+.5*(interaction == 0)
            self.interactions[p], self.values[p] = interaction, value
            self.stats[p] = dict(quartet_accuracy=banks[p].mean(value),
                                 mean_interaction=banks[p].mean(interaction),
                                 tie_rate=banks[p].mean(interaction == 0))

    def json(self, role='provenance'):
        out = super().json('membership' if role == 'provenance' else 'empathy')
        for p in POLICIES:
            s = self.scores[[i for i,q in enumerate(self.quartets) if q['policy'] == p]].ravel()
            if role == 'provenance':
                y = np.tile([1,0,0,1], len(s)//4)
                out[p]['row_accuracy'] = float(np.mean((s > 0) == y))
                out[p]['row_cross_entropy'] = float(np.logaddexp(0, -(2*y-1)*s).mean())
            out[p]['role'] = role
        return out


def aligned(reader, rows, path, heads=('main','pair')):
    records = reader.jsonl(path)
    lookup = {r['id']:r for r in records}
    assert len(lookup) == len(records) == len(rows), str(path)
    assert set(lookup) == {r['id'] for r in rows}, str(path)
    return {h:np.asarray([lookup[r['id']][h+'_logits'] for r in rows], dtype=np.float64) for h in heads}


def hashes():
    paths = [ROOT/n for n in ('analyze_results.py','protocol.json','causal_protocol.json','engine.py','training_runner.py','data/prepared_manifest.json')]
    paths.append(PREVIOUS/'analyze_results.py')
    paths.extend([ROOT.parent/'research_context_fusion'/'engine.py',
                  ROOT.parent/'research_context_learning'/'diagnostic_runner.py'])
    return {str(p.resolve()):sha(p) for p in paths}


def freeze():
    path = ROOT/'analysis_freeze.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert old['sources'] == hashes()
        return old
    assert not list((RESULTS/'predictions').glob('*.jsonl'))
    assert not (RESULTS/'execution_manifest.json').exists()
    out = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), sources=hashes(),
               draws=DRAWS, seed=BOOT_SEED,
               status='Before new transfer neural outputs; source seed17 and prior test studies already observed')
    dump(path,out)
    return out


def equivalent(e):
    return e['ci95'][0] >= -.02 and e['ci95'][1] <= .02


def useful_gain(c):
    e = c['fixed_seed_mean']['macro_f1']
    return dict(at_least_2pp=e['estimate'] >= .02, CI_lower_positive=e['ci95'][0] > 0,
                no_seed_reversal_over_1pp=all(c['seeds'][str(s)]['metrics']['macro_f1']['estimate'] >= -.01 for s in SEEDS))


def decisions(out):
    # Match the prospectively fixed causal protocol; no best-arm selection.
    ability = {}
    for name in ('source','retained_pair','control_main'):
        checks = {}
        for split in ('val','test'):
            for p in POLICIES:
                if name == 'source':
                    mean = out['source_pair_fixed_seed_mean'][split][p]['quartet_accuracy']
                    singles = [out['source_pair'][split][str(s)][p]['quartet_accuracy']['estimate'] for s in SEEDS]
                else:
                    arm, head = ('transfer_retain','pair') if name == 'retained_pair' else ('pairing_control','main')
                    mean = out['quartet_fixed_seed_mean'][split][arm]['baseline'][head][p]['quartet_accuracy']
                    singles = [out['quartets'][split][f'{arm}_s{s}']['baseline'][head][p]['quartet_accuracy']['estimate'] for s in SEEDS]
                checks[f'{split}_{p}_mean_at_least_75'] = mean['estimate'] >= .75
                checks[f'{split}_{p}_CI_above_chance'] = mean['ci95'][0] > .5
                checks[f'{split}_{p}_every_seed_above_chance'] = all(x > .5 for x in singles)
        ability[name] = dict(passed=all(checks.values()),conditions=checks)
    control_checks = {}
    for split in ('val','test'):
        for p in POLICIES:
            e = out['quartet_control_gate0_effects'][split][p]['fixed_seed_mean']
            control_checks[split+'_'+p+'_gain_at_least_20pp'] = e['estimate'] >= .20
            control_checks[split+'_'+p+'_gain_CI_positive'] = e['ci95'][0] > 0
    control_checks['gate0_exact'] = out['engineering']['gate0_all_quartet_logits_exact']
    control_checks['learned_both_splits'] = ability['control_main']['passed']
    ability['control_routing'] = dict(passed=all(control_checks.values()),conditions=control_checks)
    contrasts = out['natural_contrasts']['test']
    hist = contrasts['response_only_minus_historical_response_only']['fixed_seed_mean']['macro_f1']
    out_decisions = dict(ability=ability)
    for arm in ('transfer_retain','transfer_main'):
        c = contrasts[arm+'_minus_response_only']
        positive = useful_gain(c)
        positive['actual_context_CE_benefit_vs_blind'] = out['mechanism_fixed_seed_mean'][arm]['blind_context_mean']['ce_cost']['ci95'][0] > 0
        positive['same_main_head_positive_control'] = ability['control_routing']['passed']
        positive['source_pair_ability'] = ability['source']['passed']
        positive['response_only_at_least_70'] = out['natural_fixed_seed_mean']['test']['response_only']['macro_f1']['estimate'] >= .70
        positive['historical_RO_F1_noninferiority'] = hist['ci95'][0] >= -.02
        out_decisions[arm+'_positive_use'] = dict(passed=all(positive.values()),conditions=positive,
                priority='primary' if arm == 'transfer_retain' else 'secondary')
    dis = dict(source_pairing=ability['source']['passed'], retained_pairing=ability['retained_pair']['passed'],
        same_main_head_positive_control=ability['control_routing']['passed'],
        response_only_at_least_70=out['natural_fixed_seed_mean']['test']['response_only']['macro_f1']['estimate'] >= .70,
        historical_RO_F1_noninferiority=hist['ci95'][0] >= -.02,
        full_vs_gate0_equivalent=equivalent(out['mechanism_fixed_seed_mean']['transfer_retain']['gate0']['macro_f1_loss']),
        full_vs_blind_equivalent=equivalent(out['mechanism_fixed_seed_mean']['transfer_retain']['blind_context_mean']['macro_f1_loss']),
        full_vs_independent_RO_equivalent=equivalent(contrasts['transfer_retain_minus_response_only']['fixed_seed_mean']['macro_f1']))
    out_decisions['bounded_dissociation_primary'] = dict(passed=all(dis.values()),conditions=dis)
    out_decisions['historical_baseline_status'] = ('NONINFERIOR_ESTABLISHED' if hist['ci95'][0] >= -.02 else 'DEFICIT_OVER_2PP_SUPPORTED' if hist['ci95'][1] < -.02 else 'NONINFERIORITY_NOT_ESTABLISHED')
    out_decisions['scope'] = 'Exploratory local project-planning criteria, not official CS230 numeric thresholds. Fixed-run data CIs do not guarantee population-of-seeds generalization.'
    return out_decisions


def self_check():
    rows = [dict(id=str(i),label=i%2,group=i//2) for i in range(8)]
    b = Bootstrap([r['group'] for r in rows], draws=100, seed=BOOT_SEED)
    n = Natural(rows, np.array([[0,2*r['label']-1] for r in rows]), b)
    assert n.metrics['macro_f1'].value == 1
    q = [dict(id=p+str(i),policy=p) for p in POLICIES for i in range(3)]
    qb = {p:Bootstrap([x['id'] for x in q if x['policy']==p], draws=100, seed=BOOT_SEED) for p in POLICIES}
    margin = np.tile([1e8,.1,1e8,.1],len(q))
    pair = Correspondence(q,np.column_stack([np.zeros(len(margin)),margin]),qb)
    assert all(np.all(pair.interactions[p] == 0) for p in POLICIES)
    assert equivalent(dict(ci95=[-.019,.019])) and not equivalent(dict(ci95=[-.021,.019]))
    return dict(status='PASS',scope='Synthetic numerical statistics and exact quartet ties')


def analyze():
    rd = Reader()
    frozen = rd.json(ROOT/'analysis_freeze.json')
    assert frozen['sources'] == hashes()
    p = rd.json(ROOT/'protocol.json')
    integrity = rd.json(RESULTS/'integrity.json')
    assert integrity['status'] == 'PASS'
    locked = rd.json(RESULTS/'final_checkpoint_manifest.json')
    assert len(locked['checkpoints']) == 12
    source_manifest = rd.json(RESULTS/'source_manifest.json')
    out = dict(created_utc=datetime.now(timezone.utc).isoformat(),natural={},natural_fixed_seed_mean={},
        quartets={},quartet_fixed_seed_mean={},natural_contrasts={},source_pair={},source_pair_fixed_seed_mean={},
        mechanisms={},mechanism_fixed_seed_mean={},quartet_intervention_effects={},pairing_training_contrasts={},
        quartet_control_gate0_effects={},functional_drift={},training={},
        bootstrap={},engineering=dict(gate0_all_quartet_logits_exact=True,blind_all_quartet_logits_exact=True))
    for arm in ARMS:
        for s in SEEDS:
            tag=f'{arm}_s{s}'
            rec=rd.json(RESULTS/'training'/f'{tag}.json')
            assert rec['complete'] and rec['steps']==400 and len(rec['training'])==400
            assert rec['checkpoint_sha256']==locked['checkpoints'][tag]['sha256']
            assert not rec['selected_on_test'] and rec['main_exposures']==6400 and rec['auxiliary_feature_exposures']==51200
            assert rec['main_task']==('correspondence' if arm=='pairing_control' else 'empathy')
            out['training'][tag]=dict(main_task=rec['main_task'],dev=rec['dev'],
                loss_windows=[dict(end=end,**{k:float(np.mean([v[k] for v in rec['training'][end-100:end]])) for k in ('main_loss','retention_loss','combined_loss')}) for end in (100,200,300,400)],
                gradient_diagnostics=[dict(step=v['step'],**v['gradient_diagnostic']) for v in rec['training'] if v['gradient_diagnostic'] is not None],
                interpretation='Raw diagnostic gradients are reported even in non-retention arms; applied retention weight is zero there.')
    out['source_model_manifest']=source_manifest
    rows, quartets, bank, qb, nat, qs, sources = {},{},{},{},{},{},{}
    for split in ('val','test'):
        rows[split] = rd.jsonl(Path(p['data_root'])/f'natural_{split}.jsonl')
        quartets[split] = rd.jsonl(Path(p['data_root'])/f'quartets_{split}.jsonl')
        cells = [r for q in quartets[split] for r in q['rows']]
        bank[split] = Bootstrap([r['group'] for r in rows[split]],draws=DRAWS,seed=BOOT_SEED)
        qb[split] = {pol:Bootstrap([q['id'] for q in quartets[split] if q['policy']==pol],draws=DRAWS,seed=BOOT_SEED) for pol in POLICIES}
        out['bootstrap'][split] = dict(natural=bank[split].metadata(),quartets={pol:v.metadata() for pol,v in qb[split].items()})
        nat[split], qs[split], sources[split] = {},{},{}
        for key in ('natural','quartets','source_pair'):
            out[key][split] = {}
        for s in SEEDS:
            raw = aligned(rd,cells,RESULTS/'predictions'/f'source_s{s}_{split}_correspondence.jsonl',heads=('pair',))
            sources[split][s] = Correspondence(quartets[split],raw['pair'],qb[split])
            out['source_pair'][split][str(s)] = sources[split][s].json()
        out['source_pair_fixed_seed_mean'][split] = {pol:{k:average(sources[split][s].stats[pol][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for pol in POLICIES}
        for arm in ARMS:
            for s in SEEDS:
                tag = f'{arm}_s{s}'
                if arm in EMPATHY_ARMS:
                    raw = aligned(rd,rows[split],RESULTS/'predictions'/f'{tag}_{split}_natural.jsonl')
                    nat[split][tag] = Natural(rows[split],raw['main'],bank[split])
                    out['natural'][split][tag] = nat[split][tag].json()
                qs[split][tag],out['quartets'][split][tag] = {},{}
                for c in (QCONDITIONS if split=='test' else ('baseline','gate0')):
                    suffix = '' if c=='baseline' else '_'+c
                    raw = aligned(rd,cells,RESULTS/'predictions'/f'{tag}_{split}_correspondence{suffix}.jsonl')
                    qs[split][tag][c] = {h:Correspondence(quartets[split],raw[h],qb[split]) for h in ('main','pair')}
                    out['quartets'][split][tag][c] = {h:v.json('provenance' if h=='pair' or arm=='pairing_control' else 'empathy_nonadditivity_not_correctness') for h,v in qs[split][tag][c].items()}
                    if c in ('gate0','blind_context_mean'):
                        for h in raw:
                            arr = raw[h].reshape(-1,4,2)
                            exact = np.array_equal(arr[:,0],arr[:,2]) and np.array_equal(arr[:,1],arr[:,3])
                            key = 'gate0_all_quartet_logits_exact' if c=='gate0' else 'blind_all_quartet_logits_exact'
                            out['engineering'][key] &= exact
        out['natural_fixed_seed_mean'][split] = {a:{k:average(nat[split][f'{a}_s{s}'].metrics[k] for s in SEEDS).json() for k in ('macro_f1','accuracy','cross_entropy','gold_logit_margin')} for a in EMPATHY_ARMS}
        out['quartet_fixed_seed_mean'][split] = {a:{c:{h:{pol:{k:average(qs[split][f'{a}_s{s}'][c][h].stats[pol][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for pol in POLICIES} for h in ('main','pair')} for c in (QCONDITIONS if split=='test' else ('baseline','gate0'))} for a in ARMS}
        out['quartet_control_gate0_effects'][split] = stats.fixed_aux_contrast({s:qs[split][f'pairing_control_s{s}']['baseline']['main'] for s in SEEDS},{s:qs[split][f'pairing_control_s{s}']['gate0']['main'] for s in SEEDS})
        out['natural_contrasts'][split] = {f'{a}_minus_{b}':stats.fixed_seed_contrast({s:nat[split][f'{a}_s{s}'] for s in SEEDS},{s:nat[split][f'{b}_s{s}'] for s in SEEDS}) for a,b in (('transfer_main','response_only'),('transfer_retain','response_only'),('transfer_retain','transfer_main'))}
        out['pairing_training_contrasts'][split] = {a+'_minus_source':stats.fixed_aux_contrast({s:qs[split][f'{a}_s{s}']['baseline']['pair'] for s in SEEDS},sources[split]) for a in ('transfer_main','transfer_retain')}
        out['pairing_training_contrasts'][split]['retain_minus_main'] = stats.fixed_aux_contrast({s:qs[split][f'transfer_retain_s{s}']['baseline']['pair'] for s in SEEDS},{s:qs[split][f'transfer_main_s{s}']['baseline']['pair'] for s in SEEDS})
    hist = {}
    for s in SEEDS:
        path = rd.record(Path(p['old_root'])/'results'/f'predictions_response_only_{s}.csv')
        with path.open(encoding='utf-8',newline='') as f:
            rec = list(csv.DictReader(f))
        lookup = {r['pair']:r for r in rec}
        assert len(rec)==len(lookup)==len(rows['test'])
        margin = []
        for row in rows['test']:
            r = lookup[row['pair']]
            assert int(r['label'])==row['label'] and int(r['group'])==row['group']
            margin.append(float(r['margin']))
        hist[s] = Natural(rows['test'],np.column_stack([np.zeros(len(margin)),margin]),bank['test'])
    out['historical_response_only'] = {str(s):n.json() for s,n in hist.items()}
    out['natural_contrasts']['test']['response_only_minus_historical_response_only'] = stats.fixed_seed_contrast({s:nat['test'][f'response_only_s{s}'] for s in SEEDS},hist)
    immediate = {}
    for s in SEEDS:
        raw = aligned(rd,rows['test'],ROOT.parent/'research_context_fusion'/'results'/'predictions'/f'response_only_s{s}_test_natural.jsonl',heads=('empathy',))
        immediate[s] = Natural(rows['test'],raw['empathy'],bank['test'])
    out['immediate_response_only_source'] = {str(s):n.json() for s,n in immediate.items()}
    out['natural_contrasts']['test']['response_only_minus_immediate_response_only_source'] = stats.fixed_seed_contrast({s:nat['test'][f'response_only_s{s}'] for s in SEEDS},immediate)
    # Functional drift of a FIXED pair head, not a claim that information was erased.
    train_quartets = rd.jsonl(Path(p['data_root'])/'quartets_train.jsonl')
    train_cells = [r for q in train_quartets for r in q['rows']]
    sigmas = {}
    for s in SEEDS:
        logits = aligned(rd,train_cells,RESULTS/'predictions'/f'source_s{s}_train_correspondence.jsonl',heads=('pair',))['pair']
        sd = float(np.std(logits[:,1]-logits[:,0]))
        sigmas[s] = max(sd,1e-6)
    out['functional_drift_train_margin_population_std'] = {str(s):v for s,v in sigmas.items()}
    for split in ('train','val','test'):
        qq = train_quartets if split=='train' else quartets[split]
        cc = [r for q in qq for r in q['rows']]
        out['functional_drift'][split] = {}
        for arm in ('transfer_main','transfer_retain','pairing_control'):
            per_seed = {}
            drift_estimates = {pol:[] for pol in POLICIES}
            for s in SEEDS:
                original = aligned(rd,cc,RESULTS/'predictions'/f'source_s{s}_{split}_correspondence.jsonl',heads=('pair',))['pair']
                current = aligned(rd,cc,RESULTS/'predictions'/f'{arm}_s{s}_{split}_correspondence.jsonl',heads=('pair',))['pair']
                delta = ((current[:,1]-current[:,0])-(original[:,1]-original[:,0]))/sigmas[s]
                sq = np.square(delta).reshape(-1,4).mean(1)
                per_seed[str(s)] = {}
                for pol in POLICIES:
                    vals = sq[[i for i,q in enumerate(qq) if q['policy']==pol]]
                    if split=='train':
                        per_seed[str(s)][pol] = dict(estimate=float(vals.mean()))
                        drift_estimates[pol].append(float(vals.mean()))
                    else:
                        est = qb[split][pol].mean(vals)
                        drift_estimates[pol].append(est)
                        per_seed[str(s)][pol] = est.json()
            out['functional_drift'][split][arm] = dict(normalized_margin_mse=per_seed,
                fixed_seed_mean={pol:(dict(estimate=float(np.mean(values))) if split=='train' else average(values).json()) for pol,values in drift_estimates.items()},
                scope='Fixed old pair-head function drift; normalization fitted only to original source TRAIN margins; inactive response_only is excluded')
    mech = {}
    for a in EMPATHY_ARMS:
        for s in SEEDS:
            tag = f'{a}_s{s}'
            arrays = rd.npz(RESULTS/'mechanism'/f'{tag}.npz')
            meta = rd.json(RESULTS/'mechanism'/f'{tag}.json')
            assert [r['id'] for r in meta['rows']]==[r['id'] for r in rows['test']]
            assert set(arrays)=={f'{c}__{h}_logits' for c in CONDITIONS for h in ('main','pair')}
            for c in ('restore_original','baseline_replay'):
                for h in ('main','pair'):
                    assert np.array_equal(arrays[f'{c}__{h}_logits'],arrays[f'baseline__{h}_logits'])
            mm = mech[tag] = {c:Natural(rows['test'],arrays[f'{c}__main_logits'],bank['test']) for c in CONDITIONS}
            out['mechanisms'][tag] = dict(conditions={c:dict(natural=mm[c].json(),effect_vs_baseline=stats.intervention_effect(mm['baseline'],mm[c])) for c in CONDITIONS},checks=meta['checks'],
                ordinary_vs_mechanism=dict(max_logit_difference=float(np.max(np.abs(mm['baseline'].logits-nat['test'][tag].logits))),prediction_disagreements=int(np.sum(mm['baseline'].pred != nat['test'][tag].pred))))
        out['mechanism_fixed_seed_mean'][a] = {}
        for c in CONDITIONS:
            clean = {s:mech[f'{a}_s{s}']['baseline'] for s in SEEDS}
            alt = {s:mech[f'{a}_s{s}'][c] for s in SEEDS}
            out['mechanism_fixed_seed_mean'][a][c] = dict(
                macro_f1_loss=average(clean[s].metrics['macro_f1']-alt[s].metrics['macro_f1'] for s in SEEDS).json(),
                ce_cost=average(alt[s].metrics['cross_entropy']-clean[s].metrics['cross_entropy'] for s in SEEDS).json(),
                accuracy_loss=average(clean[s].metrics['accuracy']-alt[s].metrics['accuracy'] for s in SEEDS).json(),
                prediction_flip_rate=average(bank['test'].mean(clean[s].pred != alt[s].pred) for s in SEEDS).json(),
                mean_absolute_margin_change=average(bank['test'].mean(np.abs(clean[s].margin-alt[s].margin)) for s in SEEDS).json(),
                correct_to_wrong=average(bank['test'].mean(clean[s].correct & ~alt[s].correct) for s in SEEDS).json(),
                wrong_to_correct=average(bank['test'].mean(~clean[s].correct & alt[s].correct) for s in SEEDS).json())
        out['mechanism_fixed_seed_mean'][a]['random_controls_mean'] = {
            'macro_f1_loss':average(mech[f'{a}_s{s}']['baseline'].metrics['macro_f1']-mech[f'{a}_s{s}'][c].metrics['macro_f1'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json(),
            'ce_cost':average(mech[f'{a}_s{s}'][c].metrics['cross_entropy']-mech[f'{a}_s{s}']['baseline'].metrics['cross_entropy'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json()}
    for a in ARMS:
        out['quartet_intervention_effects'][a] = {c:{h:stats.fixed_aux_contrast({s:qs['test'][f'{a}_s{s}']['baseline'][h] for s in SEEDS},{s:qs['test'][f'{a}_s{s}'][c][h] for s in SEEDS}) for h in ('main','pair')} for c in QCONDITIONS[1:]}
    out['decisions'] = decisions(out)
    out['limitations'] = ['Observed pairing is provenance, not semantic fit or psychological empathy.',
        'Main zero-context initialization and strong response-only warm-start are deliberate. A positive same-head control excludes inability to learn this route under every tested objective, not empathy-specific optimization inertia.',
        'The test has been inspected in earlier studies. These fixed new comparisons remain exploratory.',
        'h mixes response and context clues; g0 alone is not an intervention on pure context semantics. Blind controls preserve response dependence imperfectly.',
        'Fixed pair-head function changes do not establish information erasure. Initial-h replacement tests this branch, not a unique neural algorithm.',
        'Binary-margin matching constrains only one linear projection (V1-V0) of h256, not preservation of the entire hidden representation or all contextual information.',
        'Equivalent F1 can coexist with CE changes and individual decision swaps. All are reported.',
        'Three fixed runs share paired data resamples. Intervals do not model population-of-seeds uncertainty or global multiple-testing error.']
    out['integrity'] = dict(runner=integrity,source_frozen=True,independent_audit_required=True,self_check=self_check())
    out['consumed_hashes'] = rd.hashes
    out['analysis_source_sha256'] = sha(Path(__file__))
    dump(RESULTS/'analysis_summary.json',out)
    print(json.dumps(dict(output=str(RESULTS/'analysis_summary.json'),decisions=out['decisions']),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    elif args.freeze:
        self_check()
        print(json.dumps(freeze()))
    else:
        analyze()
