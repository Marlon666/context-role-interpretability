"""Independent resampling/statistical audit; imports only our audit helpers."""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
from verify_fusion import ROOT, ARMS, SEEDS, HEADS, CONDITIONS, metrics, auc, ce, compare

POLICIES = ('random', 'hard')
QCONDITIONS = ('baseline', 'gate0', 'blind_context_mean', 'uniform_context')


class E:
    def __init__(self, value, draws): self.value = float(value); self.draws = np.asarray(draws, dtype=np.float64)
    def __sub__(self, other): return E(self.value-other.value, self.draws-other.draws)
    def json(self): return dict(estimate=self.value, ci95=np.quantile(self.draws, [.025, .975]).tolist())


def avg(values):
    values = list(values)
    return E(np.mean([x.value for x in values]), np.mean([x.draws for x in values], axis=0))


class Bank:
    def __init__(self, units):
        self.units = list(map(str, units)); self.unique = sorted(set(self.units)); ix = {u: i for i, u in enumerate(self.unique)}
        n = len(ix); counts = np.random.default_rng(20261106).multinomial(n, np.ones(n)/n, size=5000)
        self.w = counts[:, [ix[u] for u in self.units]].astype(float); self.den = self.w.sum(1)
    def mean(self, value):
        x = np.asarray(value, dtype=float); return E(x.mean(), self.w @ x / self.den)
    def metadata(self):
        return dict(n_rows=len(self.units), n_units=len(self.unique), draws=5000, seed=20261106,
                    method='NumPy default_rng.multinomial(n_units, uniform, size=draws); expand counts to all rows; preserve paired models',
                    unit_order=self.unique, row_unit_order=self.units)


class Natural:
    def __init__(self, rows, logits, bank):
        self.rows = rows; self.z = np.asarray(logits, dtype=float); self.bank = bank
        y = np.array([r['label'] for r in rows]); margin = self.z[:, 1]-self.z[:, 0]
        self.pred = margin > 0; self.correct = self.pred == y
        point = metrics(y, self.z); self.point = point
        counts = np.column_stack([(y == true) & (self.pred == guess) for true, guess in ((0,0), (0,1), (1,0), (1,1))]).astype(float)
        tn, fp, fn, tp = (bank.w @ counts).T
        d0, d1 = 2*tn+fp+fn, 2*tp+fp+fn
        f0 = np.divide(2*tn, d0, out=np.zeros_like(tn), where=d0 != 0)
        f1 = np.divide(2*tp, d1, out=np.zeros_like(tp), where=d1 != 0)
        self.stats = dict(macro_f1=E(point['macro_f1'], (f0+f1)/2), accuracy=bank.mean(self.correct),
                          cross_entropy=bank.mean(ce(y, self.z)), gold_logit_margin=bank.mean(margin*(2*y-1)))
    def json(self):
        return dict(n=len(self.rows), n_source_groups=len(self.bank.unique), **{k: v.json() for k,v in self.stats.items()},
                    auc=self.point['auc'], per_class_f1=self.point['per_class_f1'], ties=int(np.sum(self.z[:,0] == self.z[:,1])), predicted_positive_rate=float(self.pred.mean()))


class Quartet:
    def __init__(self, rows, logits, banks):
        z = np.asarray(logits, dtype=np.float64); values = (z[:, 1]-z[:, 0]).reshape(-1, 4)
        self.stats = {}; self.raw = {}; self.inter = {}
        for p in POLICIES:
            x = values[[i for i, q in enumerate(rows) if q['policy'] == p]]; self.raw[p] = x
            d = (x[:, 0]-x[:, 2])-(x[:, 1]-x[:, 3]); self.inter[p] = d
            self.stats[p] = dict(quartet_accuracy=banks[p].mean((d > 0)+.5*(d == 0)), mean_interaction=banks[p].mean(d), tie_rate=banks[p].mean(d == 0))
    def json(self, head):
        return {p:dict(n_quartets=len(self.raw[p]), n_rows=4*len(self.raw[p]), **{k:v.json() for k,v in self.stats[p].items()},
                       row_auc=auc(np.tile([1,0,0,1], len(self.raw[p])), self.raw[p].ravel()), ties=int(np.sum(self.inter[p] == 0)),
                       interpretation='Observed-dialogue provenance, not semantic fit or empathy' if head == 'membership' else 'Descriptive original-pair preference and nonadditivity of empathy output; NOT empathy correctness') for p in POLICIES}


def difference(left, right):
    harm = right.correct & ~left.correct; repair = ~right.correct & left.correct
    return dict(direction='left minus right; harm is right-correct to left-wrong', metrics={k:(left.stats[k]-right.stats[k]).json() for k in left.stats},
                harm=dict(count=int(harm.sum()), **left.bank.mean(harm).json()), rescue=dict(count=int(repair.sum()), **left.bank.mean(repair).json()))


def contrast(left, right):
    return dict(seeds={str(s):difference(left[s],right[s]) for s in SEEDS}, fixed_seed_mean={k:avg(left[s].stats[k]-right[s].stats[k] for s in SEEDS).json() for k in left[17].stats},
                fixed_seed_harm=avg(left[s].bank.mean(right[s].correct & ~left[s].correct) for s in SEEDS).json(),
                fixed_seed_rescue=avg(left[s].bank.mean(~right[s].correct & left[s].correct) for s in SEEDS).json(),
                scope='Mean of three fixed fitted runs; bootstrap data groups, not the population of training seeds')


def qcontrast(left, right):
    return {p:dict(seeds={str(s):(left[s].stats[p]['quartet_accuracy']-right[s].stats[p]['quartet_accuracy']).json() for s in SEEDS},
                   fixed_seed_mean=avg(left[s].stats[p]['quartet_accuracy']-right[s].stats[p]['quartet_accuracy'] for s in SEEDS).json(),
                   direction='left minus right quartet assignment accuracy, within this policy only') for p in POLICIES}


def effect(clean, altered):
    harm = clean.correct & ~altered.correct; repair = ~clean.correct & altered.correct
    return dict(ce_cost=(altered.stats['cross_entropy']-clean.stats['cross_entropy']).json(), macro_f1_loss=(clean.stats['macro_f1']-altered.stats['macro_f1']).json(),
                accuracy_loss=(clean.stats['accuracy']-altered.stats['accuracy']).json(), gold_margin_decrease=(clean.stats['gold_logit_margin']-altered.stats['gold_logit_margin']).json(),
                correct_to_wrong=dict(count=int(harm.sum()), **clean.bank.mean(harm).json()), wrong_to_correct=dict(count=int(repair.sum()), **clean.bank.mean(repair).json()))


def independently_decide(natural, contrast_values, mechanisms, quartets, exact):
    aux = ARMS[2]; qc = quartets['test'][aux]; checks = {}
    for p in POLICIES:
        statistic = qc['baseline']['membership'][p]['quartet_accuracy']
        diff = avg(qc['by_seed'][s]['baseline']['membership'].stats[p]['quartet_accuracy']-qc['by_seed'][s]['gate0']['membership'].stats[p]['quartet_accuracy'] for s in SEEDS).json()
        checks[p+'_accuracy_floor'] = statistic['estimate'] >= .75
        checks[p+'_CI_above_chance'] = statistic['ci95'][0] > .5
        checks[p+'_every_seed_above_chance'] = all(qc['by_seed'][s]['baseline']['membership'].stats[p]['quartet_accuracy'].value > .5 for s in SEEDS)
        checks[p+'_context_gain'] = diff['estimate'] >= .20 and diff['ci95'][0] > 0
    checks['exact_gate0_invariance'] = exact
    auxpass = all(checks.values()); contrasts = contrast_values['test']
    def gain(x):
        e = x['fixed_seed_mean']['macro_f1']
        return dict(mean_gain_at_least_2pp=e['estimate'] >= .02, paired_CI_lower_positive=e['ci95'][0] > 0,
                    no_seed_reversal_over_1pp=all(x['seeds'][str(s)]['metrics']['macro_f1']['estimate'] >= -.01 for s in SEEDS))
    pos = gain(contrasts['context_CE_minus_response_only'])
    pos['actual_context_CE_benefit_over_blind'] = mechanisms['context_CE']['blind_context_mean']['ce_cost']['ci95'][0] > 0
    useful = gain(contrasts[aux+'_minus_context_CE'])
    useful['auxiliary_learning'] = auxpass
    useful['actual_context_CE_benefit_over_blind'] = mechanisms[aux]['blind_context_mean']['ce_cost']['ci95'][0] > 0
    useful['noninferior_to_response_only_2pp'] = contrasts[aux+'_minus_response_only']['fixed_seed_mean']['macro_f1']['ci95'][0] >= -.02
    historical = contrasts['response_only_minus_historical_response_only']['fixed_seed_mean']['macro_f1']
    eq = lambda e: -.02 <= e['ci95'][0] and e['ci95'][1] <= .02
    dis = dict(auxiliary_learning=auxpass, response_only_at_least_70=natural['test']['response_only']['macro_f1']['estimate'] >= .7,
               historical_response_only_noninferiority=historical['ci95'][0] >= -.02,
               full_vs_gate0_equivalent=eq(mechanisms[aux]['gate0']['macro_f1_loss']),
               full_vs_blind_equivalent=eq(mechanisms[aux]['blind_context_mean']['macro_f1_loss']),
               full_vs_independent_RO_equivalent=eq(contrasts[aux+'_minus_response_only']['fixed_seed_mean']['macro_f1']))
    out = {k:dict(passed=all(v.values()), conditions=v) for k,v in (('auxiliary_learning',checks), ('positive_context_use_route',pos), ('auxiliary_usefulness_route',useful), ('bounded_dissociation_route',dis))}
    out['historical_baseline_status'] = 'NONINFERIOR_ESTABLISHED' if historical['ci95'][0] >= -.02 else 'DEFICIT_OVER_2PP_SUPPORTED' if historical['ci95'][1] < -.02 else 'NONINFERIORITY_NOT_ESTABLISHED'
    out['scope'] = 'Local planning thresholds, not official CS230 numeric grading standards. Auxiliary alone cannot pass the project gate.'
    out['strong_project_evidence_route_passed'] = any(out[k]['passed'] for k in ('positive_context_use_route','auxiliary_usefulness_route','bounded_dissociation_route'))
    return out


def verify_analysis(a, protocol, causal, data, raw, mechanism, donor):
    a.file(__file__)
    freeze = a.read(ROOT/'analysis_freeze.json'); saved = a.read(ROOT/'results/analysis_summary.json')
    for path, digest in freeze['sources'].items(): a.file(path, digest, 'analysis freeze/'+path)
    for path, digest in saved['consumed_hashes'].items(): a.file(path, digest, 'analysis consumed/'+path)
    a.equal(saved['analysis_source_sha256'], a.hashes[str((ROOT/'analyze_results.py').resolve())], 'analysis exact source')
    execution = a.read(ROOT/'results/execution_manifest.json')
    a.check(datetime.fromisoformat(freeze['frozen_utc']).timestamp() < execution['created_epoch'], 'analysis fixed before training')
    a.equal(freeze['draws'], 5000, 'bootstrap draws'); a.equal(freeze['seed'], 20261106, 'bootstrap seed')
    banks = {s:Bank([r['group'] for r in data[s]['natural']]) for s in ('val','test')}
    qbanks = {s:{p:Bank([q['id'] for q in data[s]['quartets'] if q['policy'] == p]) for p in POLICIES} for s in ('val','test')}
    natural, quartet, nmean, qmean, contrasts = {}, {}, {}, {}, {}
    for split in ('val','test'):
        compare(a, saved['bootstrap'][split], dict(natural=banks[split].metadata(), quartets={p:qbanks[split][p].metadata() for p in POLICIES}), 'bootstrap/'+split)
        natural[split], quartet[split], nmean[split], qmean[split], contrasts[split] = {}, {}, {}, {}, {}
        for arm in ARMS:
            for seed in SEEDS:
                tag = f'{arm}_s{seed}'
                n = Natural(data[split]['natural'], raw[tag][split]['natural']['empathy'], banks[split]); natural[split][tag] = n
                compare(a, saved['natural'][split][tag], n.json(), 'natural/'+split+'/'+tag)
                quartet[split][tag] = {}
                for condition in (QCONDITIONS if split == 'test' else ('baseline',)):
                    pred = raw[tag][split]['correspondence'] if condition == 'baseline' else raw[tag]['quartet_conditions'][condition]
                    quartet[split][tag][condition] = {}
                    for head in HEADS:
                        q = Quartet(data[split]['quartets'], pred[head], qbanks[split]); quartet[split][tag][condition][head] = q
                        compare(a, saved['quartets'][split][tag][condition][head], q.json(head), 'quartet/'+split+'/'+tag+'/'+condition+'/'+head)
            nmean[split][arm] = {k:avg(natural[split][f'{arm}_s{s}'].stats[k] for s in SEEDS).json() for k in n.stats}
            compare(a, saved['natural_fixed_seed_mean'][split][arm], nmean[split][arm], 'natural fixed mean/'+split+'/'+arm)
            qmean[split][arm] = {c:{h:{p:{k:avg(quartet[split][f'{arm}_s{s}'][c][h].stats[p][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for p in POLICIES} for h in HEADS} for c in (QCONDITIONS if split == 'test' else ('baseline',))}
            compare(a, saved['quartet_fixed_seed_mean'][split][arm], qmean[split][arm], 'quartet fixed mean/'+split+'/'+arm)
        for left,right in ((ARMS[1],ARMS[0]),(ARMS[2],ARMS[1]),(ARMS[2],ARMS[0])):
            key = left+'_minus_'+right
            contrasts[split][key] = contrast({s:natural[split][f'{left}_s{s}'] for s in SEEDS}, {s:natural[split][f'{right}_s{s}'] for s in SEEDS})
            compare(a, saved['natural_contrasts'][split][key], contrasts[split][key], 'contrast/'+split+'/'+key)
    historical = {}
    for seed in SEEDS:
        path = Path(protocol['old_root'])/'results'/f'predictions_response_only_{seed}.csv'; a.file(path)
        with path.open(encoding='utf-8',newline='') as f: rows = list(csv.DictReader(f))
        lookup = {r['pair']:r for r in rows}; a.equal(len(lookup),452,'historical complete unique ID/'+str(seed)); margin=[]
        for row in data['test']['natural']:
            old = lookup[row['pair']]; a.equal(int(old['label']),row['label'],'historical gold'); a.equal(int(old['group']),row['group'],'historical group'); margin.append(float(old['margin']))
        n = Natural(data['test']['natural'], np.column_stack([np.zeros(452),margin]), banks['test']); historical[seed] = n
        compare(a,saved['historical_response_only'][str(seed)],n.json(),'historical/'+str(seed))
    key = 'response_only_minus_historical_response_only'
    contrasts['test'][key] = contrast({s:natural['test'][f'response_only_s{s}'] for s in SEEDS},historical)
    compare(a,saved['natural_contrasts']['test'][key],contrasts['test'][key],'historical contrast')
    m = {}; mmean = {}
    for arm in ARMS:
        for seed in SEEDS:
            tag=f'{arm}_s{seed}'; m[tag] = {}
            log = a.read(ROOT/'results/training'/f'{tag}.json')
            expected = dict(dev=log['dev'],seconds=log['seconds'],loss_windows=[dict(end=end,**{k:float(np.mean([r[k] for r in log['training'][end-100:end]])) for k in ('main_loss','aux_loss','combined_loss')}) for end in (100,200,300,400)])
            compare(a,saved['training'][tag],expected,'learning curves/'+tag)
            for condition in CONDITIONS: m[tag][condition]=Natural(data['test']['natural'],mechanism[tag][condition+'__empathy_logits'],banks['test'])
            meta=a.read(ROOT/'results/mechanism'/f'{tag}.json'); clean=m[tag]['baseline']
            expected=dict(conditions={c:dict(natural=m[tag][c].json(),effect_vs_baseline=effect(clean,m[tag][c])) for c in CONDITIONS}, checks=meta['checks'],
                          ordinary_vs_mechanism=dict(max_logit_difference=float(np.max(np.abs(clean.z-natural['test'][tag].z))),prediction_disagreements=int(np.sum(clean.pred != natural['test'][tag].pred))))
            compare(a,saved['mechanisms'][tag],expected,'mechanism/'+tag)
        mmean[arm]={}
        clean={s:m[f'{arm}_s{s}']['baseline'] for s in SEEDS}
        for condition in CONDITIONS:
            alt={s:m[f'{arm}_s{s}'][condition] for s in SEEDS}
            out=dict(macro_f1_loss=avg(clean[s].stats['macro_f1']-alt[s].stats['macro_f1'] for s in SEEDS).json(),
                     ce_cost=avg(alt[s].stats['cross_entropy']-clean[s].stats['cross_entropy'] for s in SEEDS).json(),
                     accuracy_loss=avg(clean[s].stats['accuracy']-alt[s].stats['accuracy'] for s in SEEDS).json(),
                     correct_to_wrong=avg(banks['test'].mean(clean[s].correct & ~alt[s].correct) for s in SEEDS).json(),
                     wrong_to_correct=avg(banks['test'].mean(~clean[s].correct & alt[s].correct) for s in SEEDS).json())
            mmean[arm][condition]=out
            compare(a,saved['mechanism_fixed_seed_mean'][arm][condition],out,'mechanism fixed mean/'+arm+'/'+condition)
        out=dict(macro_f1_loss=avg(clean[s].stats['macro_f1']-m[f'{arm}_s{s}'][c].stats['macro_f1'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json(),
                 ce_cost=avg(m[f'{arm}_s{s}'][c].stats['cross_entropy']-clean[s].stats['cross_entropy'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json())
        compare(a,saved['mechanism_fixed_seed_mean'][arm]['random_controls_mean'],out,'random mean/'+arm)
        for condition in QCONDITIONS[1:]:
            for head in HEADS:
                out=qcontrast({s:quartet['test'][f'{arm}_s{s}']['baseline'][head] for s in SEEDS},{s:quartet['test'][f'{arm}_s{s}'][condition][head] for s in SEEDS})
                compare(a,saved['quartet_intervention_effects'][arm][condition][head],out,'quartet effect/'+arm+'/'+condition+'/'+head)
    exact=True; blind=True
    for tag in raw:
        for head in HEADS:
            for condition in ('gate0','blind_context_mean'):
                z=raw[tag]['quartet_conditions'][condition][head].reshape(-1,4,2); value=bool(np.array_equal(z[:,0],z[:,2]) and np.array_equal(z[:,1],z[:,3]))
                if condition=='gate0': exact &= value
                else: blind &= value
    compare(a,saved['engineering'],dict(gate0_all_quartet_logits_exact=exact,blind_all_quartet_logits_exact=blind),'engineering invariance from raw')
    for arm in ARMS: qmean['test'][arm]['by_seed']={s:quartet['test'][f'{arm}_s{s}'] for s in SEEDS}
    decision=independently_decide(nmean,contrasts,mmean,qmean,exact)
    compare(a,saved['decisions'],decision,'all scientific gates independently recomputed')
    lexical=a.read(ROOT.parent/'research_context_training/lexical_baselines.json');compare(a,saved['lexical_baselines'],lexical,'historical lexical baseline copy')
    a.derived['scientific_decisions']=decision
    a.derived['main_metrics']=nmean['test']
    a.derived['historical_response_only_comparison']=contrasts['test']['response_only_minus_historical_response_only']['fixed_seed_mean']
    a.derived['bootstrap_independently_recomputed']=dict(draws=5000,seed=20261106,natural_unit='source group',quartet_unit='whole quartet within policy',fixed_seeds=list(SEEDS))
