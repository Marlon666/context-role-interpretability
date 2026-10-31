"""Independent statistical recomputation, used only by verify_reproduction.

No import of the production analysis, sampler, model, or scoring functions.
The serialized analysis is treated as a claim to check against raw observations.
"""
from collections import defaultdict
from datetime import datetime
import hashlib
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ('official_first', 'official_strict', 'augmented_first', 'augmented_strict', 'full_context', 'full_alias')
MECH = ('positional', 'lexical', 'reflexive', 'no_effect')


def compare(audit, actual, expected, path='analysis'):
    if isinstance(expected, dict):
        audit.equal(set(actual), set(expected), path + '/keys')
        for key in expected:
            if key in actual:
                compare(audit, actual[key], expected[key], path + '/' + str(key))
    elif isinstance(expected, list):
        audit.equal(len(actual), len(expected), path + '/length')
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare(audit, a, e, path + '/' + str(i))
    elif isinstance(expected, float):
        audit.near(actual, expected, path, atol=2e-9)
    else:
        audit.equal(actual, expected, path)


def normalize(raw, pair):
    side = 'donor' if raw['method'] == 'donor' else 'recipient'
    item = pair['branches'][raw['format']][side]
    s = raw['scores']
    cs = s['candidate_logits']; als = s['augmented_candidate_logits']
    ci = max(range(len(cs)), key=cs.__getitem__)
    ai = max(range(len(als)), key=als.__getitem__)
    ct = sum(x == cs[ci] for x in cs) > 1
    at = sum(x == als[ai] for x in als) > 1
    top = s['full_vocab_top_ids']
    ft = len(top) != 1
    word_tokens = {r['word']: dict(zip(r['one_token_ids'], r['logits'])) for r in s['alias_scores']}
    token_values = {tid: val for table in word_tokens.values() for tid, val in table.items()}
    alias_word = [w for w, table in word_tokens.items() if top[0] in table] if not ft else []
    contextual_word = dict(zip(s['augmented_candidate_token_ids'], s['augmented_candidate_words'])).get(top[0]) if not ft else None
    preds = dict(official_first=s['candidate_words'][ci],
                 official_strict=None if ct else s['candidate_words'][ci],
                 augmented_first=s['augmented_candidate_words'][ai],
                 augmented_strict=None if at else s['augmented_candidate_words'][ai],
                 full_context=contextual_word,
                 full_alias=alias_word[0] if len(alias_word) == 1 else None)
    tie = dict(official_first=ct, official_strict=ct, augmented_first=at,
               augmented_strict=at, full_context=ft, full_alias=ft)
    z = s['full_vocab_logsumexp']
    mass = lambda xs: math.fsum(math.exp(x-z) for x in xs)
    context_values = dict(zip(s['augmented_candidate_token_ids'], als))
    quality = {'candidate_mass': mass(cs), 'augmented_candidate_mass': mass(als),
               'alias_union_mass': mass(token_values.values()),
               'gold_context_probability': math.exp(context_values[item['gold_token_id']]-z),
               'gold_alias_probability': mass(word_tokens[item['gold']].values()),
               'candidate_tie': float(ct), 'augmented_tie': float(at), 'full_vocab_tie': float(ft),
               'alias_ambiguous_unique_top': float(not ft and len(alias_word) > 1),
               'candidate_words_with_non_single_alias': float(sum(not r['all_variants_single_token'] for r in s['alias_scores']))}
    if pair['novel_answer']:
        nid = pair['branches'][raw['format']]['recipient']['novel_context_token_id']
        quality['novel_context_probability'] = math.exp(context_values[nid]-z)
        quality['novel_alias_probability'] = mass(word_tokens[pair['novel_answer']].values())
    return {'pair_id': pair['id'], 'pair_index': pair['pair_index'], 'task': pair['task'],
            'split': pair['split'], 'format': raw['format'], 'method': raw['method'],
            'layer': raw['layer'], 'position_set': raw['position_set'], 'b': pair['b'],
            'four_distinct': pair['four_distinct'], 'c_equals_d': pair['c_equals_d'],
            'gold': raw['gold'], 'novel_answer': pair['novel_answer'],
            'mechanism_answers': pair['mechanism_answers'], 'predictions': preds, 'ties': tie,
            'correct': {m: preds[m] == raw['gold'] for m in MODES},
            'memberships': {m: {k: preds[m] == value for k, value in pair['mechanism_answers'].items()} for m in MODES},
            'quality': quality}


class Stats:
    def __init__(self, pair_ids, split, task, protocol):
        self.ids = sorted(pair_ids)
        self.index = {pid: n for n, pid in enumerate(self.ids)}
        text = f"{protocol['statistics']['seed']}|{split}|{task}"
        self.seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')
        n = len(self.ids)
        self.draw_count = protocol['statistics']['bootstrap_draws']
        self.weights = np.random.default_rng(self.seed).multinomial(n, [1/n]*n, size=self.draw_count).astype(np.float64)
        self.memo = {}

    def vector(self, rows, fn):
        arr = np.zeros(len(self.ids), np.float64)
        for row in rows:
            arr[self.index[row['pair_id']]] = fn(row)
        return arr

    def sampled_sum(self, arr):
        k = arr.tobytes()
        if k not in self.memo:
            # Fixed weights are shared by every numerator/denominator/condition.
            self.memo[k] = self.weights @ arr
        return self.memo[k]

    def samples(self, numerator, denominator):
        n, d = self.sampled_sum(numerator), self.sampled_sum(denominator)
        return np.divide(n, d, out=np.full(self.draw_count, np.nan), where=d > 0)

    def ratio(self, n, d):
        samples = self.samples(n, d)
        good = samples[np.isfinite(samples)]
        den = float(d.sum())
        return {'estimate': float(n.sum()/den) if den else None,
                'ci95': np.quantile(good, [.025, .975]).tolist() if len(good) else [None, None],
                'numerator_sum': float(n.sum()), 'denominator': den,
                'n_pairs': int(np.count_nonzero(d)), 'bootstrap_finite_draws': len(good)}

    def difference(self, an, ad, bn, bd):
        a, b = self.ratio(an, ad), self.ratio(bn, bd)
        diff = self.samples(an, ad) - self.samples(bn, bd)
        good = diff[np.isfinite(diff)]
        return {'estimate': a['estimate']-b['estimate'] if a['estimate'] is not None and b['estimate'] is not None else None,
                'ci95': np.quantile(good, [.025, .975]).tolist() if len(good) else [None, None],
                'left': a, 'right': b, 'bootstrap_finite_draws': len(good)}

    def stat(self, rows, fn, denominator=None):
        denominator = rows if denominator is None else denominator
        return self.ratio(self.vector(rows, fn), self.vector(denominator, lambda r: 1))


def basic(rows, b):
    scoring = {}
    for m in MODES:
        scoring[m] = {'accuracy': b.stat(rows, lambda r: r['correct'][m]),
                      'invalid_non_tie': b.stat(rows, lambda r: r['predictions'][m] is None and not r['ties'][m]),
                      'tie': b.stat(rows, lambda r: r['ties'][m])}
    quality = {q: b.stat(rows, lambda r: r['quality'].get(q, 0)) for q in sorted(set().union(*(r['quality'] for r in rows)))}
    return {'n_pairs': len(rows), 'scoring': scoring, 'score_quality': quality}


def mechanisms(rows, b, modes=MODES):
    out = {'n_pairs': len(rows), 'scoring': {}}
    for m in modes:
        members = lambda r: r['memberships'][m]
        count = lambda r: sum(members(r).values())
        union = [r for r in rows if any(members(r)[k] for k in MECH[:3])]
        exclusive = {}
        for name in ('positional_only', 'lexical_only', 'reflexive_only', 'lexical_reflexive_collision', 'other_collision'):
            def is_category(r, name=name):
                hit = {k for k in MECH[:3] if members(r)[k]}
                if name.endswith('_only'):
                    return hit == {name[:-5]}
                if name == 'lexical_reflexive_collision':
                    return hit == {'lexical', 'reflexive'}
                return len(hit) > 1 and hit != {'lexical', 'reflexive'}
            exclusive[name] = b.stat(rows, is_category, union)
        table = {'accuracy': b.stat(rows, lambda r: r['correct'][m]),
                 'membership': {k: b.stat(rows, lambda r, k=k: members(r)[k]) for k in MECH},
                 'classified_union': b.stat(rows, lambda r: count(r) > 0),
                 'collision': b.stat(rows, lambda r: count(r) > 1),
                 'unclassified_valid': b.stat(rows, lambda r: r['predictions'][m] is not None and count(r) == 0),
                 'invalid_non_tie': b.stat(rows, lambda r: r['predictions'][m] is None and not r['ties'][m]),
                 'tie': b.stat(rows, lambda r: r['ties'][m]),
                 'paper_conditional': {
                     'coverage': b.stat(union, lambda r: 1, rows),
                     'denominator_definition': 'Union of positional/lexical/reflexive; excludes no_effect, invalid and unclassified. No precedence between coincident answers.',
                     'membership': {k: b.stat(rows, lambda r, k=k: members(r)[k], union) for k in MECH[:3]},
                     'exclusive': exclusive}}
        if any(r['novel_answer'] for r in rows):
            table['novel_answer_copy'] = b.stat(rows, lambda r: r['predictions'][m] == r['novel_answer'])
        out['scoring'][m] = table
    return out


def edges(rows, b, p, m, conditional=False):
    include = lambda r: not conditional or any(r['memberships'][m][k] for k in MECH[:3])
    high = [r for r in rows if r['b'] in p['statistics']['edge_positions'] and include(r)]
    low = [r for r in rows if r['b'] in p['statistics']['middle_positions'] and include(r)]
    num = lambda subset: b.vector(subset, lambda r: r['memberships'][m]['positional'])
    den = lambda subset: b.vector(subset, lambda r: 1)
    return b.difference(num(high), den(high), num(low), den(low))


def patch(rows, b, p, baselines):
    r0 = rows[0]
    fmt = r0['format']
    valid = lambda r, mode: all(baselines[(fmt, side, r['pair_id'])]['correct'][mode] for side in ('recipient', 'donor'))
    subsets = {'all': rows,
               'four_distinct': [r for r in rows if r['four_distinct']],
               'both_baseline_correct_official': [r for r in rows if valid(r, 'official_first')],
               'four_distinct_both_baseline_correct_official': [r for r in rows if r['four_distinct'] and valid(r, 'official_first')],
               'both_baseline_correct_full_alias': [r for r in rows if valid(r, 'full_alias')],
               'official_candidate_unique': [r for r in rows if not r['ties']['official_first']]}
    out = {'task': r0['task'], 'format': fmt, 'layer': r0['layer'], 'position_set': r0['position_set'],
           'n_pairs': len(rows), 'metadata_collision_count': sum(r['c_equals_d'] for r in rows),
           'four_distinct_count': sum(r['four_distinct'] for r in rows),
           'subsets': {}, 'edge_minus_middle': {}, 'by_position': {}}
    for name, sub in subsets.items():
        out['subsets'][name] = mechanisms(sub, b)
        out['subsets'][name]['coverage_of_this_group'] = b.stat(sub, lambda r: 1, rows)
        out['edge_minus_middle'][name] = {m: {'unconditional': edges(sub, b, p, m),
                                              'paper_conditional': edges(sub, b, p, m, True)} for m in MODES}
    for pos in range(20):
        out['by_position'][str(pos)] = mechanisms([r for r in rows if r['b'] == pos], b,
                                                  ('official_first', 'official_strict', 'full_context', 'full_alias'))
    out['score_quality'] = basic(rows, b)['score_quality']
    return out


def paired(a, c, b):
    amap = {r['pair_id']: r for r in a}; cmap = {r['pair_id']: r for r in c}
    ids = sorted(amap.keys() & cmap.keys())
    aa, cc = [amap[i] for i in ids], [cmap[i] for i in ids]
    den = b.vector(aa, lambda r: 1)
    diff = lambda fn: b.difference(b.vector(aa, fn), den, b.vector(cc, fn), den)
    out = {'n_matched_pairs': len(ids), 'pair_ids_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
           'scoring': {}, 'score_quality': {}}
    for mode in MODES:
        table = {'accuracy': diff(lambda r: r['correct'][mode]),
                 'membership': {k: diff(lambda r, k=k: r['memberships'][mode][k]) for k in MECH}}
        if any(r['novel_answer'] for r in aa):
            table['novel_answer_copy'] = diff(lambda r: r['predictions'][mode] == r['novel_answer'])
        out['scoring'][mode] = table
    qualities = sorted(set().union(*(r['quality'] for r in aa + cc)))
    out['score_quality'] = {q: diff(lambda r, q=q: r['quality'].get(q, 0)) for q in qualities}
    return out


def task_summary(rows, pairs, split, task, p):
    b = Stats([r['id'] for r in pairs], split, task, p)
    groups = defaultdict(list); baseline_rows = {}
    for r in rows:
        if r['method'] == 'patch':
            key = (r['format'], r['position_set'], r['layer'])
        else:
            key = (r['format'], r['method'])
            baseline_rows[(r['format'], r['method'], r['pair_id'])] = r
        groups[key].append(r)
    for values in groups.values():
        values.sort(key=lambda r: r['pair_id'])
    out = {'n_independent_pairs': len(pairs), 'bootstrap_seed': b.seed,
           'structural_four_distinct': sum(r['four_distinct'] for r in pairs),
           'c_equals_d': sum(r['c_equals_d'] for r in pairs), 'baseline': {}, 'patches': {}, 'contrasts': {}}
    for fmt in p['formats']:
        out['baseline'][fmt] = {side: basic(groups[(fmt, side)], b) for side in ('recipient', 'donor')}
        out['baseline'][fmt]['both_correct'] = {
            mode: b.stat(groups[(fmt, 'recipient')], lambda r: r['correct'][mode] and
                         baseline_rows[(fmt, 'donor', r['pair_id'])]['correct'][mode]) for mode in MODES}
    for (fmt, pos, layer), values in [(k, v) for k, v in groups.items() if len(k) == 3]:
        out['patches'][f'{fmt}__{pos}__{layer}'] = patch(values, b, p, baseline_rows)
    for fmt in p['formats']:
        for pos in p['interventions']['position_sets']:
            for late in (32, 33):
                if (fmt, pos, late) in groups:
                    out['contrasts'][f'layer__{late}__minus__31__{fmt}__{pos}'] = paired(groups[(fmt, pos, late)], groups[(fmt, pos, 31)], b)
    for layer in (31, 32, 33):
        for fmt in p['formats']:
            if (fmt, 'four_suffix', layer) in groups:
                out['contrasts'][f'four_suffix_minus_last_only__{fmt}__{layer}'] = paired(groups[(fmt, 'four_suffix', layer)], groups[(fmt, 'last_only', layer)], b)
        for pos in p['interventions']['position_sets']:
            if ('qwen_canonical', pos, layer) in groups:
                out['contrasts'][f'canonical_minus_literal__{pos}__{layer}'] = paired(groups[('qwen_canonical', pos, layer)], groups[('repo_literal', pos, layer)], b)
    for side in ('recipient', 'donor'):
        out['contrasts'][f'baseline_canonical_minus_literal__{side}'] = paired(groups[('qwen_canonical', side)], groups[('repo_literal', side)], b)
    return out


def criterion(metric, minimum=None, positive_ci=False, strict_positive=False):
    v, lo = metric['estimate'], metric['ci95'][0]
    if v is None or (positive_ci and lo is None):
        return {'pass': None, 'status': 'insufficient_information', 'metric': metric}
    result = (minimum is None or v >= minimum) and (not positive_ci or lo > 0) and (not strict_positive or v > 0)
    return {'pass': result, 'status': 'pass' if result else 'does_not_support', 'metric': metric,
            'criterion': {'minimum_estimate': minimum, 'ci95_lower_strictly_positive': positive_ci,
                          'estimate_strictly_positive': strict_positive}}


def conjunction(values):
    values = [v['pass'] for v in values]
    value = False if any(v is False for v in values) else None if any(v is None for v in values) else True
    return {'pass': value, 'status': 'pass' if value is True else 'does_not_support' if value is False else 'insufficient_information'}


def verify_decisions(audit, actual, splits, engineering):
    competence, core, canonical, late = {}, {}, {}, {}
    for task in ('boxes_answer_box', 'boxes_answer_object'):
        cf = splits['confirmation']['tasks'][task]; missing = splits['missing_payload']['tasks'][task]
        competence[task] = {s: criterion(cf['baseline']['repo_literal'][s]['scoring']['official_first']['accuracy'], .80) for s in ('recipient', 'donor')}
        core[task] = criterion(cf['patches']['repo_literal__last_only__31']['edge_minus_middle']['all']['official_first']['unconditional'], .15, True)
        canonical[task] = criterion(cf['patches']['qwen_canonical__last_only__31']['edge_minus_middle']['all']['official_first']['unconditional'], positive_ci=True)
        key = 'layer__33__minus__31__repo_literal__last_only'
        ordinary = criterion(cf['contrasts'][key]['scoring']['official_first']['membership']['reflexive'], .15, True)
        novel = criterion(missing['contrasts'][key]['scoring']['full_context']['novel_answer_copy'], strict_positive=True)
        alias = criterion(missing['contrasts'][key]['scoring']['full_alias']['novel_answer_copy'], strict_positive=True)
        late[task] = {'ordinary_late_copy': ordinary, 'missing_novel_context_token_direction': novel,
                      'missing_alias_direction_diagnostic_not_gate': alias, **conjunction([ordinary, novel])}
    expected = {'task_competence': {'directions': competence, **conjunction([x for t in competence.values() for x in t.values()])},
                'core_direction': {'directions': core, **conjunction(core.values())},
                'format_robustness': {'directions': canonical, **conjunction(canonical.values())},
                'late_copy': {'directions': late, **conjunction(late.values())}}
    go = conjunction([engineering, expected['task_competence'], expected['core_direction']])
    expected['go_role_extension'] = go
    expected['robust_canonical_anchor'] = conjunction([go, expected['format_robustness']])
    for key, value in expected.items():
        compare(audit, actual[key], value, 'decisions/' + key)
    audit.derived['independently_recomputed_decisions'] = expected


def verify_analysis(audit, protocol, pairs):
    prereg = audit.read(ROOT / 'analysis_preregistration.json')
    manifest = audit.read(ROOT / 'results' / 'analysis_manifest.json')
    summary = audit.read(ROOT / 'results' / 'analysis_summary.json')
    audit.file_hash(ROOT / 'analyze_reproduction.py', prereg['analysis_sha256'], 'analysis source frozen')
    audit.file_hash(ROOT / 'protocol.json', prereg['protocol_sha256'], 'analysis protocol frozen')
    audit.file_hash(ROOT / 'data' / 'manifest.json', prereg['data_manifest_sha256'], 'analysis data frozen')
    audit.file_hash(ROOT / 'results' / 'analysis_summary.json', manifest['analysis_summary_sha256'], 'analysis summary hash')
    audit.file_hash(ROOT / 'results' / 'analysis_records.jsonl', manifest['analysis_records_sha256'], 'analysis records hash')
    audit.file_hash(ROOT / 'analysis_preregistration.json', manifest['preregistration_sha256'], 'analysis prereg hash')
    audit.equal(manifest['analysis_code_sha256'], prereg['analysis_sha256'], 'analysis manifest source')
    audit.equal(manifest['input_sha256'], summary['consumed_artifact_hashes'], 'analysis consumed maps')
    for path, expected in manifest['input_sha256'].items():
        audit.file_hash(path, expected, 'analysis consumed/' + path)
    audit.equal(summary['statistics'], protocol['statistics'], 'analysis statistics config')
    audit.equal(summary['scoring_modes'], list(MODES), 'analysis scoring modes')
    audit.equal(set(summary['splits']), {'smoke', 'confirmation', 'missing_payload'}, 'analysis all splits complete')
    controls = audit.read(ROOT / 'results' / 'smoke' / 'hook_controls.json')
    engineering = summary['engineering']
    mismatches = [r for r in controls['batch_single'] if not r['candidate_argmax_same'] or not r['full_vocab_argmax_same']]
    audit.equal(engineering['batch_single_disagreements'], mismatches, 'batch precision caveats retained')
    audit.equal(engineering['self_patch_exact'], all(r['exact_logits'] for r in controls['self_patch']), 'analysis self control')
    audit.equal(engineering['hook_removal_replay_exact'], all(r['exact_logits'] for r in controls['hook_removal_replay']), 'analysis hook removal')
    audit.equal(engineering['pass'], engineering['self_patch_exact'] and engineering['hook_removal_replay_exact'], 'engineering conjunction')
    normalized_saved = audit.read(ROOT / 'results' / 'analysis_records.jsonl', lines=True)
    by_id = {}
    for row in normalized_saved:
        key = (row['pair_id'], row['format'], row['method'], row['layer'], row['position_set'])
        audit.check(key not in by_id, 'normalized unique record')
        by_id[key] = row
    consumed = set(); expected_splits = {}; compact = []
    for split in ('smoke', 'confirmation', 'missing_payload'):
        execution = audit.read(ROOT / 'results' / split / 'execution_manifest.json')
        freeze = datetime.fromisoformat(prereg['created_utc']).timestamp()
        audit.check(freeze <= execution['frozen_before_inference_utc_epoch'], split + '/analysis frozen before model run')
        raw = audit.read(ROOT / 'results' / split / 'records.jsonl', lines=True)
        normalized = []
        for row in raw:
            key = (row['pair_id'], row['format'], row['method'], row['layer'], row['position_set'])
            norm = normalize(row, pairs[row['pair_id']])
            compare(audit, by_id[key], norm, 'normalized/' + '/'.join(map(str, key)))
            normalized.append(norm); consumed.add(key)
        split_pairs = [p for p in pairs.values() if p['split'] == split]
        expected = {'n_independent_pairs': len(split_pairs), 'n_scored_records': len(raw), 'tasks': {}}
        for task in protocol['sampling']['tasks']:
            task_pairs = [p for p in split_pairs if p['task'] == task]
            if not task_pairs:
                continue
            print('Independent statistics: ' + split + '/' + task, flush=True)
            task_expected = task_summary([r for r in normalized if r['task'] == task], task_pairs, split, task, protocol)
            compare(audit, summary['splits'][split]['tasks'][task], task_expected, 'aggregate/' + split + '/' + task)
            expected['tasks'][task] = task_expected
            for group_name, group in task_expected['patches'].items():
                primary = group['subsets']['all']['scoring']['official_first']
                compact.append({'split': split, 'task': task, 'group': group_name, 'n_pairs': group['n_pairs'],
                                'four_distinct_count': group['four_distinct_count'],
                                'official_membership': {m: primary['membership'][m]['estimate'] for m in MECH},
                                'official_tie': primary['tie']['estimate'],
                                'paper_conditional_coverage': primary['paper_conditional']['coverage']['estimate'],
                                'edge_minus_middle_official': group['edge_minus_middle']['all']['official_first']['unconditional'],
                                'edge_minus_middle_unique_candidates': group['edge_minus_middle']['official_candidate_unique']['official_first']['unconditional'],
                                'full_context_reflexive': group['subsets']['all']['scoring']['full_context']['membership']['reflexive'],
                                'full_alias_reflexive': group['subsets']['all']['scoring']['full_alias']['membership']['reflexive'],
                                'candidate_mass': group['score_quality']['candidate_mass']['estimate']})
        audit.equal(summary['splits'][split]['n_independent_pairs'], expected['n_independent_pairs'], split + '/aggregate independent pair count')
        audit.equal(summary['splits'][split]['n_scored_records'], expected['n_scored_records'], split + '/aggregate score count')
        expected_splits[split] = expected
    audit.equal(consumed, set(by_id), 'all normalized records accounted')
    compact_key = lambda row: (row['split'], row['task'], row['group'])
    compare(audit, sorted(summary['compact_table'], key=compact_key), sorted(compact, key=compact_key), 'compact table')
    verify_decisions(audit, summary['decisions'], expected_splits, engineering)
    audit.derived['aggregate_recomputed'] = 'All six scoring modes, six subsets,20positions, paired layer/site/format contrasts and frozen decisions'
    return summary
