"""CPU raw-score/gate recalculation; same author as runner, not peer review."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
hashes = {}
failures = []
checks = 0


def check(value, name):
    global checks
    checks += 1
    if not value:
        failures.append(name)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path, lines=False):
    path = Path(path)
    hashes[str(path.resolve())] = digest(path)
    with path.open(encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()] if lines else json.load(f)


def interval(rows, differences):
    blocks = sorted({r['block_id'] for r in rows})
    index = {b: i for i, b in enumerate(blocks)}
    fam = {r['block_id']: str(r['family']) for r in rows}
    nums = np.zeros(len(blocks)); dens = np.zeros(len(blocks))
    for r, value in zip(rows, differences):
        nums[index[r['block_id']]] += value
        dens[index[r['block_id']]] += 1
    groups = [[index[b] for b in blocks if fam[b] == family] for family in sorted(set(fam.values()))]
    rng = np.random.default_rng(20261103)
    family_draw = rng.integers(len(groups), size=(5000, len(groups)))
    weights = np.zeros((5000, len(blocks)))
    for fi, group in enumerate(groups):
        occurrences = np.where(family_draw == fi)[0]
        selected = rng.integers(len(group), size=(len(occurrences), len(group)))
        for col in range(len(group)):
            np.add.at(weights, (occurrences, np.asarray(group)[selected[:, col]]), 1.)
    rates = (weights @ nums)/(weights @ dens)
    return float(nums.sum()/dens.sum()), np.quantile(rates, [.025, .975]).tolist()


def main():
    summary = read(ROOT/'results/summary.json')
    protocol = read(ROOT/'protocol.json')
    rows = read(ROOT/'data/rows.jsonl', True)
    read(ROOT/'screen_manifest.json')
    check(summary['complete'] is True, 'complete summary')
    check(len(rows) == 3888 and len({r['id'] for r in rows}) == 3888, 'complete unique data')
    check(summary['model_parameter_hash_before'] == summary['model_parameter_hash_after'], 'unchanged frozen parameters')
    check(summary['screen_manifest_sha256'] == digest(ROOT/'screen_manifest.json'), 'screen frozen manifest hash')
    for mapping, base in ((summary['input_sha256'], None), (summary['output_sha256'], ROOT)):
        for name, expected in mapping.items():
            path = Path(name) if base is None else base/name
            actual = digest(path); hashes[str(path.resolve())] = actual
            check(actual == expected, 'artifact hash/' + name)
    for row in rows:
        t = row['task']; p = row['target_person_slot']; e = row['target_event_index']
        expected = (row['owner_slots'].index(p) if t == 'person_to_experience' else
                    row['reporter_slots'].index(p) if t == 'person_to_report' else
                    row['owner_slots'][e] if t == 'event_to_experiencer' else row['reporter_slots'][e])
        check(expected == row['correct_choice_index'], row['id'] + '/semantic gold')
        letter = 'ABC'[row['option_choice_indices'].index(expected)]
        check(letter == row['correct_letter'], row['id'] + '/rotated gold')
    pred = {}; table = {}
    for method in protocol['models']:
        records = read(ROOT/'results'/f'{method}.predictions.jsonl', True)
        by_id = {r['id']: r for r in records}
        check(len(by_id) == len(records) == len(rows), method + '/unique complete predictions')
        check(set(by_id) == {r['id'] for r in rows}, method + '/prediction ID alignment')
        correct = {}
        for r in rows:
            p = by_id[r['id']]; logits = p['logits']; token = p['top_token_id']
            tie = sum(v == max(logits) for v in logits) > 1
            letter = 'ABC'[token-32] if token in (32, 33, 34) else 'other'
            value = letter == r['correct_letter'] and not tie
            check(p['strict_correct'] == value, method + '/' + r['id'] + '/strict')
            check(p['tie'] == tie and p['invalid'] == (letter == 'other') and p['pred'] == letter, method + '/' + r['id'] + '/output flags')
            check(all(math.isfinite(v) for v in logits), method + '/' + r['id'] + '/finite scores')
            correct[r['id']] = int(value)
        pred[method] = correct
        table[method] = {}
        for task in protocol['tasks']:
            for condition in ('all', 'self', 'cross'):
                chosen = [r for r in rows if r['task'] == task and (condition == 'all' or r['condition'] == condition)]
                count = sum(correct[r['id']] for r in chosen)
                value = count/len(chosen)
                stored = summary['methods'][method][task+'__'+condition]['accuracy']
                check(stored['numerator'] == count and stored['denominator'] == len(chosen), method + '/' + task + '/' + condition + '/counts')
                check(abs(stored['estimate']-value) < 1e-12, method + '/' + task + '/' + condition + '/accuracy')
                if condition == 'all':
                    table[method][task] = {'correct': count, 'total': len(chosen), 'accuracy': value}
    check(digest(ROOT/'results/base_replay.jsonl') == digest(ROOT/'results/base.predictions.jsonl'), 'exact baseline replay')
    baseline_inverse = table['base']['event_to_reporter']['accuracy']
    baseline_ok = baseline_inverse >= protocol['screen']['baseline_inverse_source_accuracy_min']
    decision = summary['decision']
    check(decision['baseline_inverse_source_accuracy'] == baseline_inverse, 'gate inverse baseline')
    check(decision['baseline_inverse_source_at_least80pct'] == baseline_ok, 'gate baseline pass')
    seed_out = {}
    for seed in (17, 29):
        name = f'main_only_s{seed}'
        changes = {}
        for task, field in (('event_to_reporter', 'inverse_source_gain'), ('person_to_report', 'forward_source_gain')):
            subset = [r for r in rows if r['task'] == task]
            delta = [pred[name][r['id']]-pred['base'][r['id']] for r in subset]
            value, ci = interval(subset, delta)
            stored = decision['seeds'][str(seed)][field]
            check(abs(stored['estimate']-value) < 1e-12, f'gate {seed} {field} estimate')
            check(np.allclose(stored['ci95'], ci, atol=1e-12, rtol=0), f'gate {seed} {field} CI')
            changes[field] = {'estimate': value, 'ci95': ci}
        kept = changes['inverse_source_gain']['estimate'] >= -.05-1e-12
        harmed = changes['forward_source_gain']['estimate'] <= -.15+1e-12
        passed = baseline_ok and kept and harmed
        stored = decision['seeds'][str(seed)]
        check(stored['inverse_source_loss_at_most5pp'] == kept and stored['forward_source_loss_at_least15pp'] == harmed and stored['point_criteria_pass'] == passed, f'{seed}/point gate')
        seed_out[str(seed)] = {**changes, 'point_pass': passed}
    passed = baseline_ok and all(s['point_pass'] for s in seed_out.values())
    check(decision['both_seeds_pass'] == passed, 'final frozen AND gate')
    check(decision['candidate_status'] == ('screen_pass_requires_new_heldout_causal_test' if passed else 'reject_directional_preservation_candidate_on_this_screen'), 'candidate disposition')
    result = {'status': 'PASS' if not failures else 'FAIL', 'scope': 'same-author raw score and frozen gate recalculation; not independent peer review',
              'checks': checks, 'failures': failures, 'input_sha256': hashes, 'verifier_sha256': digest(__file__),
              'derived': {'accuracies': table, 'baseline_inverse_source_pass': baseline_ok, 'seeds': seed_out,
                          'screen_pass': passed, 'conclusion': 'Reject directional-preservation candidate on reused DEV; failure does not establish information erasure.'}}
    out = ROOT/'results/verification_gate.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'checks': checks, 'failures': failures, 'baseline_inverse': baseline_inverse, 'seeds': seed_out, 'screen_pass': passed}))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
