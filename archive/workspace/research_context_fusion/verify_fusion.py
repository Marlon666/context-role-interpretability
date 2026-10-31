"""Independent CPU audit of explicit context fusion.

Does not import the experiment engine, runner or analyzer. No model forward or
GPU initialization. Missing artifacts are an explicit failure, never a pass.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
ARMS = ('response_only', 'context_CE', 'context_CE_plus_correspondence')
SEEDS = (17, 29, 43)
HEADS = ('empathy', 'membership')
CONDITIONS = ('baseline', 'gate0', 'random_norm_101', 'random_norm_202',
              'blind_context_mean', 'uniform_context', 'restore_original', 'baseline_replay')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0; self.failures = []; self.hashes = {}; self.derived = {}
    def check(self, value, name, detail=None):
        self.checks += 1
        if not bool(value): self.failures.append(dict(check=name, detail=detail))
    def equal(self, actual, expected, name):
        self.check(actual == expected, name, None if actual == expected else dict(actual=actual, expected=expected))
    def near(self, actual, expected, name, atol=1e-8, rtol=1e-6):
        ok = actual is None and expected is None
        if actual is not None and expected is not None:
            ok = math.isfinite(float(actual)) and math.isfinite(float(expected)) and math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=rtol)
        self.check(ok, name, None if ok else dict(actual=actual, expected=expected))
    def read(self, path, lines=False):
        path = Path(path); self.hashes[str(path.resolve())] = sha(path)
        with path.open(encoding='utf-8-sig') as f:
            return [json.loads(s) for s in f if s.strip()] if lines else json.load(f)
    def file(self, path, expected=None, name=None):
        path = Path(path); digest = sha(path); self.hashes[str(path.resolve())] = digest
        if expected is not None: self.equal(digest, expected, name or str(path))
        return digest
    def npz(self, path):
        self.file(path)
        with np.load(path, allow_pickle=False) as f: return {k: f[k].copy() for k in f.files}
    def array(self, actual, expected, name, atol=1e-8, rtol=1e-6):
        x, y = np.asarray(actual), np.asarray(expected)
        self.equal(x.shape, y.shape, name + '/shape')
        if x.shape == y.shape:
            self.check(np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x, y, atol=atol, rtol=rtol), name + '/values',
                       dict(max_abs=float(np.max(np.abs(x.astype(float)-y.astype(float)))) if x.size else 0.))


def compare(a, actual, expected, key):
    if isinstance(expected, dict):
        a.equal(set(actual), set(expected), key + '/keys')
        for k in expected:
            if k in actual: compare(a, actual[k], expected[k], key + '/' + str(k))
    elif isinstance(expected, (list, tuple)):
        a.equal(len(actual), len(expected), key + '/length')
        for i, (x, y) in enumerate(zip(actual, expected)): compare(a, x, y, key + '/' + str(i))
    elif isinstance(expected, (float, np.floating)): a.near(actual, expected, key)
    else: a.equal(actual, expected, key)


def auc(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    positive, negative = scores[y == 1], scores[y == 0]
    return float(np.mean((positive[:, None] > negative[None, :]) + .5 * (positive[:, None] == negative[None, :])))


def metrics(y, logits):
    y = np.asarray(y); z = np.asarray(logits, dtype=np.float64)
    margin = z[:, 1] - z[:, 0]; pred = margin > 0
    f1 = []
    for label in (0, 1):
        tp = np.sum((pred == label) & (y == label)); fp = np.sum((pred == label) & (y != label)); fn = np.sum((pred != label) & (y == label))
        f1.append(float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.)
    return dict(n=len(y), macro_f1=float(np.mean(f1)), accuracy=float(np.mean(pred == y)), auc=auc(y, margin), per_class_f1=f1)


def ce(y, logits):
    z = np.asarray(logits, dtype=np.float64); mx = z.max(1)
    return mx + np.log(np.exp(z - mx[:, None]).sum(1)) - z[np.arange(len(y)), y]


def descriptive_quartet(quartets, logits):
    # Runner stores FP32 and computes this descriptive table in that precision.
    z = np.asarray(logits, dtype=np.float32); x = (z[:, 1] - z[:, 0]).reshape(-1, 4)
    result = {}
    for policy in ('random', 'hard'):
        s = x[[i for i, q in enumerate(quartets) if q['policy'] == policy]]
        inter = (s[:, 0] - s[:, 2]) - (s[:, 1] - s[:, 3])
        result[policy] = dict(n_quartets=len(s), quartet_accuracy=float(np.mean((inter > 0) + .5 * (inter == 0))),
                              ties=int(np.sum(inter == 0)), mean_interaction=float(inter.mean()), row_auc=auc(np.tile([1, 0, 0, 1], len(s)), s.ravel()))
    return result


def verify_data(a, protocol):
    prep = a.read(ROOT / 'data/prepared_manifest.json')
    for name, digest in prep['source_hashes'].items(): a.file(ROOT / name, digest, 'frozen source/' + name)
    for name, digest in prep['input_hashes'].items(): a.file(name, digest, 'prepared input/' + name)
    for name, digest in prep['output_hashes'].items(): a.file(ROOT / name, digest, 'prepared output/' + name)
    source = Path(protocol['data_root']); data = {}; groups = {}
    prior = a.read(source.parent / 'results/verification_context_training.json')
    a.equal(prior['status'], 'PASS', 'previous complete source data audit PASS')
    for split, expected_n, expected_q in (('train', 2113, 995), ('val', 451, 185), ('test', 452, 193)):
        natural = a.read(source / f'natural_{split}.jsonl', True)
        quartets = a.read(source / f'quartets_{split}.jsonl', True)
        for kind in ('natural', 'quartets'):
            path = str((source / f'{kind}_{split}.jsonl').resolve())
            a.equal(a.hashes[path], prior['input_sha256'][path], 'unchanged previously independently audited source/' + path)
        cells = [r for q in quartets for r in q['rows']]
        data[split] = dict(natural=natural, quartets=quartets, cells=cells)
        a.equal(len(natural), expected_n, split + '/natural count')
        a.equal(Counter(q['policy'] for q in quartets), Counter(random=expected_q, hard=expected_q), split + '/quartet counts')
        groups[split] = {r['group'] for r in natural}; bypair = {r['pair']: r for r in natural}
        a.equal(len(bypair), len(natural), split + '/unique natural IDs')
        encoded = a.npz(ROOT / 'data' / f'{split}_encoded.npz')
        a.equal(set(encoded), {f'{k}__{s}_{t}' for k in ('natural', 'cells') for s in ('response', 'context') for t in ('input_ids', 'attention_mask')}, split + '/encoded keys')
        for kind, rows in (('natural', natural), ('cells', cells)):
            a.equal(len({r['id'] for r in rows}), len(rows), split + '/' + kind + '/unique IDs')
            for i, row in enumerate(rows):
                a.equal(row['split'], split, row['id'] + '/split')
                if kind == 'natural': a.equal(row['label'], int(row['level'] == 2), row['id'] + '/binary human label')
                else: a.check('label' not in row, row['id'] + '/no invented empathy label')
                ids = row['input_ids']; rm = row['response_mask']; cm = row['context_mask']; attention = row['attention_mask']
                a.equal(len(ids), 256, row['id'] + '/original width')
                a.check(not any(r and c for r, c in zip(rm, cm)), row['id'] + '/mask disjoint')
                a.check(all(not (r or c) or m for r, c, m in zip(rm, cm, attention)), row['id'] + '/body attended')
                for segment, width in (('response', 162), ('context', 255)):
                    body = [v for v, m in zip(ids, row[segment + '_mask']) if m]
                    seq = [101] + body + [102]; length = len(seq)
                    a.array(encoded[f'{kind}__{segment}_input_ids'][i], seq + [0] * (width-length), row['id'] + '/' + segment + '/exact visible IDs', 0, 0)
                    a.array(encoded[f'{kind}__{segment}_attention_mask'][i], [1] * length + [0] * (width-length), row['id'] + '/' + segment + '/structural mask', 0, 0)
        for q in quartets:
            a.equal([r['cell'] for r in q['rows']], [[0, 0], [0, 1], [1, 0], [1, 1]], q['id'] + '/four cells')
            for r in q['rows']:
                a.equal(r['correspondence_label'], int(r['ci'] == r['ri']), r['id'] + '/provenance label')
                for seg, pairkey in (('response', 'response_pair_id'), ('context', 'context_pair_id')):
                    original = bypair[r[pairkey]]
                    body = lambda z: [v for v, m in zip(z['input_ids'], z[seg + '_mask']) if m]
                    a.equal(body(r), body(original), r['id'] + '/' + seg + '/paired original visible content')
        for policy in ('random', 'hard'):
            donor = a.read(ROOT / 'data' / f'donors_{split}_{policy}.json')
            expected = []
            ix = {r['pair']: i for i, r in enumerate(natural)}
            for q in quartets:
                if q['policy'] != policy: continue
                for i in (0, 1):
                    rp, dp = q['source_pair_ids'][i], q['source_pair_ids'][1-i]
                    expected.append(dict(recipient_index=ix[rp], donor_index=ix[dp], recipient_id=natural[ix[rp]]['id'],
                                         donor_context_pair_id=dp, quartet_id=q['id'], recipient_cell=[i, i], donor_context_cell=[1-i, i]))
            expected.sort(key=lambda x: x['recipient_index'])
            compare(a, donor['rows'], expected, split + '/' + policy + '/donor manifest')
    for x, y in (('train', 'val'), ('train', 'test'), ('val', 'test')): a.check(groups[x].isdisjoint(groups[y]), x + '/' + y + '/source groups disjoint')
    natural = data['train']['natural']; ranked = sorted(range(len(natural)), key=lambda i: (hashlib.sha256(('fusion_blind_context|' + natural[i]['pair']).encode()).hexdigest(), natural[i]['pair']))
    selected, used = [], set()
    for i in ranked:
        if natural[i]['group'] in used: continue
        selected.append(i); used.add(natural[i]['group'])
        if len(selected) == 8: break
    compare(a, prep['blind_train_contexts'], [{k: r[k] for k in ('id', 'pair', 'group', 'context_length')} | dict(index=i) for i in selected for r in [natural[i]]], 'blind anchor model-independent TRAIN selection')
    a.derived['data'] = {'natural_counts': {s: len(d['natural']) for s, d in data.items()}, 'blind_context_ids': [natural[i]['id'] for i in selected], 'original_visible_tokens_exact': True}
    return data, prep


def read_predictions(a, path, rows):
    records = a.read(path, True)
    a.equal([r['id'] for r in records], [r['id'] for r in rows], str(path) + '/row alignment')
    out = {}
    for h in HEADS:
        out[h] = np.asarray([r[h + '_logits'] for r in records], dtype=np.float32)
        a.equal(out[h].shape, (len(rows), 2), str(path) + '/' + h + '/shape')
        a.check(np.isfinite(out[h]).all(), str(path) + '/' + h + '/finite')
    return out


def reconstruct_heads(a, tag, components, mechanism):
    # Only CPU dense arithmetic on saved downstream weights; no transformer.
    path = ROOT / 'checkpoints' / f'{tag}.safetensors'; a.file(path)
    with safe_open(path, framework='numpy') as f:
        weights = {k: f.get_tensor(k).astype(np.float64) for k in f.keys() if k.startswith(('pre_classifier.', 'classifier.', 'membership.'))}
    r = components['response_cls'].astype(np.float64); gate = 0 if tag.startswith('response_only_') else 1
    route = {'baseline': 'actual_A', 'gate0': None, 'blind_context_mean': 'blind_A', 'uniform_context': 'uniform_A',
             'random_norm_101': 'random_A_101', 'random_norm_202': 'random_A_202', 'restore_original': 'actual_A', 'baseline_replay': 'actual_A'}
    maxerror = 0.
    for condition, key in route.items():
        z = r if gate == 0 or key is None else r + components[key].astype(np.float64)
        h = np.maximum(z @ weights['pre_classifier.weight'].T + weights['pre_classifier.bias'], 0)
        for head, name in (('empathy', 'classifier'), ('membership', 'membership')):
            predicted = h @ weights[name + '.weight'].T + weights[name + '.bias']
            actual = mechanism[condition + '__' + head + '_logits']
            maxerror = max(maxerror, float(np.abs(predicted-actual).max()))
            a.array(actual, predicted, tag + '/' + condition + '/' + head + '/independent downstream reconstruction', atol=3e-5, rtol=5e-6)
    return maxerror


def verify_outputs(a, data, training):
    integrity = a.read(ROOT / 'results/integrity.json'); descriptive = a.read(ROOT / 'results/descriptive_summary.json')
    a.equal(integrity['status'], 'PASS', 'integrity PASS'); a.equal(integrity['models_evaluated'], 9, 'all nine evaluated')
    for name, digest in integrity['prediction_hashes'].items(): a.file(ROOT / name, digest, 'raw integrity hash/' + name)
    raw, mechanisms, donor_raw = {}, {}, {}; drift = {}; maximum = 0.
    # Torch is used only as the documented CPU random-number primitive, never
    # to instantiate an experiment module or perform a network forward pass.
    import torch
    torch.set_num_threads(2)
    for seed in SEEDS:
        for arm in ARMS:
            tag = f'{arm}_s{seed}'; raw[tag] = {}
            model_integrity = a.read(ROOT / 'results/integrity_models' / f'{tag}.json')
            verified_state = training['final_states'][tag]
            for key in ('state_before', 'state_after'):
                a.equal(model_integrity[key], verified_state['state_hash'], tag + '/' + key + '/actual checkpoint hash')
            for key in ('context_before', 'context_after'):
                a.equal(model_integrity[key], verified_state['component_hashes']['context_encoder'], tag + '/' + key + '/actual frozen context hash')
            a.equal(model_integrity['blind_cache_repeat_exact'], True, tag + '/repeat frozen-context encoding')
            a.equal(model_integrity['gate0_and_blind_quartet_fixed_response_invariance_exact'], True, tag + '/reported quartet invariance')
            for split in ('val', 'test'):
                raw[tag][split] = {}
                for kind in ('natural', 'correspondence'):
                    rows = data[split]['natural' if kind == 'natural' else 'cells']
                    raw[tag][split][kind] = read_predictions(a, ROOT / 'results/predictions' / f'{tag}_{split}_{kind}.jsonl', rows)
                saved = descriptive[tag + '_' + split]
                compare(a, saved['main'], metrics([r['label'] for r in data[split]['natural']], raw[tag][split]['natural']['empathy']), tag + '/' + split + '/descriptive main')
                for key, head in (('auxiliary', 'membership'), ('empathy_interaction', 'empathy')):
                    compare(a, saved[key], descriptive_quartet(data[split]['quartets'], raw[tag][split]['correspondence'][head]), tag + '/' + split + '/' + key)
            mech = a.npz(ROOT / 'results/mechanism' / f'{tag}.npz'); mechanisms[tag] = mech
            component = a.npz(ROOT / 'results/mechanism' / f'{tag}_components.npz')
            meta = a.read(ROOT / 'results/mechanism' / f'{tag}.json')
            a.equal(set(mech), {c + '__' + h + '_logits' for c in CONDITIONS for h in HEADS}, tag + '/mechanism complete conditions')
            a.equal([r['id'] for r in meta['rows']], [r['id'] for r in data['test']['natural']], tag + '/mechanism alignment')
            for k, x in mech.items(): a.equal(x.shape, (452, 2), tag + '/' + k + '/shape'); a.check(np.isfinite(x).all(), tag + '/' + k + '/finite')
            for k, x in component.items(): a.equal(x.shape, (452, 8, 768) if k == 'blind_A_components' else (452, 768), tag + '/' + k + '/shape'); a.check(np.isfinite(x).all(), tag + '/' + k + '/finite')
            a.array(component['blind_A'], component['blind_A_components'].astype(np.float64).mean(1), tag + '/eight context vector mean', atol=3e-6, rtol=3e-6)
            gate = 0 if arm == 'response_only' else 1
            cnorm = np.linalg.norm(component['actual_A'].astype(np.float64), axis=1)
            for seed_random in (101, 202):
                direction = []
                for row in data['test']['natural']:
                    digest = hashlib.sha256(f"fusion_random|{seed_random}|{row['id']}".encode()).digest()
                    gen = torch.Generator(device='cpu'); gen.manual_seed(int.from_bytes(digest[:8], 'big') % (2**63-1))
                    x = torch.randn(768, generator=gen, dtype=torch.float32).numpy().astype(np.float64)
                    direction.append(x / np.linalg.norm(x))
                expected = np.stack(direction) * (gate * cnorm[:, None])
                a.array(component[f'random_A_{seed_random}'], expected, tag + f'/independent random replacement {seed_random}', atol=3e-6, rtol=3e-6)
            for i, row in enumerate(meta['rows']):
                for name, vector in (('context_contribution_norm', 'actual_A'), ('response_cls_norm', 'response_cls'), ('blind_contribution_norm', 'blind_A'), ('uniform_contribution_norm', 'uniform_A')):
                    a.near(row[name], np.linalg.norm(component[vector][i].astype(float)), tag + '/' + row['id'] + '/' + name, atol=3e-6, rtol=3e-6)
                a.near(row['effective_contribution_norm'], gate * cnorm[i], tag + '/' + row['id'] + '/effective norm', atol=3e-6, rtol=3e-6)
                a.near(row['attention_valid_sum'], 1, tag + '/attention unit mass', atol=2e-6)
                a.equal(row['attention_padding_mass'], 0., tag + '/attention padding zero')
            for h in HEADS:
                for condition in ('restore_original', 'baseline_replay'):
                    a.array(mech[condition + '__' + h + '_logits'], mech['baseline__' + h + '_logits'], tag + '/' + condition + '/' + h + '/bit exact', 0, 0)
                if gate == 0:
                    for condition in CONDITIONS: a.array(mech[condition + '__' + h + '_logits'], mech['baseline__' + h + '_logits'], tag + '/' + condition + '/response only invariant', 0, 0)
            drift[tag] = {h: float(np.max(np.abs(mech['baseline__' + h + '_logits'] - raw[tag]['test']['natural'][h]))) for h in HEADS}
            maximum = max(maximum, reconstruct_heads(a, tag, component, mech))
            donor_raw[tag] = {}
            for policy in ('random', 'hard'):
                donor = a.npz(ROOT / 'results/mechanism' / f'{tag}_donor_{policy}.npz'); donor_raw[tag][policy] = donor
                dm = a.read(ROOT / 'results/mechanism' / f'{tag}_donor_{policy}.json')
                original = a.read(ROOT / 'data' / f'donors_test_{policy}.json')
                compare(a, dm['rows'], original['rows'], tag + '/' + policy + '/donor row alignment')
                for h in HEADS:
                    a.array(donor['donor_context__' + h + '_logits'], donor['donor_contribution_patch__' + h + '_logits'], tag + '/' + policy + '/complete entrance equivalence/' + h, 0, 0)
                    a.array(donor['gate0_original__' + h + '_logits'], donor['gate0_donor__' + h + '_logits'], tag + '/' + policy + '/g0 donor invariance/' + h, 0, 0)
            raw[tag]['quartet_conditions'] = {}
            for condition in ('gate0', 'blind_context_mean', 'uniform_context'):
                pred = read_predictions(a, ROOT / 'results/predictions' / f'{tag}_test_correspondence_{condition}.jsonl', data['test']['cells'])
                raw[tag]['quartet_conditions'][condition] = pred
                compare(a, descriptive[tag + '_test_correspondence_' + condition], {h: descriptive_quartet(data['test']['quartets'], pred[h]) for h in HEADS}, tag + '/' + condition + '/quartet descriptive')
                if condition != 'uniform_context':
                    for h in HEADS:
                        x = pred[h].reshape(-1, 4, 2)
                        a.array(x[:, 0], x[:, 2], tag + '/' + condition + '/' + h + '/R0 invariance', 0, 0)
                        a.array(x[:, 1], x[:, 3], tag + '/' + condition + '/' + h + '/R1 invariance', 0, 0)
    a.derived['engineering'] = dict(downstream_float64_reconstruction_max_abs=maximum, different_batch_baseline_max_logit_drift=drift,
                                   same_batch_restore_and_replay_exact=True, context_invariance_controls_exact=True)
    return raw, mechanisms, donor_raw


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--preparation-only', action='store_true'); args = parser.parse_args()
    audit = Audit()
    try:
        protocol = audit.read(ROOT / 'protocol.json'); causal = audit.read(ROOT / 'causal_protocol.json')
        data, prep = verify_data(audit, protocol)
        if not args.preparation_only:
            from verify_fusion_training import audit_training
            audit.file(ROOT / 'verify_fusion_training.py')
            audit.read(ROOT / 'results/preflight.json')  # Required technical smoke, not a newly rerun forward.
            record = audit_training(ROOT)
            audit.checks += record['checks']; audit.failures += record['failures']; audit.hashes.update(record['input_sha256'])
            audit.derived['training'] = record.get('derived', {})
            raw, mechanism, donor = verify_outputs(audit, data, record['derived'])
            from verify_fusion_analysis import verify_analysis
            verify_analysis(audit, protocol, causal, data, raw, mechanism, donor)
    except Exception as error:
        audit.check(False, 'complete audit execution', dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
    output = ROOT / 'results' / ('verification_fusion_preparation.json' if args.preparation_only else 'verification_fusion.json')
    audit.file(__file__)
    record = dict(status='PASS' if not audit.failures else 'FAIL', scope='prepared data only' if args.preparation_only else 'complete experiment',
                  checks=audit.checks, failed_checks=len(audit.failures), failures=audit.failures, input_sha256=audit.hashes, derived=audit.derived,
                  limitations=['Audit PASS establishes saved-artifact consistency, not the scientific hypothesis.',
                               'Correspondence measures observed dialogue provenance and may be solved by lexical overlap.',
                               'The original test was previously observed; this is an exploratory extension.',
                               'Saved scalar losses cannot independently replay unsaved training forwards or optimization.',
                               'Downstream head reconstruction checks saved states and interventions, not a second transformer inference.',
                               'Bootstrap intervals describe data uncertainty for the three fixed fitted runs, not a training-seed population.'])
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=lambda x: sorted(x) if isinstance(x, set) else str(x)) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=record['status'], checks=audit.checks, failed_checks=len(audit.failures), output=str(output)), ensure_ascii=True))
    return bool(audit.failures)


if __name__ == '__main__': raise SystemExit(main())
