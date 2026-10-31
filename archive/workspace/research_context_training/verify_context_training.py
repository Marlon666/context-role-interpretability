"""Independent CPU-only audit of continuation, raw outputs and frozen gates.

Never imports engine/run_training/source_channel/prepare_data/analyze_results.
Missing final artifacts fail explicitly; --preparation-only is a narrower audit.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['USE_TORCH'] = '0'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
METHODS = ('baseline', 'remove_context', 'remove_response_normmatched', 'random_norm_101',
           'random_norm_202', 'remove_add_context', 'restore_original', 'baseline_replay')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0; self.failures = []; self.hashes = {}; self.derived = {}

    def check(self, condition, name, detail=None):
        self.checks += 1
        if not condition:
            self.failures.append({'check': name, 'detail': detail})

    def equal(self, actual, expected, name):
        self.check(actual == expected, name, None if actual == expected else {'actual': actual, 'expected': expected})

    def near(self, actual, expected, name, atol=1e-8, rtol=1e-6):
        valid = actual is None and expected is None
        if actual is not None and expected is not None:
            valid = math.isfinite(float(actual)) and math.isfinite(float(expected)) and math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=rtol)
        self.check(valid, name, None if valid else {'actual': actual, 'expected': expected})

    def read(self, path, lines=False):
        path = Path(path); self.hashes[str(path.resolve())] = sha(path)
        with path.open(encoding='utf-8-sig') as f:
            return [json.loads(s) for s in f if s.strip()] if lines else json.load(f)

    def npz(self, path):
        path = Path(path); self.hashes[str(path.resolve())] = sha(path)
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k].copy() for k in f.files}

    def file(self, path, expected, name):
        path = Path(path); value = sha(path); self.hashes[str(path.resolve())] = value
        self.equal(value, expected, name)

    def array(self, actual, expected, name, atol=1e-8, rtol=1e-6):
        actual, expected = np.asarray(actual), np.asarray(expected)
        self.equal(actual.shape, expected.shape, name+'/shape')
        if actual.shape == expected.shape:
            self.check(bool(np.isfinite(actual).all() and np.isfinite(expected).all() and
                            np.allclose(actual, expected, atol=atol, rtol=rtol)), name+'/values',
                       {'maximum_abs_difference': float(np.max(np.abs(actual-expected))) if actual.size else 0})

    def finish(self, preparation=False):
        scope = 'prepared data and fixed schedules' if preparation else 'complete experiment'
        out = ROOT/'results'/('verification_preparation_independent.json' if preparation else 'verification_context_training.json')
        record = {'status': 'PASS' if not self.failures else 'FAIL', 'scope': scope,
                  'checks': self.checks, 'failed_checks': len(self.failures), 'failures': self.failures,
                  'input_sha256': self.hashes, 'verifier_sha256': sha(__file__), 'derived': self.derived,
                  'limitations': ['Saved scalar training losses and gradient diagnostics cannot reconstruct unsaved forward activations or replay optimization.',
                                  'This verifies implementation and measurements, not the semantic validity of correspondence as empathy.',
                                  'Old test texts/results were previously observed; this remains an exploratory extension.',
                                  'The source-channel intervention code and this audit share an author; root separately reviewed and smoke-tested that module.']}
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                  default=lambda x: sorted(x) if isinstance(x, set) else str(x))+'\n', encoding='utf-8')
        print(json.dumps({'status': record['status'], 'scope': scope, 'checks': self.checks,
                          'failed_checks': len(self.failures), 'output': str(out)}, ensure_ascii=True))
        return bool(self.failures)


def compare(a, actual, expected, label):
    if isinstance(expected, dict):
        a.equal(set(actual), set(expected), label+'/keys')
        for k in expected:
            if k in actual: compare(a, actual[k], expected[k], label+'/'+str(k))
    elif isinstance(expected, (list, tuple)):
        a.equal(len(actual), len(expected), label+'/length')
        for i, (x, y) in enumerate(zip(actual, expected)): compare(a, x, y, label+'/'+str(i))
    elif isinstance(expected, (float, np.floating)):
        a.near(actual, expected, label)
    else:
        a.equal(actual, expected, label)


def auc(y, score):
    y, score = np.asarray(y), np.asarray(score)
    positive, negative = int((y == 1).sum()), int((y == 0).sum())
    if not positive or not negative: return None
    order = np.argsort(score, kind='stable'); ranked = score[order]
    starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1])+1]
    ends = np.r_[starts[1:], len(y)]
    ranks = np.empty(len(y), dtype=np.float64)
    for start, end in zip(starts, ends): ranks[order[start:end]] = (start+1+end)/2
    return float((ranks[y == 1].sum()-positive*(positive+1)/2)/(positive*negative))


def metrics(y, logits):
    y = np.asarray(y); logits = np.asarray(logits, dtype=np.float64)
    margin = logits[:, 1]-logits[:, 0]; pred = margin > 0
    f1 = []
    for c in (0, 1):
        tp = ((y == c) & (pred == c)).sum(); fp = ((y != c) & (pred == c)).sum(); fn = ((y == c) & (pred != c)).sum()
        den = 2*tp+fp+fn; f1.append(float(2*tp/den) if den else 0.)
    return {'n': len(y), 'macro_f1': sum(f1)/2, 'accuracy': float((pred == y).mean()),
            'auc': auc(y, margin), 'per_class_f1': f1}


def cross_entropy(y, logits):
    logits = np.asarray(logits, dtype=np.float64)
    return np.logaddexp(logits[:, 0], logits[:, 1])-logits[np.arange(len(y)), np.asarray(y, dtype=int)]


def quartet_metrics(quartets, scores, dtype=np.float64):
    scores = np.asarray(scores, dtype=dtype).reshape(-1, 4)
    result = {}
    for policy in ('random', 'hard'):
        sub = scores[[i for i, q in enumerate(quartets) if q['policy'] == policy]]
        interaction = sub[:, 0]+sub[:, 3]-sub[:, 1]-sub[:, 2]
        result[policy] = {'n_quartets': len(sub),
                          'quartet_accuracy': float(np.mean((interaction > 0)+.5*(interaction == 0))),
                          'ties': int((interaction == 0).sum()), 'mean_interaction': float(interaction.mean()),
                          'row_auc': auc(np.tile([1, 0, 0, 1], len(sub)), sub.ravel())}
    return result


def verify_data(a, protocol, tokenize=True):
    manifest = a.read(ROOT/'preparation_manifest.json')
    for key in ('source_hashes', 'data_hashes'):
        for name, expected in manifest[key].items(): a.file(name, expected, key+'/'+name)
    a.file(ROOT/'preparation_audit.json', manifest['audit_hash'], 'preparation audit hash')
    a.file(ROOT/'lexical_baselines.json', manifest['lexical_summary_hash'], 'lexical baseline summary hash')
    old = Path(protocol['old_root'])
    original = a.read(old/'data/natural_split.jsonl', True)
    original_by_pair = {r['pair']: r for r in original}
    a.equal(len(original_by_pair), len(original), 'original unique pair IDs')
    tok = None
    if tokenize:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(old/'models'/protocol['model'], local_files_only=True)
    data, groups_by_split = {}, {}
    def check_encoding(r):
        label = 'encoding/'+r['id']
        ids, att = r['input_ids'], r['attention_mask']
        nr, nc = r['response_length'], r['context_length']
        n = nr+nc+3; cs = nr+2; ce = cs+nc
        a.equal(len(ids), 256, label+'/width')
        a.equal(att, [1]*n+[0]*(256-n), label+'/attention')
        a.equal(r['response_mask'], [0]+[1]*nr+[0]*(255-nr), label+'/response mask')
        a.equal(r['context_mask'], [0]*cs+[1]*nc+[0]*(256-ce), label+'/context mask')
        a.equal([ids[0], ids[nr+1], ids[ce]], [101, 102, 102], label+'/structural tokens')
        a.equal(ids[n:], [0]*(256-n), label+'/right padding')
        a.equal(r['context_start'], cs, label+'/context start')
        a.equal(r['context_end'], ce, label+'/context end')
        if tok:
            response = tok.encode(r['response'], add_special_tokens=False)
            context = tok.encode(r['context'], add_special_tokens=False)
            rv = response[:160]; cv = context[:253-len(rv)]
            expected = [101]+rv+[102]+cv+[102]
            expected += [0]*(256-len(expected))
            a.equal(ids, expected, label+'/independent token IDs')
            a.equal([nr, nc], [len(rv), len(cv)], label+'/truncation budgets')
            a.equal(r['response_truncated'], len(response)>len(rv), label+'/response truncation')
            a.equal(r['context_truncated'], len(context)>len(cv), label+'/context truncation')
            a.equal(r['visible_response'], tok.decode(rv, skip_special_tokens=False), label+'/visible response')
            a.equal(r['visible_context'], tok.decode(cv, skip_special_tokens=False), label+'/visible context')
    for split in ('train', 'val', 'test'):
        natural = a.read(ROOT/'data'/f'natural_{split}.jsonl', True)
        quartets = a.read(ROOT/'data'/f'quartets_{split}.jsonl', True)
        nmap = {r['pair']: r for r in natural}; groups_by_split[split] = {r['group'] for r in natural}
        a.equal(set(nmap), {r['pair'] for r in original if r['split'] == split}, split+'/original pair preservation')
        representatives = {}
        for r in sorted(natural, key=lambda r: r['pair']): representatives.setdefault(r['group'], r)
        for r in natural:
            oldrow = original_by_pair[r['pair']]
            for current, oldkey in (('label', 'label'), ('level', 'level'), ('group', 'group'), ('split', 'split'),
                                    ('sp_id', 'sp_id'), ('rp_id', 'rp_id'), ('context', 'seeker_post'), ('response', 'response_post')):
                a.equal(r[current], oldrow[oldkey], r['id']+'/'+current)
            a.equal(r['label'], int(r['level'] == 2), r['id']+'/Interpretations threshold')
            check_encoding(r)
        for policy in ('random', 'hard'):
            sub = [q for q in quartets if q['policy'] == policy]
            sources = [g for q in sub for g in q['source_groups']]
            a.equal(len(sources), len(set(sources)), split+'/'+policy+'/disjoint quartet source groups')
            a.check(abs(2*sum(q['shuffled_orientation'] for q in sub)-len(sub)) <= 1, split+'/'+policy+'/balanced random orientations')
            for q in sub:
                a.equal([r['cell'] for r in q['rows']], [[0,0],[0,1],[1,0],[1,1]], q['id']+'/four-cell order')
                pair = [representatives[g] for g in q['source_groups']]
                a.equal(q['source_pair_ids'], [r['pair'] for r in pair], q['id']+'/label-free representative')
                a.equal(pair[0]['response_length'], pair[1]['response_length'], q['id']+'/equal response WordPiece length')
                for r in q['rows']:
                    ci, ri = r['ci'], r['ri']; correct = int(ci == ri)
                    a.check('label' not in r and 'level' not in r, r['id']+'/no invented empathy label')
                    a.equal(r['context'], pair[ci]['context'], r['id']+'/context source')
                    a.equal(r['response'], pair[ri]['response'], r['id']+'/response source')
                    a.equal(r['correspondence_label'], correct, r['id']+'/correspondence target')
                    a.equal(r['shuffled_label'], correct ^ q['shuffled_orientation'], r['id']+'/shuffled target')
                    a.equal(r['context_group'], pair[ci]['group'], r['id']+'/context group')
                    a.equal(r['response_group'], pair[ri]['group'], r['id']+'/response group')
                    check_encoding(r)
        data[split] = {'natural': natural, 'quartets': quartets, 'cells': [r for q in quartets for r in q['rows']]}
    for one, two in (('train','val'), ('train','test'), ('val','test')):
        a.check(not groups_by_split[one] & groups_by_split[two], one+'/'+two+'/group isolation')
    a.derived['dataset'] = {s: {'natural': len(d['natural']), 'source_groups': len(groups_by_split[s]),
                               'quartets': dict(Counter(q['policy'] for q in d['quartets']))} for s,d in data.items()}
    return data


def schedule(seed, train, protocol):
    rng = np.random.default_rng(seed+20261104)
    cfg = protocol['training']; main_queue = []; aux_queue = {p: [] for p in protocol['quartets']['policies']}
    groups = {p: np.asarray([i for i,q in enumerate(train['quartets']) if q['policy'] == p]) for p in aux_queue}
    result = []
    for step in range(1, cfg['steps']+1):
        while len(main_queue) < cfg['main_batch_size']: main_queue += rng.permutation(len(train['natural'])).tolist()
        mi = main_queue[:cfg['main_batch_size']]; main_queue = main_queue[cfg['main_batch_size']:]
        qi = []
        for p,count in cfg['aux_policy_counts'].items():
            while len(aux_queue[p]) < count: aux_queue[p] += rng.permutation(groups[p]).tolist()
            qi += aux_queue[p][:count]; aux_queue[p] = aux_queue[p][count:]
        result.append({'step':step,'main_indices':mi,'quartet_indices':qi,'aux_cell_indices':[4*q+c for q in qi for c in range(4)]})
    return result


def verify_frozen(a, protocol, data):
    manifest = a.read(ROOT/'results/execution_manifest.json')
    for name, expected in manifest['sources'].items(): a.file(ROOT/name, expected, 'frozen source/'+name)
    for name, expected in manifest['starting_checkpoints'].items(): a.file(name, expected, 'initial checkpoint/'+name)
    for name, expected in manifest['schedules'].items(): a.file(ROOT/name, expected, 'schedule hash/'+name)
    for seed in protocol['seeds']:
        saved = a.read(ROOT/'schedules'/f'seed_{seed}.json')
        a.equal(saved, schedule(seed, data['train'], protocol), f'{seed}/independent schedule regeneration')
    return manifest


def ordered_model_keys():
    keys = ['distilbert.embeddings.word_embeddings.weight', 'distilbert.embeddings.position_embeddings.weight',
            'distilbert.embeddings.LayerNorm.weight', 'distilbert.embeddings.LayerNorm.bias']
    for layer in range(6):
        prefix = f'distilbert.transformer.layer.{layer}.'
        for module in ('attention.q_lin','attention.k_lin','attention.v_lin','attention.out_lin',
                       'sa_layer_norm','ffn.lin1','ffn.lin2','output_layer_norm'):
            keys.extend(prefix+module+'.'+param for param in ('weight','bias'))
    keys.extend(module+'.'+param for module in ('pre_classifier','classifier') for param in ('weight','bias'))
    return ['empathy_model.'+k for k in keys]+['membership.weight','membership.bias']


def state_digest(tensors):
    h = hashlib.sha256()
    for key in ordered_model_keys():
        x = np.ascontiguousarray(tensors[key])
        if x.dtype != np.float32: raise AssertionError('Expected FP32 master parameters during autocast training')
        h.update(f'{key}:torch.float32:{tuple(x.shape)}'.encode())
        h.update(x.tobytes())
    return h.hexdigest()


def load_safetensors(a, path):
    a.hashes[str(Path(path).resolve())] = sha(path)
    with safe_open(path, framework='numpy') as f: return {k: f.get_tensor(k) for k in f.keys()}


def verify_training(a, protocol, manifest):
    locked = a.read(ROOT/'results/final_checkpoint_manifest.json')
    a.file(ROOT/'results/execution_manifest.json', locked['execution_manifest_sha256'], 'checkpoint lock execution hash')
    expected_tags = {f'{arm}_s{seed}' for seed in protocol['seeds'] for arm in protocol['training']['arms']}
    a.equal(set(locked['checkpoints']), expected_tags, 'all9 fixed final checkpoints')
    cfg = protocol['training']; model_hashes = {}
    events = a.read(ROOT/'results/events.jsonl', True)
    for seed in protocol['seeds']:
        path = Path(protocol['old_root'])/protocol['start_checkpoint_pattern'].format(seed=seed)/'model.safetensors'
        old = load_safetensors(a, path)
        aux = a.npz(ROOT/'results'/f'initial_aux_s{seed}.npz')
        initial = {'empathy_model.'+k:v for k,v in old.items()}
        initial.update({'membership.'+k:v for k,v in aux.items()})
        a.equal(set(initial), set(ordered_model_keys()), f'{seed}/known complete parameter schema')
        initial_hash = state_digest(initial); model_hashes[f'initial_s{seed}'] = initial_hash
        for arm in cfg['arms']:
            tag = f'{arm}_s{seed}'
            log = a.read(ROOT/'results/training'/f'{tag}.json')
            a.equal(log['complete'], True, tag+'/training complete')
            a.equal(log['steps'], 400, tag+'/400 fixed steps')
            a.equal(log['starting_state_hash'], initial_hash, tag+'/identical full initial state')
            a.equal(log['selected_on_test'], False, tag+'/no test selection')
            a.equal(log['main_exposures'], 6400, tag+'/main exposures')
            a.equal(log['aux_exposures'], 6400, tag+'/aux forward exposures')
            history = log['training']; a.equal([h['step'] for h in history], list(range(1,401)), tag+'/complete history')
            for h in history:
                step = h['step']; expected_loss = h['main_loss']+(0 if arm == 'main_only' else .5*h['aux_loss'])
                a.near(h['combined_loss'], expected_loss, tag+f'/{step}/loss equation', atol=2e-6)
                for name in ('main_loss','aux_loss','combined_loss','gradient_norm_before_clip'):
                    a.check(math.isfinite(h[name]) and h[name] >= 0, tag+f'/{step}/finite '+name)
                factor = step/40 if step < 40 else max(0., (400-step)/360)
                a.array(h['learning_rates_after_step'], [2e-5*factor,1e-3*factor], tag+f'/{step}/fixed LR', atol=1e-15)
                expected_diag = step in (1,100,200,300,400)
                a.equal(h['gradient_diagnostic'] is not None, expected_diag, tag+f'/{step}/fixed gradient sample')
                if expected_diag:
                    diag = h['gradient_diagnostic']
                    a.equal(set(diag), {'empathy_model.distilbert.transformer.layer.0.attention.q_lin.weight',
                                        'empathy_model.distilbert.transformer.layer.5.attention.q_lin.weight',
                                        'empathy_model.pre_classifier.weight'}, tag+'/fixed gradient sites')
                    for value in diag.values():
                        a.check(all(math.isfinite(x) for x in value.values()) and value['main_norm'] >= 0 and value['aux_norm'] >= 0 and abs(value['cosine']) <= 1+1e-6, tag+'/gradient diagnostic bounds')
            cp = locked['checkpoints'][tag]
            a.file(cp['path'], cp['sha256'], tag+'/locked checkpoint')
            a.equal(log['checkpoint_sha256'], cp['sha256'], tag+'/checkpoint training log agreement')
            final = load_safetensors(a, cp['path'])
            a.equal(set(final), set(initial), tag+'/complete final state')
            final_hash = state_digest(final); model_hashes[tag] = final_hash
            a.equal(log['final_state_hash'], final_hash, tag+'/reconstructed final state hash')
            unchanged_aux = all(np.array_equal(final['membership.'+k], aux[k]) for k in aux)
            a.equal(unchanged_aux, arm == 'main_only', tag+'/aux head update policy')
            a.equal(log['auxiliary_head_unchanged'], unchanged_aux, tag+'/aux update log')
            for name, saved in log['parameter_changes_l2'].items():
                delta = final['empathy_model.'+name].astype(np.float64)-old[name]
                norm = float(np.linalg.norm(delta))
                # Original torch float32 reduction differs mildly from float64 accumulation.
                a.near(saved, norm, tag+'/substantive update/'+name, atol=1e-6, rtol=2e-5)
                a.check(norm > 0, tag+'/actual nonzero update/'+name)
            a.equal([v['step'] for v in log['dev']], [100,200,300,400], tag+'/fixed monitoring points')
            completed = [e for e in events if e['event'] == 'training_complete' and e.get('tag') == tag]
            a.equal(len(completed), 1, tag+'/single completion event')
            if completed: a.check(completed[0]['time'] < locked['locked_before_test_epoch'], tag+'/trained before checkpoint lock')
            del final
        del initial, old
    a.derived['training'] = {'runs': 9, 'steps_per_run': 400, 'main_exposures_per_run':6400,
                             'aux_forward_exposures_per_run':6400, 'aux_learning_main_only':False,
                             'checkpoint_and_initial_state_hashes_recomputed':True}
    return locked, model_hashes


def predictions(a, path, rows):
    records = a.read(path, True)
    a.equal([r['id'] for r in records], [r['id'] for r in rows], str(path)+'/row order')
    result = {head: np.asarray([r[head+'_logits'] for r in records],dtype=np.float64) for head in ('empathy','membership')}
    for head, logits in result.items():
        a.equal(logits.shape, (len(rows),2), str(path)+'/'+head+'/shape')
        a.check(bool(np.isfinite(logits).all()), str(path)+'/'+head+'/finite')
    return result


def verify_probe(a, protocol, data, seed):
    probe = a.read(ROOT/'results'/f'frozen_probe_s{seed}.json')
    features = a.npz(ROOT/'results'/f'frozen_features_s{seed}.npz')
    a.equal(set(features), {'train','val','test'}, f'probe{seed}/feature splits')
    for split, x in features.items():
        a.equal(x.shape, (len(data[split]['cells']),768), f'probe{seed}/{split}/feature shape')
        a.check(bool(np.isfinite(x).all()), f'probe{seed}/{split}/finite features')
    train = features['train'].astype(np.float64)
    mean = train.mean(0); variance = train.var(0)
    eps = np.finfo(np.float64).eps; n = len(train)
    constant = variance <= n*eps*variance+(n*mean*eps)**2
    scale = np.sqrt(variance); scale[constant] = 1.
    a.array(probe['scaler_mean'], mean, f'probe{seed}/train-only scaler mean')
    a.array(probe['scaler_scale'], scale, f'probe{seed}/train-only scaler scale')
    a.equal([c['C'] for c in probe['candidates']], protocol['baselines']['frozen_encoder_probe']['C_grid'], f'probe{seed}/C grid')
    choices = []
    for candidate in probe['candidates']:
        point = quartet_metrics(data['val']['quartets'], candidate['validation_margins'])
        compare(a, candidate['validation'], point, f'probe{seed}/C{candidate["C"]}/DEV metrics')
        choices.append(np.mean([point[p]['quartet_accuracy'] for p in ('random','hard')]))
    best = int(np.argmax(choices))
    a.equal(probe['selected_C'], probe['candidates'][best]['C'], f'probe{seed}/DEV-only selection smallest tie')
    coef = np.asarray(probe['coefficients']); intercept = np.asarray(probe['intercept'])
    a.equal(coef.shape, (1,768), f'probe{seed}/linear coefficient shape')
    for split in ('val','test'):
        # sklearn transforms the saved float32 features in-place in float32.
        x = features[split].copy(); x -= np.asarray(probe['scaler_mean']); x /= np.asarray(probe['scaler_scale'])
        margins = (x @ coef.T+intercept).ravel()
        saved = probe['predictions'][split]
        a.equal(saved['ids'], [r['id'] for r in data[split]['cells']], f'probe{seed}/{split}/IDs')
        a.array(saved['margins'], margins, f'probe{seed}/{split}/reconstructed linear scores', atol=1e-7)
        compare(a, saved['metrics'], quartet_metrics(data[split]['quartets'], margins), f'probe{seed}/{split}/metrics')
        if split == 'val':
            a.array(saved['margins'], probe['candidates'][best]['validation_margins'], f'probe{seed}/selected DEV margin equality')
    return probe


def verify_evaluation(a, protocol, data, locked, state_hashes):
    integrity = a.read(ROOT/'results/integrity.json')
    start = a.read(ROOT/'results/evaluation_start.json')
    a.equal(integrity['status'], 'PASS', 'evaluation integrity status')
    a.equal(integrity['models_evaluated'], 12, 'all12 initial/final model evaluations')
    a.equal(integrity['all9_checkpoints_locked_before_test'], True, 'all checkpoints locked before TEST')
    a.check(locked['locked_before_test_epoch'] < start['epoch'], 'independent checkpoint lock chronology')
    a.file(ROOT/'results/final_checkpoint_manifest.json', start['final_checkpoint_manifest_sha256'], 'evaluation lock hash')
    for relative, expected in integrity['prediction_hashes'].items(): a.file(ROOT/relative, expected, 'evaluation output/'+relative)
    a.equal(set(integrity['model_state_hashes']), set(state_hashes), 'all evaluated model hashes')
    for tag, expected in state_hashes.items():
        for side in ('before','after'): a.equal(integrity['model_state_hashes'][tag][side], expected, tag+'/'+side+' actual checkpoint state')
        a.equal(integrity['model_state_hashes'][tag]['identical'], True, tag+'/no eval parameter mutation')
    descriptive = a.read(ROOT/'results/descriptive_summary.json')
    output = {}; mech_output = {}; baseline_batch_drift = {}
    for seed in protocol['seeds']:
        for arm in ('initial', *protocol['training']['arms']):
            tag = f'{arm}_s{seed}'; output[tag] = {}
            for split in (('train','val','test') if arm == 'initial' else ('val','test')):
                d = data[split]
                natural = predictions(a, ROOT/'results/predictions'/f'{tag}_{split}_natural.jsonl', d['natural'])
                cells = predictions(a, ROOT/'results/predictions'/f'{tag}_{split}_correspondence.jsonl', d['cells'])
                output[tag][split] = {'natural':natural,'correspondence':cells}
                # Descriptive runner computations use the original NumPy float32 outputs.
                n32 = natural['empathy'].astype(np.float32)
                point = metrics([r['label'] for r in d['natural']], np.column_stack([np.zeros(len(n32)), np.diff(n32,axis=1).ravel()]))
                qp = {head: quartet_metrics(d['quartets'], np.diff(cells[head].astype(np.float32),axis=1).ravel(), dtype=np.float32) for head in ('empathy','membership')}
                expected = {'main':point,'auxiliary':qp['membership'],'empathy_interaction':qp['empathy']}
                compare(a, descriptive[f'{tag}_{split}'], expected, tag+'/'+split+'/descriptive summary')
                if split == 'val' and arm != 'initial':
                    training = a.read(ROOT/'results/training'/f'{tag}.json')
                    compare(a, training['dev'][-1], {'step':400, **expected}, tag+'/step400 DEV replay')
            if arm == 'initial': verify_probe(a, protocol, data, seed)
            meta = a.read(ROOT/'results/mechanism'/f'{tag}.json')
            arrays = a.npz(ROOT/'results/mechanism'/f'{tag}.npz')
            a.equal(set(arrays), {m+'__'+h+'_logits' for m in METHODS for h in ('empathy','membership')}, tag+'/all intervention outputs')
            a.equal([r['id'] for r in meta['rows']], [r['id'] for r in data['test']['natural']], tag+'/mechanism row alignment')
            for name, arr in arrays.items():
                a.equal(arr.shape, (452,2), tag+'/'+name+'/shape')
                a.check(bool(np.isfinite(arr).all()), tag+'/'+name+'/finite')
            for method in ('restore_original','baseline_replay'):
                for head in ('empathy','membership'):
                    a.array(arrays[method+'__'+head+'_logits'], arrays['baseline__'+head+'_logits'], tag+'/'+method+'/'+head+'/exact', atol=0,rtol=0)
            settings = meta['settings']
            a.equal(settings['layer'], 5, tag+'/fixed final layer')
            a.equal(settings['heads'], list(range(12)), tag+'/all12 fixed heads')
            a.equal(settings['random_seeds'], [101,202], tag+'/fixed random controls')
            for key in ('reconstruction_pass','restore_original_exact','baseline_replay_exact','non_cls_unchanged'):
                a.equal(meta['checks'][key], True, tag+'/engineering/'+key)
            a.equal(meta['checks']['response_normmatch_invalid_rows'], 0, tag+'/valid response norm controls')
            for row, natural in zip(meta['rows'], data['test']['natural']):
                label = tag+'/'+row['id']
                nr, nc = natural['response_length'], natural['context_length']
                for key,value in {'response_tokens':nr,'context_tokens':nc,'first_sep_position':nr+1,'final_sep_position':nr+nc+2,'attended_tokens':nr+nc+3}.items():
                    a.equal(row[key],value,label+'/'+key)
                for key in ('mask_partition_exact','attention_mask_matches_prepared','response_normmatch_valid'):
                    a.equal(row[key], True, label+'/'+key)
                for method in ('remove_context','remove_response_normmatched','random_norm_101','random_norm_202'):
                    a.near(row['actual_intervention_norms'][method],row['context_preproj_norm'],label+'/'+method+'/norm match',atol=2e-5,rtol=2e-5)
                a.equal(row['actual_intervention_norms']['restore_original'],0,label+'/restored input unchanged')
                bound = settings['reconstruction_atol']+settings['reconstruction_rtol']*row['cls_preproj_norm']
                a.check(row['reconstruction_max_abs_error'] <= bound,label+'/reconstruction conservative norm bound')
                a.check(row['source_partition_max_abs_error'] < 2e-5,label+'/source contribution partition')
            for key, rowkey in (('max_reconstruction_abs_error','reconstruction_max_abs_error'),('max_addback_roundtrip_abs_error','addback_roundtrip_max_abs_error')):
                a.near(meta['checks'][key],max(r[rowkey] for r in meta['rows']),tag+'/'+key)
            for head in ('empathy','membership'):
                error = float(np.max(np.abs(arrays['remove_add_context__'+head+'_logits']-arrays['baseline__'+head+'_logits'])))
                a.near(meta['checks']['max_addback_'+head+'_logit_error'],error,tag+'/addback '+head+' drift')
            native = output[tag]['test']['natural']['empathy']; control = arrays['baseline__empathy_logits'].astype(np.float64)
            baseline_batch_drift[tag] = {'max_abs_logit_difference':float(np.max(np.abs(native-control))),
                                         'prediction_disagreements':int(((native[:,1]>native[:,0])!=(control[:,1]>control[:,0])).sum())}
            mech_output[tag] = {'arrays':arrays,'metadata':meta}
    a.equal(set(descriptive), {f'{tag}_{s}' for tag,records in output.items() for s in records}, 'all descriptive entries')
    a.derived['ordinary_vs_mechanism_batch_drift'] = baseline_batch_drift
    a.derived['evaluation'] = {'models':12,'all_interventions':list(METHODS),'raw_predictions_and_metadata_complete':True}
    return output, mech_output


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--preparation-only',action='store_true')
    parser.add_argument('--skip-tokenization',action='store_true'); args = parser.parse_args()
    a = Audit()
    try:
        protocol = a.read(ROOT/'protocol.json'); causal = a.read(ROOT/'causal_protocol.json')
        data = verify_data(a, protocol, tokenize=not args.skip_tokenization)
        manifest = verify_frozen(a, protocol, data)
        if not args.preparation_only:
            locked, state_hashes = verify_training(a, protocol, manifest)
            raw, mechanism = verify_evaluation(a, protocol, data, locked, state_hashes)
            from verify_context_analysis import verify_analysis
            helper=ROOT/'verify_context_analysis.py';a.hashes[str(helper.resolve())]=sha(helper)
            verify_analysis(a, protocol, causal, data, raw, mechanism)
    except Exception as error:
        a.check(False, 'missing_input_or_audit_exception', {'type':type(error).__name__,'message':str(error)})
    return a.finish(args.preparation_only)


if __name__ == '__main__':
    raise SystemExit(main())
