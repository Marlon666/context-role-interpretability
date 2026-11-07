"""Prospectively locked, equal-token wording audit. Existing weights; DEV only."""
from pathlib import Path
import argparse
from collections import Counter
import json
import sys
import time
import gc
import hashlib
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'research_rams_roles'
sys.path.insert(0, str(OLD))
import numpy as np
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from prepare_data import read_json, read_lines, dump, dump_lines, sha
from training_runner import SpanModel, load_data, state_hash, window_candidates, aggregate_candidates, selected_links
from causal_runner import patch_output, decoded, stable_seed
from cross_story_runner import canonical_url

P = read_json(HERE / 'protocol.json')
OUT = HERE / 'results'
BS = 16

def log(**kw):
    print(json.dumps(dict(time=time.time(), **kw)), flush=True)

def subset(data, roles):
    oldq = [i for i, q in enumerate(data['queries']) if q['role'] in roles]
    oldr = [r for i in oldq for r in data['queries'][i]['window_rows']]
    qmap = {v: i for i, v in enumerate(oldq)}
    rmap = {v: i for i, v in enumerate(oldr)}
    queries = [dict(data['queries'][i], window_rows=[rmap[r] for r in data['queries'][i]['window_rows']]) for i in oldq]
    rows = [dict(data['rows'][i], query_index=qmap[data['rows'][i]['query_index']]) for i in oldr]
    return dict(arrays={k: v[oldr].copy() for k, v in data['arrays'].items()}, rows=rows, queries=queries, events=data['events'])

def inputs(data, rows, condition, tokens):
    ids = data['arrays']['input_ids'][rows].copy()
    masks = data['arrays']['input_mask'][rows]
    if condition != 'canonical':
        ids[:, 3] = [tokens[condition][data['queries'][data['rows'][r]['query_index']]['role']] for r in rows]
    return dict(input_ids=torch.as_tensor(ids, device='cuda', dtype=torch.long), attention_mask=torch.as_tensor(masks, device='cuda', dtype=torch.long))

def prepare():
    lock = HERE / 'preparation.json'
    if lock.exists():
        raise RuntimeError('Preparation exists; do not overwrite a frozen study')
    pretrained = read_json(OLD / 'protocol.json')['models']['pretrained_path']
    tok = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
    roles = sorted(P['aliases'])
    tokens = dict(canonical={}, alias={}, wrong_role={})
    for i, role in enumerate(roles):
        for cond, word in [('canonical', role), ('alias', P['aliases'][role]), ('wrong_role', roles[(i+1) % len(roles)])]:
            ids = tok.encode(word, add_special_tokens=False)
            assert len(ids) == 1 and ids[0] != tok.unk_token_id, (role, word, ids)
            tokens[cond][role] = ids[0]
        assert tokens['canonical'][role] != tokens['alias'][role]
    dev = load_data('dev')
    pairs = [p for p in read_lines(OLD / 'results/cross_story_dev/pairs.jsonl') if p['stratum'] == 'opposite_order' and p['role_a'] in roles and p['role_b'] in roles]
    for data in [dev, load_data('train')]:
        for row_idx, row in enumerate(data['rows']):
            role = data['queries'][row['query_index']]['role']
            if role in roles:
                assert data['arrays']['input_ids'][row_idx, 3] == tokens['canonical'][role]
                assert data['arrays']['input_mask'][row_idx, 3:11].tolist() == [1,0,0,0,0,0,0,0]
    for p in pairs:
        assert p['role_positions'] == [3]
        assert p['canonical_source_url'] != p['donor_canonical_source_url']
        assert p['recipient_order'] != p['donor_order']
    dump_lines(HERE / 'pairs.jsonl', pairs)
    sources = [HERE / 'protocol.json', Path(__file__), HERE / 'pairs.jsonl', OLD / 'training_runner.py', OLD / 'prepare_data.py', OLD / 'causal_runner.py', OLD / 'cross_story_runner.py', OLD / 'results/repeated/selected_checkpoint_manifest.json']
    for split in ('train','dev'):
        sources.extend(OLD / 'data' / f'{name}_{split}{ext}' for name, ext in [('encoded','.npz'),('rows','.jsonl'),('queries','.jsonl'),('events','.jsonl')])
    d = subset(dev, roles)
    dump(lock, dict(created_epoch=time.time(), protocol=P, hashes={str(f.resolve()): sha(f) for f in sources}, tokens=tokens,
                    natural_queries=len(d['queries']), natural_rows=len(d['rows']), natural_gold=sum(len(q['gold_spans']) for q in d['queries']),
                    natural_sources=len({canonical_url(q['source_url']) for q in d['queries']}), causal_cases=len(pairs), causal_sources=len({p['canonical_source_url'] for p in pairs}),
                    pairs_per_role=Counter(p['role_b'] for p in pairs), no_new_neural_outputs=True))
    log(stage='prepared', queries=len(d['queries']), pairs=len(pairs))

def check_lock():
    prep = read_json(HERE / 'preparation.json')
    for f, h in prep['hashes'].items():
        assert sha(f) == h, f
    return prep

@torch.inference_mode()
def natural(model, data, cond, tokens, threshold, out):
    logits = []
    for i in range(0, len(data['rows']), BS):
        rows = list(range(i, min(i+BS, len(data['rows']))))
        logits.append(model(**inputs(data, rows, cond, tokens)).cpu().numpy())
    z = np.concatenate(logits)
    np.savez_compressed(out / f'natural_{cond}.npz', logits=z)
    ag = aggregate_candidates(window_candidates(z, data), data['queries'])
    _, keep = selected_links(ag, data['queries'], threshold)
    records = []
    for q, pred in zip(data['queries'], keep):
        spans = sorted([c['start_word'], c['end_word']] for c in pred)
        gold = sorted(q['gold_spans'])
        hit = sum((Counter(map(tuple, gold)) & Counter(map(tuple, spans))).values())
        records.append(dict(id=q['id'], source=canonical_url(q['source_url']), role=q['role'], gold=gold, pred=spans, correct=hit, predicted=len(spans), gold_count=len(gold), exact=spans==gold))
    dump_lines(out / f'natural_{cond}.jsonl', records)
    c, n, g = (sum(r[k] for r in records) for k in ('correct','predicted','gold_count'))
    log(stage='natural', condition=cond, f1=2*c/(n+g), correct=c, predicted=n, gold=g)

@torch.inference_mode()
def cache(model, data, rows, cond, tokens):
    out = {}
    rows = sorted(set(rows))
    for i in range(0, len(rows), BS):
        rr = rows[i:i+BS]
        h = model.encoder(**inputs(data, rr, cond, tokens), output_hidden_states=True, return_dict=True)
        z = model.span_head(h.last_hidden_state).cpu().numpy()
        for j, r in enumerate(rr):
            out[r] = dict(logits=z[j].copy(), states={k:h.hidden_states[k][j,3:4].cpu().clone() for k in (0,2,6)})
    return out

@torch.inference_mode()
def causal(model, dev, train, pairs, tokens, threshold, out):
    rc = {c:cache(model, dev, [p[k] for p in pairs for k in ('row_a','row_b')], c, tokens) for c in ('canonical','alias')}
    dc = {c:cache(model, train, [p[k] for p in pairs for k in ('donor_row_a','donor_row_b')], c, tokens) for c in ('canonical','alias')}
    conditions = P['causal_conditions']
    sanity = []
    records = []
    for begin in range(0, len(pairs), BS):
        ps = pairs[begin:begin+BS]
        xx = inputs(dev, [p['row_a'] for p in ps], 'canonical', tokens)
        positions = [[3]] * len(ps)
        astate = torch.stack([rc['canonical'][p['row_a']]['states'][2] for p in ps]).cuda()
        bstate = torch.stack([dc['alias'][p['donor_row_b']]['states'][2] for p in ps]).cuda()
        natural_a = model(**xx)
        expected_a = torch.as_tensor(np.stack([rc['canonical'][p['row_a']]['logits'] for p in ps]), device='cuda')
        def check(z, expected, label):
            error = float((z-expected).abs().max())
            assert error < 1e-4, (label, error)
            sanity.append(dict(label=label, error=error))
        check(natural_a, expected_a, 'cached_replay')
        zs = []
        norms = []
        def patched(layer, val):
            module = model.encoder.embeddings if layer==0 else model.encoder.transformer.layer[layer-1]
            hook = module.register_forward_hook(lambda m, args, output:patch_output(output, positions, val))
            try: return model(**xx)
            finally: hook.remove()
        check(patched(2, astate), natural_a, 'self')
        v0 = torch.stack([rc['canonical'][p['row_b']]['states'][0] for p in ps]).cuda()
        expected_b = torch.as_tensor(np.stack([rc['canonical'][p['row_b']]['logits'] for p in ps]), device='cuda')
        check(patched(0, v0), expected_b, 'embedding_reproduces_B')
        v6 = torch.stack([dc['alias'][p['donor_row_b']]['states'][6] for p in ps]).cuda()
        # Only query logits can differ at the final layer; they are invalid answer endpoints.
        z6 = patched(6, v6)
        mask = torch.ones_like(z6, dtype=torch.bool); mask[:,3] = False
        check(z6[mask], natural_a[mask], 'final_query_no_effect')
        for cond in conditions:
            if cond.startswith('random'):
                vals = []
                for j,p in enumerate(ps):
                    rng = np.random.default_rng(stable_seed(p['id'], cond, 'wording'))
                    direction = torch.as_tensor(rng.normal(size=(1,768)), device='cuda', dtype=torch.float32)
                    vals.append(astate[j] + direction / direction.norm() * (bstate[j]-astate[j]).norm())
                val = torch.stack(vals)
            else:
                style = 'alias' if 'alias' in cond else 'canonical'
                key = 'donor_row_b' if cond.startswith('cross') else 'donor_row_a'
                val = torch.stack([dc[style][p[key]]['states'][2] for p in ps]).cuda()
            zz = patched(2, val)
            zs.append(zz.cpu().numpy())
            norms.append((val-astate).flatten(1).norm(dim=1).cpu().numpy())
        check(model(**xx), natural_a, 'restore')
        norms = np.stack(norms)
        for ci,cond in enumerate(conditions):
            if cond.startswith('random'): assert np.allclose(norms[ci], norms[1], rtol=1e-5, atol=1e-5)
        za = np.stack([rc['canonical'][p['row_a']]['logits'] for p in ps])
        zb = np.stack([rc['canonical'][p['row_b']]['logits'] for p in ps])
        zsa = np.stack([rc['alias'][p['row_a']]['logits'] for p in ps])
        zsb = np.stack([rc['alias'][p['row_b']]['logits'] for p in ps])
        np.savez_compressed(out / f'causal_{begin:05}.npz', logits=np.stack(zs), canonical_a=za, canonical_b=zb, alias_a=zsa, alias_b=zsb, norms=norms, indices=np.arange(begin,begin+len(ps)))
        for j,p in enumerate(ps):
            predictions = {c:sorted(decoded(zs[ci][j],dev,p,threshold)) for ci,c in enumerate(conditions)}
            predictions.update({c:sorted(decoded(z[j],dev,p,threshold)) for c,z in [('natural_A',za),('natural_B',zb),('natural_alias_A',zsa),('natural_alias_B',zsb)]})
            records.append(dict(id=p['id'], source=p['canonical_source_url'], role_a=p['role_a'], role_b=p['role_b'], gold_a=p['gold_a'], gold_b=p['gold_b'], predictions=predictions))
        log(stage='causal_batch', done=begin+len(ps), total=len(pairs))
    dump_lines(out / 'causal_predictions.jsonl', records)
    dump(out / 'sanity.json', dict(status='PASS', checks=len(sanity), max_error=max(s['error'] for s in sanity), details=sanity))

def run(seed):
    prep = check_lock()
    out = OUT / f'seed_{seed}'
    if (out / 'execution.json').exists():
        raise RuntimeError('Execution exists; use a fresh study for changes')
    out.mkdir(parents=True, exist_ok=True)
    selected = read_json(OLD / 'results/repeated/selected_checkpoint_manifest.json')['selected'][f'full_s{seed}']
    cp = selected['checkpoint']
    assert sha(cp['path']) == cp['sha256']
    model = SpanModel(read_json(OLD / 'protocol.json')['models']['pretrained_path']).cuda().eval()
    model.load_state_dict(load_file(cp['path']))
    before = state_hash(model)
    assert before == cp['state_hash']
    dump(out / 'execution.json', dict(started_epoch=time.time(), seed=seed, checkpoint=cp, threshold=selected['threshold'], preparation_sha256=sha(HERE/'preparation.json'), device=torch.cuda.get_device_name(), torch=torch.__version__, precision='FP32', test_inference=False, training=False))
    dev = load_data('dev'); train = load_data('train')
    d = subset(dev, P['aliases'])
    for cond in P['natural_conditions']:
        natural(model, d, cond, prep['tokens'], selected['threshold'], out)
    causal(model, dev, train, read_lines(HERE/'pairs.jsonl'), prep['tokens'], selected['threshold'], out)
    assert state_hash(model) == before
    files = [p for p in out.iterdir() if p.is_file()]
    dump(out / 'completion.json', dict(completed_epoch=time.time(), status='COMPLETE', unchanged_weights=True, model_state_hash=before, hashes={p.name:sha(p) for p in files}))
    log(stage='seed_complete', seed=seed)
    del model; gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--prepare', action='store_true'); ap.add_argument('--run', action='store_true'); ap.add_argument('--seed', type=int, choices=P['seeds'])
    args = ap.parse_args()
    if args.prepare: prepare()
    if args.run:
        for seed in ([args.seed] if args.seed else P['seeds']): run(seed)
