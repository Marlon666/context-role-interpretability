"""Matched canonical-only and multi-wording training on source-disjoint RAMS stories."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'research_rams_roles'
sys.path.insert(0, str(OLD))
from cross_story_runner import canonical_url
from prepare_data import dump, read_json, read_lines, sha
from training_runner import SpanModel, load_data, matching_loss, seed_all, state_hash

SEEDS = (17, 29, 43)
ARMS = ('canonical', 'mixed')
EPOCHS = 3
BATCH_SIZE = 16
ROLE_SLICE = slice(3, 11)
SPLIT_SALT = 'rams-multiwording-20261107-v1'
CRITERIA = dict(epochs=EPOCHS, batch_size=BATCH_SIZE, encoder_lr=3e-5, head_lr=3e-5,
                warmup_fraction=0.1, weight_decay=0.01, clip_norm=1.0, threshold=0.0)
ASSETS = ('encoded_train.npz', 'rows_train.jsonl', 'queries_train.jsonl', 'events_train.jsonl')


def digest(text):
    return hashlib.sha256(text.encode('utf8')).digest()


def prepare_split():
    """Select entire source URLs by a prespecified salted hash, before model outputs."""
    queries = read_lines(OLD / 'data/queries_train.jsonl')
    rows = read_lines(OLD / 'data/rows_train.jsonl')
    holdout_sources = set()
    train_sources = set()
    holdout_indices = []
    train_indices = []
    holdout_roles = Counter()
    train_roles = Counter()
    holdout_queries = []
    train_queries = []
    for qi, query in enumerate(queries):
        source = canonical_url(query['source_url'])
        if not source:
            raise ValueError('Missing source URL')
        group = int.from_bytes(digest(f'{SPLIT_SALT}|{source}')[:8], 'big') % 5
        if group == 0:
            holdout_sources.add(source)
            holdout_indices.extend(query['window_rows'])
            holdout_roles[query['role']] += 1
            holdout_queries.append(qi)
        else:
            train_sources.add(source)
            train_indices.extend(query['window_rows'])
            train_roles[query['role']] += 1
            train_queries.append(qi)
    assert train_sources.isdisjoint(holdout_sources)
    assert sorted(train_indices + holdout_indices) == list(range(len(rows)))
    split = dict(split_salt=SPLIT_SALT, hash_rule='first eight bytes, big endian, modulo 5; bucket zero held out',
                 input_split='official TRAIN', train_row_indices=sorted(train_indices),
                 holdout_row_indices=sorted(holdout_indices), train_query_indices=train_queries,
                 holdout_query_indices=holdout_queries, train_source_count=len(train_sources),
                 holdout_source_count=len(holdout_sources), training_query_counts=dict(train_roles),
                 holdout_query_counts=dict(holdout_roles), source_overlap=0,
                 input_sha256={name:sha(OLD / 'data' / name) for name in ASSETS})
    target = HERE / 'split.json'
    if target.exists():
        assert read_json(target) == split, 'Existing split differs from the fixed source hash rule'
    else:
        dump(target, split)
    print(json.dumps(dict(train_rows=len(train_indices), holdout_rows=len(holdout_indices),
                          train_sources=len(train_sources), holdout_sources=len(holdout_sources))), flush=True)
    return split


def apply_role_field(ids, mask, pieces, pad_id=0):
    """Replace role-slot contents in writable NumPy batches, preserving story offsets."""
    if ids.shape != mask.shape or ids.ndim != 2 or len(pieces) != len(ids):
        raise ValueError('Expected aligned two-dimensional IDs, masks and one wording per row')
    for i, tokens in enumerate(pieces):
        if tokens is None:
            continue
        if not 1 <= len(tokens) <= 8:
            raise ValueError('The eight-token role slot cannot represent this wording')
        ids[i, ROLE_SLICE] = pad_id
        mask[i, ROLE_SLICE] = 0
        ids[i, 3:3 + len(tokens)] = tokens
        mask[i, 3:3 + len(tokens)] = 1
    return ids, mask


def schedule(seed, size):
    rng = np.random.default_rng(seed)
    return [rng.permutation(size).astype(np.int64) for _ in range(EPOCHS)]


def prepare_training_arrays(data, indices):
    names = ('input_ids', 'input_mask', 'start_valid', 'end_valid', 'targets')
    arrays = {name: data['arrays'][name][indices].copy() for name in names}
    last = arrays['input_mask'].shape[1] - np.argmax(arrays['input_mask'][:, ::-1], axis=1)
    assert (arrays['targets'].max(axis=(1, 2)) < last).all()
    row_queries = [data['queries'][data['rows'][i]['query_index']] for i in indices]
    return arrays, row_queries, last


def encode_inventory(tokenizer, wording):
    inventory = {}
    for role, forms in wording['roles'].items():
        texts = forms['train']
        if not texts or texts[0] != role or len(texts) != len(set(texts)):
            raise ValueError(f'Training forms for {role} must be distinct and start with the canonical word')
        encoded = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
        if any(not 1 <= len(tokens) <= 8 or tokenizer.unk_token_id in tokens for tokens in encoded):
            raise ValueError(f'Invalid training tokenization for {role}')
        inventory[role] = encoded
    return inventory


def epoch_inputs(arrays, queries, inventory, arm, seed, epoch):
    ids = arrays['input_ids'].copy()
    mask = arrays['input_mask'].copy()
    role_choices = Counter()
    pieces = []
    for query in queries:
        role = query['role']
        variants = inventory.get(role)
        choice = 0
        if variants and arm == 'mixed':
            offset = int.from_bytes(digest(f'{seed}|{query["id"]}|wording-offset')[:8], 'big')
            choice = (offset + epoch - 1) % len(variants)
        if variants:
            role_choices[f'{role}:{choice}'] += 1
        pieces.append(variants[choice] if choice else None)
    if arm == 'mixed':
        apply_role_field(ids, mask, pieces)
    assert np.array_equal(ids[:, 11:], arrays['input_ids'][:, 11:])
    assert np.array_equal(mask[:, 11:], arrays['input_mask'][:, 11:])
    return (torch.tensor(ids, dtype=torch.long, device='cuda'),
            torch.tensor(mask, dtype=torch.long, device='cuda'), dict(role_choices))


def artifact_hashes():
    return {'split':sha(HERE / 'split.json'), 'wording':sha(HERE / 'wording.json'),
            'protocol':sha(HERE / 'protocol.json'), 'runner':sha(Path(__file__)),
            'original_training_runner':sha(OLD / 'training_runner.py'),
            'original_preparation':sha(OLD / 'prepare_data.py')}


def run_arm(seed, arm, arrays, queries, last, inventory, initial_path, hashes):
    logdir = HERE / 'training' / f'{arm}_s{seed}'
    done = logdir / 'completion.json'
    checkpoint = HERE / 'checkpoints' / f'{arm}_s{seed}.safetensors'
    if done.exists():
        previous = read_json(done)
        assert previous['input_hashes'] == hashes and sha(checkpoint) == previous['checkpoint_sha256']
        return previous
    logdir.mkdir(exist_ok=True, parents=True)
    order = schedule(seed, len(queries))
    schedule_hash = hashlib.sha256(b''.join(epoch.tobytes() for epoch in order)).hexdigest()
    seed_all(seed)
    model = SpanModel(initial_path)
    initial_hash = state_hash(model)
    model.cuda().train()
    seed_all(seed)
    planned_steps = EPOCHS * math.ceil(len(queries) / BATCH_SIZE)
    optimizer = torch.optim.AdamW([{'params':model.encoder.parameters(), 'lr':CRITERIA['encoder_lr']},
                                  {'params':model.span_head.parameters(), 'lr':CRITERIA['head_lr']}],
                                 weight_decay=CRITERIA['weight_decay'], fused=True)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(CRITERIA['warmup_fraction']*planned_steps), planned_steps)
    targets = torch.tensor(arrays['targets'], dtype=torch.long, device='cuda')
    start_valid = torch.tensor(arrays['start_valid'], device='cuda')
    end_valid = torch.tensor(arrays['end_valid'], device='cuda')
    started = time.time()
    run_info = dict(seed=seed, arm=arm, started_epoch=started, input_hashes=hashes, optimizer='AdamW fused',
                    hyperparameters=CRITERIA, autocast='bfloat16', train_rows=len(queries),
                    batch_order_sha256=schedule_hash, initial_state_sha256=initial_hash,
                    planned_steps=planned_steps, device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                    transformers_version=transformers.__version__, numpy_version=np.__version__)
    dump(logdir / 'execution.json', run_info)
    step = 0
    curve = []
    for epoch, ordered in enumerate(order, 1):
        t0 = time.monotonic()
        ids, mask, choices = epoch_inputs(arrays, queries, inventory, arm, seed, epoch)
        losses, grads, counts = [], [], []
        for start in range(0, len(ordered), BATCH_SIZE):
            ix = ordered[start:start + BATCH_SIZE]
            devix = torch.as_tensor(ix, device='cuda')
            width = min(512, 8 * math.ceil(int(last[ix].max()) / 8))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids[devix, :width], mask[devix, :width])
                loss = matching_loss(logits, start_valid[devix, :width], end_valid[devix, :width], targets[devix])
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CRITERIA['clip_norm'])
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
            grads.append(grad_norm.detach())
            counts.append(len(ix))
            step += 1
            if step % 250 == 0:
                print(json.dumps(dict(seed=seed, arm=arm, epoch=epoch, step=step, total=planned_steps,
                                      loss=float(loss.detach()), elapsed=round(time.time()-started,1))), flush=True)
        loss_values = torch.stack(losses).float().cpu().numpy()
        grad_values = torch.stack(grads).float().cpu().numpy()
        assert np.isfinite(loss_values).all() and np.isfinite(grad_values).all()
        np.savez_compressed(logdir / f'epoch{epoch}.npz', loss=loss_values, gradient_norm=grad_values,
                            batch_rows=np.array(counts))
        info = dict(epoch=epoch, mean_loss=float(np.average(loss_values, weights=counts)),
                    max_grad_norm=float(grad_values.max()), wording_row_counts=choices,
                    elapsed_seconds=round(time.monotonic()-t0, 2), cumulative_steps=step)
        curve.append(info)
        dump(logdir / 'epochs.json', curve)
        print(json.dumps(dict(seed=seed, arm=arm, epoch=epoch, mean_loss=info['mean_loss'],
                              epoch_seconds=info['elapsed_seconds'])), flush=True)
    assert step == planned_steps
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    temp = checkpoint.with_suffix('.part.safetensors')
    save_file({key:value.detach().cpu().contiguous() for key,value in model.state_dict().items()}, str(temp))
    temp.replace(checkpoint)
    record = dict(**run_info, epochs_completed=EPOCHS, steps=step, ended_epoch=time.time(),
                  checkpoint_sha256=sha(checkpoint), final_state_sha256=state_hash(model),
                  mean_loss_by_epoch=[ep['mean_loss'] for ep in curve])
    dump(done, record)
    print(json.dumps(dict(completed=checkpoint.name, sha256=record['checkpoint_sha256'])), flush=True)
    return record


def train():
    split = prepare_split()
    hashes = artifact_hashes()
    pretrained = read_json(OLD / 'protocol.json')['models']['pretrained_path']
    tokenizer = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
    wording = read_json(HERE / 'wording.json')
    inventory = encode_inventory(tokenizer, wording)
    all_forms = {}
    for role, forms in wording['roles'].items():
        all_forms[role] = {kind: [tokenizer.encode(text, add_special_tokens=False) for text in forms[kind]]
                           for kind in ('train', 'heldout')}
        if len(forms['train']) != EPOCHS or set(forms['train']) & set(forms['heldout']):
            raise ValueError('Expected three training forms and distinct held-out expressions')
        seen = {tuple(tokens) for tokens in all_forms[role]['train']}
        for tokens in all_forms[role]['heldout']:
            assert 1 <= len(tokens) <= 8 and tokenizer.unk_token_id not in tokens and tuple(tokens) not in seen
    model_files = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt')
    preparation = dict(input_hashes=hashes, data_hashes=split['input_sha256'], seeds=list(SEEDS),
                       pretrained_sha256={n:sha(Path(pretrained) / n) for n in model_files},
                       hyperparameters=CRITERIA, tokenizer_ids=all_forms, gpu_outputs_at_freeze=False)
    lock = HERE / 'training_preparation.json'
    if lock.exists():
        assert read_json(lock) == preparation, 'Training preparation changed'
    else:
        dump(lock, preparation)
    hashes['training_preparation'] = sha(lock)
    data = load_data('train')
    arrays, queries, last = prepare_training_arrays(data, split['train_row_indices'])
    del data
    for seed in SEEDS:
        pair = [run_arm(seed, arm, arrays, queries, last, inventory, pretrained, hashes) for arm in ARMS]
        for key in ('steps', 'train_rows', 'batch_order_sha256', 'initial_state_sha256', 'input_hashes'):
            assert pair[0][key] == pair[1][key], key
        assert pair[0]['final_state_sha256'] != pair[1]['final_state_sha256']
    dump(HERE / 'training/completion.json', dict(status='PASS', seeds=list(SEEDS), arms=list(ARMS),
        input_hashes=hashes, pretrained_model_name='distilbert-base-uncased', original_split='TRAIN',
        train_rows=len(queries), train_sources=split['train_source_count'], holdout_sources=split['holdout_source_count'],
        paired_batch_order_verified=True, paired_initial_state_verified=True, fixed_final_epoch=EPOCHS,
        threshold=CRITERIA['threshold']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', action='store_true')
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    if args.train:
        train()
    elif args.split:
        prepare_split()
    else:
        parser.error('Select --split or --train')
