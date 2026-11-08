"""CPU audit for training provenance, matched exposure, and split integrity."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'research_rams_roles'


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalized_source(url):
    parsed = urlsplit(url)
    host = (parsed.hostname or '').casefold().removeprefix('www.')
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
              if k.casefold() not in ('fbclid', 'gclid') and not k.casefold().startswith('utm_')]
    return host + parsed.path.rstrip('/') + ('?' + urlencode(sorted(params)) if params else '')


def main():
    prep = read(HERE / 'training_preparation.json')
    final = read(HERE / 'training/completion.json')
    split = read(HERE / 'split.json')
    assert final['status'] == 'PASS'
    for name, expected in prep['data_hashes'].items():
        assert sha(OLD / 'data' / name) == expected, name
    dependencies = {'split':HERE/'split.json', 'protocol':HERE/'protocol.json', 'wording':HERE/'wording.json',
                    'runner':HERE/'train_multi.py', 'original_training_runner':OLD/'training_runner.py',
                    'original_preparation':OLD/'prepare_data.py'}
    assert {name:sha(path) for name,path in dependencies.items()} == prep['input_hashes']
    assert sha(HERE / 'training_preparation.json') == final['input_hashes']['training_preparation']
    queries = lines(OLD/'data/queries_train.jsonl')
    events = lines(OLD/'data/events_train.jsonl')
    rows = lines(OLD/'data/rows_train.jsonl')
    subsets = {}
    for kind in ('train','holdout'):
        subset = [queries[q] for q in split[kind + '_query_indices']]
        rows_in_subset = sorted(i for q in subset for i in q['window_rows'])
        assert rows_in_subset == split[kind + '_row_indices']
        subsets[kind] = {normalized_source(q['source_url']) for q in subset}
        assert len(subsets[kind]) == split[kind + '_source_count']
    assert subsets['train'].isdisjoint(subsets['holdout'])
    assert sorted(split['train_row_indices'] + split['holdout_row_indices']) == list(range(len(rows)))
    for source in subsets['train'] | subsets['holdout']:
        hashed = hashlib.sha256((split['split_salt'] + '|' + source).encode('utf8')).digest()
        assert (int.from_bytes(hashed[:8], 'big') % 5 == 0) == (source in subsets['holdout'])
    text_hashes = {'train':set(), 'holdout':set()}
    holdout_docs = {}
    for event in events:
        source = normalized_source(event['source_url'])
        assert source in subsets['train'] or source in subsets['holdout']
        kind = 'train' if source in subsets['train'] else 'holdout'
        text = ' '.join(w.casefold() for sent in event['sentences'] for w in sent)
        fingerprint = hashlib.sha256(text.encode('utf8')).hexdigest()
        text_hashes[kind].add(fingerprint)
        if kind == 'holdout':
            holdout_docs[event['doc_key']] = fingerprint
    duplicate_events = {doc for doc, fp in holdout_docs.items() if fp in text_hashes['train']}
    role_counts = Counter(queries[rows[i]['query_index']]['role'] for i in split['train_row_indices'])
    roles = set(read(HERE/'wording.json')['roles'])
    with np.load(OLD/'data/encoded_train.npz') as encoded:
        training_row_indices = split['train_row_indices']
        training_masks = encoded['input_mask'][training_row_indices]
        standard_active_per_epoch = int(training_masks.sum())
        training_role_ids = encoded['input_ids'][training_row_indices, 3:11]
        seen_forms = {tuple(ids[m.astype(bool)].tolist()) for ids,m in zip(training_role_ids,training_masks[:,3:11])}
    for forms in prep['tokenizer_ids'].values():
        seen_forms.update(tuple(tokens) for tokens in forms['train'])
    heldout_forms = {tuple(tokens) for forms in prep['tokenizer_ids'].values() for tokens in forms['heldout']}
    assert len(heldout_forms) == 16 and heldout_forms.isdisjoint(seen_forms)
    verified = []
    for seed in final['seeds']:
        records = {}
        for arm in final['arms']:
            directory = HERE / 'training' / f'{arm}_s{seed}'
            record = read(directory/'completion.json')
            assert record['input_hashes'] == final['input_hashes']
            ck = HERE/'checkpoints'/f'{arm}_s{seed}.safetensors'
            assert sha(ck) == record['checkpoint_sha256']
            assert record['initial_state_sha256'] != record['final_state_sha256']
            counts = Counter()
            total_steps = 0
            exposures = []
            for epoch_info in read(directory/'epochs.json'):
                with np.load(directory/f'epoch{epoch_info["epoch"]}.npz') as raw:
                    n = raw['batch_rows']; loss = raw['loss']; norm = raw['gradient_norm']
                    assert n.sum()==len(split['train_row_indices']) and len(n)==len(loss)==len(norm)
                    assert np.isfinite(loss).all() and np.isfinite(norm).all()
                    assert np.isclose(np.average(loss, weights=n), epoch_info['mean_loss'])
                    total_steps += len(n)
                counts.update(epoch_info['wording_row_counts'])
                ep = {role:[epoch_info['wording_row_counts'].get(f'{role}:{j}', 0) for j in range(3)] for role in sorted(roles)}
                assert all(sum(exp) == role_counts[role] for role,exp in ep.items())
                exposures.append(ep)
            assert total_steps == record['steps'] == record['planned_steps']
            for role in roles:
                wanted = [role_counts[role]]*3 if arm=='mixed' else [role_counts[role]*3, 0, 0]
                assert [counts[f'{role}:{j}'] for j in range(3)] == wanted
            extra_active_tokens = sum(counts[f'{role}:{j}'] * (len(tokens) - len(prep['tokenizer_ids'][role]['train'][0]))
                                      for role in roles for j,tokens in enumerate(prep['tokenizer_ids'][role]['train']))
            records[arm] = record
            verified.append(dict(seed=seed, arm=arm, steps=total_steps, initial_state_sha256=record['initial_state_sha256'],
                                 checkpoint_sha256=record['checkpoint_sha256'],
                                 epoch_mean_losses=record['mean_loss_by_epoch'],
                                 training_rows_by_role_and_form_by_epoch=exposures,
                                 total_active_input_tokens=3*standard_active_per_epoch+extra_active_tokens,
                                 active_token_increase_fraction=extra_active_tokens/(3*standard_active_per_epoch),
                                 elapsed_seconds=round(record['ended_epoch'] - record['started_epoch'], 2)))
        for key in ('initial_state_sha256', 'batch_order_sha256', 'hyperparameters', 'steps'):
            assert records['canonical'][key] == records['mixed'][key]
    result = dict(status='PASS', audit_source_sha256=sha(Path(__file__)), training_preparation_sha256=sha(HERE/'training_preparation.json'),
                  train_rows=len(split['train_row_indices']), holdout_rows=len(split['holdout_row_indices']),
                  train_sources=len(subsets['train']), holdout_sources=len(subsets['holdout']), source_url_intersection=0,
                  heldout_unique_wordings=len(heldout_forms), exact_role_field_token_sequence_overlap=0,
                  heldout_events_with_exact_casefolded_story_match_in_training=len(duplicate_events),
                  heldout_focus_queries_in_those_events=sum(queries[i]['role'] in roles and queries[i]['doc_key'] in duplicate_events for i in split['holdout_query_indices']),
                  verified_paired_initialization_order_budget=True, verified_training_wording_exposure=True,
                  verified_final_checkpoint_hashes=True, exposure_columns=['canonical','alias','short_phrase'], models=verified)
    (HERE/'training/audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
