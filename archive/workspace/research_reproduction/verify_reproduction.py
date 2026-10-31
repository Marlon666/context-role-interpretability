"""Independent CPU audit of the Mixing port. Does not import experiment code.

--data-only reconstructs every symbolic pair and tokenized prompt, including the
upstream RNG recipe, without executing prepare_data.py or upstream samplers.
Full result verification is intentionally fail-closed until all results exist.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import string
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['USE_TORCH'] = '0'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
UPSTREAM = ROOT / 'upstream' / 'mixing-mechs'
TASKS = {
    'boxes_answer_box': (['Object', 'Box'], [0], 1),
    'boxes_answer_object': (['Object', 'Box'], [1], 0),
    'music_answer_instrument': (['Musician', 'Genre', 'Instrument'], [0, 1], 2),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures = []
        self.hashes = {}
        self.derived = {}

    def check(self, condition, name, details=None):
        self.checks += 1
        if not condition:
            self.failures.append({'check': name, 'details': details})

    def equal(self, actual, expected, name):
        self.check(actual == expected, name,
                   None if actual == expected else {'actual': actual, 'expected': expected})

    def near(self, actual, expected, name, atol=1e-7):
        ok = (actual is None and expected is None) or (
            isinstance(actual, (int, float)) and isinstance(expected, (int, float))
            and math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, abs_tol=atol, rel_tol=1e-6))
        self.check(ok, name, None if ok else {'actual': actual, 'expected': expected})

    def read(self, path, lines=False):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(str(path))
        self.hashes[str(path.resolve())] = sha(path)
        with path.open(encoding='utf-8-sig') as f:
            return [json.loads(x) for x in f if x.strip()] if lines else json.load(f)

    def file_hash(self, path, expected, name):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(str(path))
        actual = sha(path)
        self.hashes[str(path.resolve())] = actual
        self.equal(actual, expected, name)

    def finish(self, scope, path):
        result = {'status': 'PASS' if not self.failures else 'FAIL', 'scope': scope,
                  'checks': self.checks, 'failed_checks': len(self.failures),
                  'failures': self.failures, 'input_sha256': self.hashes,
                  'derived': self.derived, 'verifier_sha256': sha(__file__),
                  'created_utc': datetime.now(timezone.utc).isoformat(),
                  'limitations': [
                      'CPU verification recomputes saved measurements; it does not rerun model forwards.',
                      'A full-vocabulary top token is checked against saved candidate/alias logits, not all unsaved vocabulary logits.',
                      'Counterfactual payload membership alone does not distinguish reflexive retrieval from answer transport.',
                      'The literal candidate metric excludes some correct natural answer spellings; alias scores remain separate.'
                  ]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                  default=lambda value: sorted(value) if isinstance(value, set) else str(value)) + '\n', encoding='utf-8')
        print(json.dumps({'status': result['status'], 'scope': scope, 'checks': self.checks,
                          'failed_checks': len(self.failures), 'output': str(path)}, ensure_ascii=True))
        return 0 if not self.failures else 1


def vocabularies(audit):
    path = UPSTREAM / 'grammar' / 'schemas.py'
    audit.hashes[str(path.resolve())] = sha(path)
    tree = ast.parse(path.read_text(encoding='utf-8'))
    wanted = {'PEOPLE_NAMES', 'HOUSEHOLD_ITEMS', 'MUSIC_GENRES', 'MUSIC_INSTRUMENTS'}
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in wanted:
                values[name] = ast.literal_eval(node.value)
    audit.equal(set(values), wanted, 'source vocabulary fields')
    return {'Object': values['HOUSEHOLD_ITEMS'], 'Box': list(string.ascii_uppercase),
            'Musician': values['PEOPLE_NAMES'], 'Genre': values['MUSIC_GENRES'],
            'Instrument': values['MUSIC_INSTRUMENTS']}


def render(matrix, task, query_row):
    categories, qcols, answer = TASKS[task]
    if task.startswith('boxes_'):
        clauses = [f'the {row[0]} is in Box {row[1]}' for row in matrix]
        clauses[0] = 'T' + clauses[0][1:]
        prefix = ''
        row = matrix[query_row]
        if answer == 1:
            question = f'Respond in one word, only the answer and nothing else: Which box is the {row[0]} in? Box'
        else:
            question = f'Respond in one word, only the answer and nothing else: What does Box {row[1]} contain?'
    else:
        clauses = [f'{row[0]} performed {row[1]} music on the {row[2]}' for row in matrix]
        prefix = 'At the music festival, '
        row = matrix[query_row]
        question = f'Respond in one word, only the answer and nothing else: What did {row[0]} play {row[1]} music on?'
    context = prefix + ', '.join(clauses[:-1]) + ', and ' + clauses[-1] + '.'
    return {'matrix': matrix, 'context': context, 'question': question,
            'raw_input': context + ' ' + question + ' Answer:',
            'gold': matrix[query_row][answer], 'query_row': query_row,
            'candidates': [row[answer] for row in matrix]}


def generate_expected(protocol, vocabs, split, task):
    """Independent explicit implementation, not upstream-function execution."""
    settings = protocol['sampling']
    categories, queries, answer = TASKS[task]
    n = settings['num_instances']
    count_key = {'smoke': 'smoke_per_task', 'confirmation': 'confirmation_per_task',
                 'missing_payload': 'missing_payload_per_box_direction'}[split]
    seed_text = f"{settings['seed']}|{split}|{task}"
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'big')
    rng = random.Random(seed)
    for index in range(settings[count_key]):
        columns = [rng.sample(vocabs[cat], n) for cat in categories]
        rec = [list(t) for t in zip(*columns)]
        a = rng.randint(0, n - 1)
        b = rng.choice([i for i in range(n) if i != a])
        eligible = [i for i in range(n) if i not in (a, b)]
        c, d = rng.choice(eligible), rng.choice(eligible)
        don = [row.copy() for row in rec]
        don[b][answer], don[c][answer] = rec[c][answer], rec[b][answer]
        for q in queries:
            don[b][q], don[d][q] = rec[d][q], rec[b][q]
        novel = None
        if split == 'missing_payload':
            novel = rng.choice(sorted(set(vocabs[categories[answer]]) - set(columns[answer])))
            don[b][answer] = novel
        yield {'id': f'{split}__{task}__{index:04d}', 'seed': seed,
               'a': a, 'b': b, 'c': c, 'd': d, 'pair_index': index,
               'recipient': render(rec, task, a), 'donor': render(don, task, b),
               'novel_answer': novel, 'categories': categories,
               'query_categories': queries, 'answer_category': answer,
               'mechanism_answers': {'positional': rec[b][answer], 'lexical': rec[d][answer],
                                     'reflexive': don[b][answer], 'no_effect': rec[a][answer]}}


def variant(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {'text': text, 'token_ids': ids, 'single_token': len(ids) == 1,
            'token_id': ids[0] if len(ids) == 1 else None}


def verify_encoding(audit, pair, tokenizer, vocabs):
    task = pair['task']
    answer_category = TASKS[task][0][TASKS[task][2]]
    vocabulary = set(vocabs[answer_category])
    for fmt in ('repo_literal', 'qwen_canonical'):
        for side in ('recipient', 'donor'):
            label = f"{pair['id']}/{fmt}/{side}"
            item = pair[side]
            saved = pair['branches'][fmt][side]
            canonical = tokenizer.apply_chat_template([{'role': 'user', 'content': item['raw_input']}],
                                                       tokenize=False, add_generation_prompt=True)
            prompt = canonical[5:] if fmt == 'repo_literal' else canonical
            enc = tokenizer(prompt, add_special_tokens=(fmt == 'repo_literal'), return_offsets_mapping=True)
            ids, offsets = enc['input_ids'], enc['offset_mapping']
            token_strings = tokenizer.convert_ids_to_tokens(ids)
            normalized = [s.replace('▁', ' ').replace('Ġ', ' ') for s in token_strings]
            # Reconstruct original matcher independently from vocabulary membership.
            positions = []
            for i, word in enumerate(normalized):
                if i < 10:
                    continue
                if answer_category == 'Box':
                    match = len(word) == 2 and word[0] == ' ' and word[1] in string.ascii_uppercase
                else:
                    match = word in vocabulary or (word.startswith(' ') and word[1:] in vocabulary)
                if match:
                    positions.append(i)
            audit.equal(saved['prompt'], prompt, label + '/prompt')
            audit.equal(saved['input_ids'], ids, label + '/token IDs')
            audit.equal(saved['n_tokens'], len(ids), label + '/length')
            audit.equal(saved['candidate_positions'], positions, label + '/matcher positions')
            extracted = [normalized[i].strip() for i in positions]
            audit.equal(extracted, item['candidates'], label + '/candidate order')
            candidate_ids = [ids[i] for i in positions]
            audit.equal(saved['candidate_token_ids'], candidate_ids, label + '/candidate IDs')
            audit.equal(len(set(candidate_ids)), 20, label + '/unique 20 candidates')
            audit.equal(saved['candidate_token_strings'], [token_strings[i] for i in positions], label + '/candidate strings')
            audit.equal(saved['candidates'], item['candidates'], label + '/candidate words')
            gold_index = item['candidates'].index(item['gold'])
            audit.equal(saved['gold_candidate_index'], gold_index, label + '/gold index')
            audit.equal(saved['gold_token_id'], candidate_ids[gold_index], label + '/gold token')
            audit.equal(saved['extraction_errors'], [], label + '/no extraction errors')
            raw_start = prompt.index(item['raw_input'])
            context_end = raw_start + len(item['context'])
            raw_end = raw_start + len(item['raw_input'])
            audit.equal(saved['raw_char_start'], raw_start, label + '/raw start')
            audit.equal(saved['context_end_char'], context_end, label + '/context end')
            audit.equal(saved['raw_char_end'], raw_end, label + '/raw end')
            for i in positions:
                start, end = offsets[i]
                audit.check(raw_start <= start < end <= context_end, label + '/candidate in context')
                audit.equal(tokenizer.encode(normalized[i], add_special_tokens=False), [ids[i]], label + '/single context candidate')
            for word in item['candidates']:
                expected = {'bare': variant(tokenizer, word), 'leading_space': variant(tokenizer, ' ' + word)}
                audit.equal(saved['answer_variants'][word], expected, label + '/answer variants/' + word)
            tail = []
            for relative in (-1, -4, -6, -8):
                pos = len(ids) + relative
                start, end = offsets[pos]
                region = ('chat_prefix' if end <= raw_start else 'context' if start < context_end
                          else 'question_and_answer_label' if start < raw_end else 'chat_suffix')
                tail.append({'relative': relative, 'absolute': pos, 'token_id': ids[pos],
                             'token': token_strings[pos], 'decoded': tokenizer.decode([ids[pos]]),
                             'offset': [start, end], 'region': region})
            audit.equal(saved['tail_positions'], tail, label + '/all tail locations')
            default_same = tokenizer(prompt)['input_ids'] == tokenizer(prompt, add_special_tokens=False)['input_ids']
            audit.equal(saved['default_vs_no_special_ids_equal'], default_same, label + '/special-token equivalence')
            audit.equal(saved['prefix_token_ids'], ids[:14], label + '/prefix tokens')
        rec, don = pair['branches'][fmt]['recipient'], pair['branches'][fmt]['donor']
        if pair['novel_answer'] is not None:
            novel = pair['novel_answer']
            audit.check(novel not in pair['recipient']['candidates'], label + '/absent payload word')
            audit.check(don['gold_token_id'] not in rec['candidate_token_ids'], label + '/absent payload token')
            audit.equal(rec['novel_context_token_id'], don['gold_token_id'], label + '/novel contextual ID')
            audit.equal(rec['novel_answer_variants'], don['answer_variants'][novel], label + '/novel aliases')
            audit.equal(rec['augmented_candidate_token_ids'], rec['candidate_token_ids'] + [don['gold_token_id']], label + '/augmented 21 IDs')
            audit.equal(rec['augmented_candidates'], rec['candidates'] + [novel], label + '/augmented words')
        else:
            audit.equal(rec['augmented_candidate_token_ids'], rec['candidate_token_ids'], label + '/ordinary augmented IDs')


def verify_data(audit, tokenize=True):
    protocol = audit.read(ROOT / 'protocol.json')
    manifest = audit.read(ROOT / 'data' / 'manifest.json')
    audit.equal(manifest['status'], 'PASS', 'prepared manifest status')
    for key in ('source_hashes', 'tokenizer_hashes'):
        for path, expected in manifest[key].items():
            audit.file_hash(WORK / path, expected, key + '/' + path)
    for path, expected in manifest['data_hashes'].items():
        audit.file_hash(ROOT / path, expected, 'data hash/' + path)
    audit.file_hash(ROOT / 'data' / 'preparation_audit.json', manifest['audit_sha256'], 'preparation audit hash')
    vocab = vocabularies(audit)
    tokenizer = None
    if tokenize:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(WORK / protocol['model']['path'], local_files_only=True)
    all_pairs, counts, collisions, distinct, tail_patterns = {}, Counter(), Counter(), Counter(), Counter()
    seen_prompts = set()
    for split in ('smoke', 'confirmation', 'missing_payload'):
        rows = audit.read(ROOT / 'data' / (split + '.jsonl'), lines=True)
        grouped = {task: [p for p in rows if p['task'] == task] for task in TASKS}
        for task, group in grouped.items():
            if split == 'missing_payload' and not task.startswith('boxes_'):
                audit.equal(len(group), 0, 'no music missing payload')
                continue
            expected_pairs = list(generate_expected(protocol, vocab, split, task))
            audit.equal(len(group), len(expected_pairs), split + '/' + task + '/row count')
            for pair, expected in zip(group, expected_pairs):
                label = pair['id']
                audit.check(label not in all_pairs, label + '/unique ID')
                all_pairs[label] = pair
                for key, value in expected.items():
                    audit.equal(pair[key], value, label + '/' + key)
                audit.equal(pair['split'], split, label + '/split')
                audit.equal(pair['num_instances'], 20, label + '/20 instances')
                audit.equal(pair['c_equals_d'], pair['c'] == pair['d'], label + '/collision')
                audit.equal(pair['four_distinct'], len(set(pair['mechanism_answers'].values())) == 4, label + '/distinct')
                symbolic = {k: v for k, v in pair.items() if k not in ('branches', 'symbolic_sha256')}
                audit.equal(pair['symbolic_sha256'], object_sha(symbolic), label + '/symbolic hash')
                raw_pair = (pair['recipient']['raw_input'], pair['donor']['raw_input'])
                audit.check(raw_pair not in seen_prompts, label + '/unique raw pair across splits')
                seen_prompts.add(raw_pair)
                key = split + '__' + task
                counts[key] += 1
                collisions[key] += int(pair['c_equals_d'])
                distinct[key] += int(pair['four_distinct'])
                if tokenizer is not None:
                    verify_encoding(audit, pair, tokenizer, vocab)
                for fmt, branch in pair['branches'].items():
                    for side, item in branch.items():
                        pattern = json.dumps([(v['relative'], v['token'], v['region']) for v in item['tail_positions']])
                        tail_patterns[task + '/' + fmt + '/' + side + '/' + pattern] += 1
    audit.equal(len(all_pairs), 3608, 'total pairs')
    prep = audit.read(ROOT / 'data' / 'preparation_audit.json')
    audit.equal(dict(counts), prep['counts'], 'preparation counts')
    audit.equal(dict(collisions), prep['c_equals_d_counts'], 'preparation collisions')
    audit.equal(dict(distinct), prep['four_distinct_counts'], 'preparation distinct counts')
    audit.derived['data'] = {'n_pairs': len(all_pairs), 'counts': dict(counts),
                             'collisions': dict(collisions), 'four_distinct': dict(distinct),
                             'tail_patterns': dict(tail_patterns), 'tokenization_checked': tokenize}
    return protocol, all_pairs


def logsumexp(values):
    values = np.asarray(values, dtype=np.float64)
    peak = float(values.max())
    return peak + float(np.log(np.exp(values - peak).sum()))


def verify_score(audit, score, encoded, label):
    """Validate proposed raw score schema; output only independently derived metrics."""
    words, token_ids = encoded['candidates'], encoded['candidate_token_ids']
    audit.equal(score['candidate_words'], words, label + '/score words')
    audit.equal(score['candidate_token_ids'], token_ids, label + '/score IDs')
    logits = np.asarray(score['candidate_logits'], dtype=np.float64)
    audit.equal(len(logits), len(words), label + '/score length')
    audit.check(bool(np.isfinite(logits).all()), label + '/finite candidate logits')
    normalizer = float(score['full_vocab_logsumexp'])
    top, top_logit = int(score['full_vocab_top_id']), float(score['full_vocab_top_logit'])
    audit.check(math.isfinite(normalizer) and math.isfinite(top_logit), label + '/finite vocabulary summaries')
    audit.check(top_logit + 1e-6 >= float(logits.max()), label + '/top at least saved candidates')
    audit.check(normalizer + 1e-6 >= top_logit, label + '/normalizer exceeds max')
    mass = math.exp(logsumexp(logits) - normalizer)
    audit.near(score['candidate_mass'], mass, label + '/candidate mass', atol=2e-6)
    audit.check(-1e-7 <= mass <= 1 + 1e-6, label + '/probability mass range')
    if top in token_ids:
        audit.near(top_logit, float(logits[token_ids.index(top)]), label + '/top logit equality')
    maximum = logits.max()
    winners = np.flatnonzero(logits == maximum).tolist()
    gold = encoded['gold_candidate_index']
    chosen = int(winners[0])
    audit.equal(score['candidate_argmax'], chosen, label + '/literal argmax')
    audit.equal(score['candidate_tie_count'], len(winners), label + '/candidate tie count')
    top_ids = score['full_vocab_top_ids']
    audit.equal(top_ids, sorted(set(top_ids)), label + '/sorted unique full top IDs')
    audit.check(bool(top_ids), label + '/nonempty top IDs')
    audit.equal(score['full_vocab_top_id'], top_ids[0], label + '/first full top')
    audit.equal(score['full_vocab_tie_count'], len(top_ids), label + '/full tie count')
    for tid, value in zip(token_ids, logits):
        audit.equal(tid in top_ids, float(value) == top_logit, label + '/saved candidate top membership')
    alias_lookup = {}
    for record in score['alias_scores']:
        word = record['word']
        expected_variants = encoded['answer_variants'].get(word)
        if expected_variants is None and word == encoded.get('novel_answer'):
            expected_variants = encoded['novel_answer_variants']
        audit.check(expected_variants is not None, label + '/known alias word/' + word)
        if expected_variants is None:
            continue
        expected_ids = sorted({v['token_id'] for v in expected_variants.values() if v['single_token']})
        audit.equal(sorted(record['one_token_ids']), expected_ids, label + '/alias IDs/' + word)
        audit.equal(len(record['one_token_ids']), len(record['logits']), label + '/alias logits length/' + word)
        audit.equal(record['all_variants_single_token'], all(v['single_token'] for v in expected_variants.values()),
                    label + '/all variants single token/' + word)
        values = dict(zip(record['one_token_ids'], record['logits']))
        for tid, value in values.items():
            audit.check(math.isfinite(value) and value <= top_logit + 1e-6, label + '/alias below top')
            if tid in token_ids:
                audit.near(value, float(logits[token_ids.index(tid)]), label + '/alias/context logit')
            if tid == top:
                audit.near(value, top_logit, label + '/alias/top logit')
            audit.equal(tid in top_ids, value == top_logit, label + '/alias top membership')
        alias_lookup[word] = values
    audit.check(set(words).issubset(alias_lookup), label + '/all candidate aliases present')
    augmented_ids = encoded.get('augmented_candidate_token_ids', token_ids)
    augmented_words = encoded.get('augmented_candidates', words)
    audit.equal(score['augmented_candidate_token_ids'], augmented_ids, label + '/augmented IDs')
    audit.equal(score['augmented_candidate_words'], augmented_words, label + '/augmented words')
    aug_logits = np.asarray(score['augmented_candidate_logits'], dtype=np.float64)
    audit.equal(len(aug_logits), len(augmented_ids), label + '/augmented count')
    audit.equal(aug_logits[:len(words)].tolist(), logits.tolist(), label + '/augmented context logits')
    audit.check(bool(np.isfinite(aug_logits).all()) and float(aug_logits.max()) <= top_logit,
                label + '/augmented bounded finite')
    if encoded.get('novel_answer'):
        novel = encoded['novel_answer']
        audit.near(float(aug_logits[-1]), alias_lookup[novel][augmented_ids[-1]], label + '/novel augmented alias equality')
    return {'candidate_choice': words[chosen], 'candidate_correct': float(chosen == gold),
            'candidate_strict_correct': float(chosen == gold and len(winners) == 1),
            'candidate_tie': float(len(winners) > 1), 'candidate_mass': mass,
            'official_token_correct': float(top == token_ids[gold]),
            'official_unique_top_correct': float(top == token_ids[gold] and len(top_ids) == 1),
            'alias_correct': float(top in alias_lookup[encoded['gold']]),
            'alias_unique_top_correct': float(top in alias_lookup[encoded['gold']] and len(top_ids) == 1),
            'out_of_official_candidates': float(top not in token_ids),
            'full_vocab_tie': float(len(top_ids) > 1),
            'augmented_choice': augmented_words[int(aug_logits.argmax())],
            'top_id': top, 'alias_logits': alias_lookup, 'logsumexp': normalizer}


def verify_patch_meta(audit, meta, recipient, donor, offsets, label):
    audit.equal(meta['relative_offsets'], offsets, label + '/relative offsets')
    audit.equal(meta['recipient_length'], recipient['n_tokens'], label + '/recipient true length')
    audit.equal(meta['donor_length'], donor['n_tokens'], label + '/donor true length')
    for side, item in (('recipient', recipient), ('donor', donor)):
        width = meta[side + '_padded_width']
        audit.check(width >= item['n_tokens'], label + '/padding contains sequence')
        audit.equal(meta[side + '_unpadded_indices'], [item['n_tokens'] + x for x in offsets], label + '/' + side + ' unpadded locations')
        audit.equal(meta[side + '_padded_indices'], [width + x for x in offsets], label + '/' + side + ' padded locations')
    audit.equal(meta['copied_maxdiff'], 0, label + '/exact copied coordinates')
    audit.equal(meta['hook_calls'], 1, label + '/single hook call')


def verify_controls(audit, pairs, protocol):
    path = ROOT / 'results' / 'smoke' / 'hook_controls.json'
    control = audit.read(path)
    audit.equal(control['status'], 'PASS', 'smoke hook control status')
    audit.equal(len(control['self_patch']), 36, 'self patch condition count')
    audit.equal(len(control['batch_single']), 24, 'batch/single count')
    audit.equal(len(control['unrelated_donor']), 48, 'unrelated donor condition count')
    expected_self = {(task, fmt, layer, pos) for task in TASKS for fmt in protocol['formats']
                     for layer in (31, 32, 33) for pos in protocol['interventions']['position_sets']}
    seen_self = set()
    for row in control['self_patch']:
        key = (row['task'], row['format'], row['layer'], row['position_set'])
        audit.check(key not in seen_self, 'unique self patch condition')
        seen_self.add(key)
        audit.equal(row['exact_logits'], True, 'self patch exact logits')
        audit.equal(row['max_full_vocab_logit_diff'], 0, 'self patch zero drift')
        audit.equal(row['copied_maxdiff'], 0, 'self patch exact copy')
        audit.equal(row['calls'], 1, 'self patch one hook')
    audit.equal(seen_self, expected_self, 'complete self patch grid')
    batch_mismatch = []
    for row in control['batch_single']:
        pair = pairs[row['pair_id']]
        audit.check(pair['split'] == 'smoke' and pair['pair_index'] < 4, 'fixed batch/single subset')
        audit.check(math.isfinite(row['max_candidate_logit_diff']) and row['max_candidate_logit_diff'] >= 0,
                    'batch/single nonnegative finite drift')
        if not row['candidate_argmax_same'] or not row['full_vocab_argmax_same']:
            batch_mismatch.append(row)
    audit.derived['batch_single_mismatches'] = batch_mismatch
    for row in control['unrelated_donor']:
        pair = pairs[row['pair_id']]
        donor = pairs[row['donor_id']]
        audit.equal(donor['task'], pair['task'], 'unrelated donor same task')
        audit.equal(donor['split'], 'smoke', 'unrelated donor smoke only')
        audit.equal(donor['pair_index'], (pair['pair_index'] + 1) % 32, 'unrelated donor fixed next pair')
        audit.check(pair['pair_index'] < 4, 'unrelated recipient fixed subset')
        audit.equal(row['layer'], 31, 'unrelated layer31 only')
        fmt = row['format']
        rec = pair['branches'][fmt]['recipient']
        don = donor['branches'][fmt]['donor']
        verify_score(audit, row['scores'], rec, 'unrelated/' + row['pair_id'])
        verify_patch_meta(audit, row['patch_meta'], rec, don,
                          protocol['interventions']['position_sets'][row['position_set']], 'unrelated patch')
        audit.equal(row['donor_mechanism_answers_in_its_own_recipient'], donor['mechanism_answers'], 'unrelated own mechanism values')
        audit.equal(row['donor_baseline_gold'], donor['donor']['gold'], 'unrelated donor gold')
    if 'hook_removal_replay' in control:
        audit.equal(len(control['hook_removal_replay']), 6, 'hook removal replay condition count')
        for row in control['hook_removal_replay']:
            audit.equal(row['exact_logits'], True, 'hook removal exact replay')
            if 'max_full_vocab_logit_diff' in row:
                audit.equal(row['max_full_vocab_logit_diff'], 0, 'hook removal zero drift')
    return control


def expected_records(pairs, protocol, split):
    keys = set()
    for pair in pairs.values():
        if pair['split'] != split:
            continue
        layers = [31]
        if pair['task'].startswith('boxes_') and (split != 'confirmation' or pair['pair_index'] < 256):
            layers += [32, 33]
        for fmt in protocol['formats']:
            for method in ('recipient', 'donor'):
                keys.add((pair['id'], fmt, method, None, None))
            for layer in layers:
                for positions in protocol['interventions']['position_sets']:
                    keys.add((pair['id'], fmt, 'patch', layer, positions))
    return keys


def verify_results(audit, protocol, pairs, splits):
    derived = {}
    for split in splits:
        directory = ROOT / 'results' / split
        integrity = audit.read(directory / 'integrity.json')
        manifest = audit.read(directory / 'execution_manifest.json')
        events = audit.read(directory / 'events.jsonl', lines=True)
        audit.equal(integrity['status'], 'PASS', split + '/integrity status')
        audit.equal(integrity['initial_parameter_sha256'], integrity['final_parameter_sha256'], split + '/unchanged model')
        audit.equal(integrity['runner_unchanged'], True, split + '/runner unchanged')
        audit.file_hash(ROOT / 'run_reproduction.py', manifest['runner_sha256'], split + '/runner hash')
        audit.file_hash(ROOT / 'protocol.json', manifest['protocol_sha256'], split + '/protocol hash')
        audit.file_hash(ROOT / 'data' / 'manifest.json', manifest['data_manifest_sha256'], split + '/data manifest hash')
        audit.file_hash(directory / 'execution_manifest.json', integrity['execution_manifest_sha256'], split + '/execution manifest hash')
        audit.file_hash(directory / 'records.jsonl', integrity['records_sha256'], split + '/records hash')
        audit.equal(events[-1]['event'], 'complete', split + '/completion event')
        first = min(e['time'] for e in events if e['event'] == 'model_loading')
        audit.check(manifest['frozen_before_inference_utc_epoch'] <= first, split + '/manifest before load')
        audit.equal(manifest['model_revision'], protocol['model']['revision'], split + '/declared revision')
        raw = audit.read(directory / 'records.jsonl', lines=True)
        audit.equal(len(raw), integrity['record_count'], split + '/record count')
        wanted = expected_records(pairs, protocol, split)
        seen, saved = set(), {}
        for row in raw:
            key = (row['pair_id'], row['format'], row['method'], row['layer'], row['position_set'])
            label = '/'.join(str(v) for v in key)
            audit.check(key not in seen, label + '/no duplicate record')
            seen.add(key)
            pair = pairs[row['pair_id']]
            audit.equal(row['task'], pair['task'], label + '/task')
            audit.equal(row['split'], split, label + '/split')
            side = 'donor' if row['method'] == 'donor' else 'recipient'
            item = pair['branches'][row['format']][side]
            audit.equal(row['gold'], item['gold'], label + '/gold')
            metrics = verify_score(audit, row['scores'], item, label)
            if row['method'] == 'patch':
                audit.equal(row['donor_id'], pair['id'], label + '/matched donor')
                verify_patch_meta(audit, row['patch_meta'], item, pair['branches'][row['format']]['donor'],
                                  protocol['interventions']['position_sets'][row['position_set']], label)
                metrics['memberships'] = {name: float(metrics['candidate_choice'] == answer)
                                          for name, answer in pair['mechanism_answers'].items()}
                metrics['alias_memberships'] = {name: float(metrics['top_id'] in metrics['alias_logits'][answer])
                                                for name, answer in pair['mechanism_answers'].items()}
                metrics['augmented_memberships'] = {name: float(metrics['augmented_choice'] == answer)
                                                    for name, answer in pair['mechanism_answers'].items()}
                metrics['novel_copy_probability'] = None
                if pair['novel_answer']:
                    metrics['novel_copy_probability'] = sum(math.exp(v - metrics['logsumexp'])
                                                           for v in metrics['alias_logits'][pair['novel_answer']].values())
            else:
                audit.equal(row['donor_id'], None, label + '/baseline no donor')
                audit.equal(row['patch_meta'], None, label + '/baseline no patch metadata')
            saved[key] = metrics
        audit.equal(seen, wanted, split + '/complete prespecified record grid')
        derived[split] = saved
        audit.derived.setdefault('record_counts', {})[split] = len(raw)
    verify_controls(audit, pairs, protocol)
    return derived


def bootstrap_ratio(numerator, denominator=None, draws=5000, seed=20261103):
    """Pair-cluster ratio, resampling pairs jointly rather than branch rows."""
    num = np.asarray(numerator, dtype=np.float64)
    den = np.ones(len(num), dtype=np.float64) if denominator is None else np.asarray(denominator, dtype=np.float64)
    if len(num) == 0 or den.sum() == 0:
        return {'estimate': None, 'ci95': [None, None], 'n_pairs': len(num), 'denominator': float(den.sum())}
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, draws, 250):
        indices = rng.integers(0, len(num), size=(min(250, draws-start), len(num)))
        boot_den = den[indices].sum(axis=1)
        valid = boot_den != 0
        values.extend((num[indices].sum(axis=1)[valid] / boot_den[valid]).tolist())
    return {'estimate': float(num.sum() / den.sum()), 'ci95': np.quantile(values, [.025, .975]).tolist(),
            'n_pairs': len(num), 'denominator': float(den.sum())}


class PairBootstrap:
    """Independent implementation of the prespecified analysis sampling rule.

    Universes include every prepared pair in the split/task. Missing layers,
    metadata subsets and baseline-dependent diagnostic subsets get zero
    denominator, never a newly selected population or a new resampling stream.
    """
    def __init__(self, pairs, protocol):
        self.pairs = pairs
        self.protocol = protocol
        self.cache_key = None
        self.counts = None
        self.ids = None

    def prepare(self, split, task):
        key = (split, task)
        if self.cache_key != key:
            self.ids = sorted(p['id'] for p in self.pairs.values() if p['split'] == split and p['task'] == task)
            n = len(self.ids)
            seed_text = f"{self.protocol['statistics']['seed']}|{split}|{task}"
            seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
            rng = np.random.default_rng(seed)
            self.counts = rng.multinomial(n, np.full(n, 1/n), size=self.protocol['statistics']['bootstrap_draws'])
            self.cache_key = key
        return self.ids, self.counts

    def compute(self, split, task, numerator, denominator):
        ids, counts = self.prepare(split, task)
        n = np.asarray([numerator.get(i, 0.) for i in ids], dtype=np.float64)
        d = np.asarray([denominator.get(i, 0.) for i in ids], dtype=np.float64)
        totals = counts @ d
        values = np.divide(counts @ n, totals, out=np.full(len(totals), np.nan), where=totals != 0)
        valid = np.isfinite(values)
        return {'estimate': float(n.sum()/d.sum()) if d.sum() else None,
                'ci95': np.quantile(values[valid], [.025, .975]).tolist() if valid.any() else [None, None],
                'numerator': float(n.sum()), 'denominator': float(d.sum()),
                'n_pairs': int(np.count_nonzero(d)), 'universe_n': len(ids),
                'valid_draws': int(valid.sum()), 'draws': values}

    def contrast(self, split, task, left_num, left_den, right_num, right_den):
        left = self.compute(split, task, left_num, left_den)
        right = self.compute(split, task, right_num, right_den)
        values = left['draws'] - right['draws']
        valid = np.isfinite(values)
        return {'estimate': left['estimate'] - right['estimate'] if left['estimate'] is not None and right['estimate'] is not None else None,
                'ci95': np.quantile(values[valid], [.025, .975]).tolist() if valid.any() else [None, None],
                'valid_draws': int(valid.sum()), 'left_denominator': left['denominator'],
                'right_denominator': right['denominator']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-only', action='store_true')
    parser.add_argument('--skip-tokenization', action='store_true')
    parser.add_argument('--split', choices=('smoke', 'confirmation', 'missing_payload'))
    args = parser.parse_args()
    audit = Audit()
    scope = 'prepared data audit' if args.data_only else ('split raw-result audit: ' + args.split if args.split else 'complete experiment')
    filename = 'verification_data.json' if args.data_only else ('verification_' + args.split + '.json' if args.split else 'verification_reproduction.json')
    path = ROOT / 'results' / filename
    try:
        protocol, pairs = verify_data(audit, tokenize=not args.skip_tokenization)
        if not args.data_only:
            splits = [args.split] if args.split else ['smoke', 'confirmation', 'missing_payload']
            records = verify_results(audit, protocol, pairs, splits)
            if not args.split:
                from verify_reproduction_analysis import verify_analysis
                helper = ROOT / 'verify_reproduction_analysis.py'
                audit.hashes[str(helper.resolve())] = sha(helper)
                verify_analysis(audit, protocol, pairs)
    except Exception as error:
        audit.check(False, 'unhandled_or_missing_input', {'type': type(error).__name__, 'message': str(error)})
    return audit.finish(scope, path)


if __name__ == '__main__':
    raise SystemExit(main())
