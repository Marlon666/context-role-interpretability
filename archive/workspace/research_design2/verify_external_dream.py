"""Independent CPU audit of the complete, fixed-model DREAM retention check.

No experiment, evaluation, or metrics module is imported. No model is loaded.
Saved GPU full-vocabulary top-token IDs and normalizers are observations, not
independently regenerated inference. See the explicit scope in the JSON report.
"""
from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['USE_TORCH'] = '0'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
EXT = ROOT/'external'/'dream'
OUT = EXT/'results'
ARMS = ('main_only', 'generic', 'order', 'source')
SEEDS = (17, 29)
MODELS = ('base',) + tuple(f'{arm}_s{seed}' for arm in ARMS for seed in SEEDS)
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261102


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def json_safe(value):
    """Keep malformed numeric evidence reportable as FAIL rather than crashing."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class Audit:
    def __init__(self):
        self.checks = 0
        self.failed = 0
        self.failures = []
        self.missing = []
        self.hashes = {}
        self.derived = {}

    def check(self, label, passed, **details):
        self.checks += 1
        if not passed:
            self.failed += 1
            if len(self.failures) < 150:
                self.failures.append({'check': label, **json_safe(details)})
        return bool(passed)

    def equal(self, label, actual, expected, tolerance=1e-10):
        if isinstance(expected, dict):
            if self.check(label+'.object', isinstance(actual, dict)):
                for key, value in expected.items():
                    if self.check(label+'.'+str(key)+'.present', key in actual):
                        self.equal(label+'.'+str(key), actual[key], value, tolerance)
        elif isinstance(expected, (list, tuple)):
            if self.check(label+'.length', isinstance(actual, (list, tuple)) and len(actual) == len(expected)):
                for index, (left, right) in enumerate(zip(actual, expected)):
                    self.equal(f'{label}[{index}]', left, right, tolerance)
        elif isinstance(expected, (float, np.floating)):
            self.check(label, isinstance(actual, (int, float)) and not isinstance(actual, bool)
                       and math.isfinite(actual) and abs(actual-float(expected)) <= tolerance,
                       actual=actual, expected=float(expected), tolerance=tolerance)
        else:
            self.check(label, actual == expected and (not isinstance(expected, bool) or isinstance(actual, bool)),
                       actual=actual, expected=expected)

    def observe(self, path):
        path = Path(path).resolve()
        if not path.is_file():
            if str(path) not in self.missing:
                self.missing.append(str(path))
            self.check('required_input_exists', False, path=str(path))
            return None
        value = digest(path)
        self.hashes[str(path)] = value
        return value

    def read(self, path, rows=False):
        path = Path(path).resolve()
        if self.observe(path) is None:
            return None
        try:
            contents = path.read_text(encoding='utf-8')
            if rows:
                return [json.loads(line) for line in contents.splitlines() if line.strip()]
            return json.loads(contents)
        except Exception as error:
            self.check('input_parse', False, path=str(path), error=f'{type(error).__name__}: {error}')
            return None

    def guard(self, label, function):
        try:
            return function()
        except Exception as error:
            self.check(label+'.exception', False, error=f'{type(error).__name__}: {error}')
            return None

    def finish(self, preparation_only):
        for path, expected in list(self.hashes.items()):
            self.check('input_unchanged_during_verification', Path(path).is_file() and digest(path) == expected,
                       path=path)
        passed = self.checks > 0 and self.failed == 0 and not self.missing
        scope = ('DREAM preparation only; excludes predictions, checkpoints, inference integrity and results'
                 if preparation_only else
                 'Complete DREAM external-retention artifact audit: all original test questions; base and eight '
                 'fixed step300 full adapters; independent CPU prompt, tokenization, label, scoring-field, '
                 'dialogue-bootstrap and paired-statistic reconstruction; saved GPU observations only')
        report = {
            'status': 'PASS' if passed else 'FAIL', 'scope': scope,
            'complete_result_audit': not preparation_only,
            'checks': self.checks, 'failed_checks': self.failed,
            'failures': self.failures, 'failure_details_truncated': self.failed > len(self.failures),
            'missing_inputs': self.missing, 'input_sha256': self.hashes,
            'derived': self.derived, 'verifier_sha256': digest(__file__),
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'runtime': {'device': 'CPU', 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
                        'model_loaded': False, 'experiment_modules_imported': False},
            'limitations': [
                'Saved full-vocabulary top_token_id values are audited as GPU observations; no model forward is independently rerun.',
                'Only ABC logits are required by the frozen output schema. Argmax uniqueness against unsaved vocabulary logits is not established.',
                'When full-vocabulary logsumexp is absent, per-row ABC mass is a saved GPU observation; its range, consistency bounds, mean and confidence interval are independently audited. If present, ABC mass is additionally reconstructed from the three logits and that normalizer.',
                'Original-weight identity is checked against recorded hashes and exact saved base replay; model tensors are not loaded or independently rehashed.',
                'This human-authored examination-dialogue benchmark checks external task performance and retention, not generalization of the source/experiencer causal mechanism.',
                'The public benchmark may have appeared in pretraining; there is no decontamination claim.',
                'Original option order only; no option-permutation robustness claim. Two seeds are reported separately.',
            ],
        }
        OUT.mkdir(parents=True, exist_ok=True)
        target = OUT/('verification_external_dream_precheck.json' if preparation_only else 'verification_external_dream.json')
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(target)
        print(json.dumps({'status': report['status'], 'scope': scope, 'checks': self.checks,
                          'failed': self.failed, 'missing': len(self.missing), 'path': str(target)}, ensure_ascii=True))
        return 2 if self.missing else 0 if passed else 1


def rebuild_rows(audit, original):
    rows = []
    dialogue_ids = []
    for entry in original:
        turns, questions, dialogue_id = entry
        audit.check('raw.dialogue_structure', isinstance(dialogue_id, str)
                    and isinstance(turns, list) and bool(turns) and all(isinstance(t, str) for t in turns)
                    and isinstance(questions, list) and bool(questions), dialogue_id=dialogue_id)
        dialogue_ids.append(dialogue_id)
        for index, question in enumerate(questions):
            choices = question['choice']
            audit.check('raw.three_unique_choices_and_unambiguous_gold', len(choices) == 3
                        and len(set(choices)) == 3 and choices.count(question['answer']) == 1,
                        dialogue_id=dialogue_id, question_index=index)
            instruction = 'Read the dialogue and answer the question. Return only A, B, or C.\n\n'
            context = instruction + '\n'.join(turns) + '\n\n'
            question_text = question['question'] + '\n' + '\n'.join(
                letter+'. '+choice for letter, choice in zip('ABC', choices))
            answer_index = choices.index(question['answer'])
            rows.append({'id': f'dream_test_{dialogue_id}_q{index}', 'dialogue_id': dialogue_id,
                         'question_index': index, 'user': context+question_text,
                         'question_start': len(context), 'correct_letter': 'ABC'[answer_index],
                         'correct_event_index': answer_index, 'option_event_indices': [0, 1, 2]})
    audit.check('raw.unique_dialogues', len(set(dialogue_ids)) == len(dialogue_ids))
    audit.check('raw.unique_question_ids', len({row['id'] for row in rows}) == len(rows))
    audit.equal('raw.known_test_dialogues', len(dialogue_ids), 1287)
    audit.equal('raw.known_test_questions', len(rows), 2041)
    return rows


def preparation(audit):
    protocol_document = audit.read(EXT/'protocol.json')
    original = audit.read(EXT/'test.json')
    stored_rows = audit.read(EXT/'rows.jsonl', rows=True)
    stored_tokens = audit.read(EXT/'tokens.jsonl', rows=True)
    main_protocol = audit.read(ROOT/'protocol.json')
    study_manifest = audit.read(ROOT/'results'/'study_manifest.json')
    if any(value is None for value in (protocol_document, original, stored_rows, stored_tokens, main_protocol, study_manifest)):
        return None
    frozen = protocol_document['frozen']
    audit.equal('protocol.evaluation', frozen['evaluation'], {'batch': 4, 'max_tokens': 8192})
    audit.equal('protocol.dialogues', frozen['dialogues'], 1287)
    audit.equal('protocol.rows', frozen['rows'], 2041)
    audit.equal('primary.training.arms', main_protocol['training']['arms'], list(ARMS))
    audit.equal('primary.training.seeds', main_protocol['training']['seeds'], list(SEEDS))
    audit.equal('primary.training.steps', main_protocol['training']['steps'], 300)
    audit.equal('primary.base_model', main_protocol['model'], 'models/Qwen3-4B')
    audit.equal('primary.base_revision', main_protocol['revision'], '1cfa9a7208912126459214e8b04321603b3df60c')
    for name in ('test.json', 'license.txt', 'README.md'):
        actual = audit.observe(EXT/name)
        audit.equal('protocol.source_hash.'+name, actual, frozen['sha256'][name])
    for name, key in (('evaluate_dream.py', 'script_sha256'), ('engine.py', 'engine_sha256')):
        audit.equal('protocol.'+key, audit.observe(ROOT/name), frozen[key])
    for name in ('protocol.json', 'engine.py'):
        audit.equal('primary.frozen_source.'+name, audit.observe(ROOT/name), study_manifest['frozen']['sources'][name])
    audit.equal('protocol.rows_sha256', audit.hashes[str((EXT/'rows.jsonl').resolve())], frozen['rows_sha256'])
    audit.equal('protocol.tokens_sha256', audit.hashes[str((EXT/'tokens.jsonl').resolve())], frozen['tokens_sha256'])
    rows = rebuild_rows(audit, original)
    audit.check('raw_reconstruction.exact_saved_rows', rows == stored_rows)
    audit.check('tokens.all_rows_in_original_order', [r['id'] for r in stored_tokens] == [r['id'] for r in rows])
    model_dir = WORK/main_protocol['model']
    model_configuration = audit.read(model_dir/'config.json')
    for name in ('tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt'):
        audit.observe(model_dir/name)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side='left')
    encoded_letters = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABC']
    audit.check('tokenizer.single_token_ABC', all(len(ids) == 1 for ids in encoded_letters))
    label_ids = [ids[0] for ids in encoded_letters]
    output_vocabulary_size = model_configuration['vocab_size']
    audit.check('tokenizer.output_vocabulary_contains_tokenizer', output_vocabulary_size >= len(tokenizer))
    audit.check('tokenizer.distinct_ABC_ids', len(set(label_ids)) == 3)
    lengths = []
    for row, saved in zip(rows, stored_tokens):
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': row['user']}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids = encoded['input_ids']
        offsets = encoded['offset_mapping']
        boundary = rendered.index(row['user']) + row['question_start']
        audit.check('tokenizer.boundary_does_not_split_token', all(not start < boundary < end for start, end in offsets), id=row['id'])
        prefix = next(i for i, (start, end) in enumerate(offsets) if start >= boundary and end > start)
        audit.check('tokenizer.exact_ids', saved['input_ids'] == ids, id=row['id'])
        audit.equal('tokenizer.prefix_length.'+row['id'], saved['prefix_length'], prefix)
        audit.equal('tokenizer.length.'+row['id'], saved['tokens'], len(ids))
        audit.check('tokenizer.boundary_and_no_truncation', 0 < prefix < len(ids) <= 8192, id=row['id'])
        for letter, token_id in zip('ABC', label_ids):
            audit.check('tokenizer.answer_append.'+letter, tokenizer.encode(rendered+letter, add_special_tokens=False) == ids+[token_id], id=row['id'])
        lengths.append(len(ids))
    length_summary = {'min': min(lengths), 'max': max(lengths), 'mean': float(np.mean(lengths)),
                      'over512': sum(n > 512 for n in lengths), 'no_truncation': True}
    audit.equal('protocol.lengths', frozen['lengths'], length_summary)
    audit.derived['preparation'] = {'rows': len(rows), 'dialogues': len(original), 'lengths': length_summary,
                                  'ABC_token_ids': label_ids, 'vocabulary_size': output_vocabulary_size,
                                  'tokenizer_size': len(tokenizer),
                                  'gold_counts': dict(Counter(row['correct_letter'] for row in rows)),
                                  'all_original_test_questions_rebuilt': True}
    return rows, label_ids, output_vocabulary_size, frozen


def verify_predictions(audit, name, rows, predictions, label_ids, vocab_size):
    tag = 'predictions.'+name
    audit.check(tag+'.all_original_rows_in_order', [p['id'] for p in predictions] == [r['id'] for r in rows])
    audit.check(tag+'.exact_row_count', len(predictions) == len(rows))
    correct, invalid, tied, mass = [], [], [], []
    normalizer_count = 0
    max_mass_error = 0.0
    for row, prediction in zip(rows, predictions):
        row_tag = tag+'.'+row['id']
        top = prediction['top_token_id']
        logits = prediction['logits']
        audit.check(row_tag+'.top_token_valid', isinstance(top, int) and not isinstance(top, bool) and 0 <= top < vocab_size)
        audit.check(row_tag+'.three_finite_logits', len(logits) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in logits))
        largest = max(logits)
        tie = sum(logit == largest for logit in logits) > 1
        pred = 'ABC'[label_ids.index(top)] if top in label_ids else 'other'
        is_correct = pred == row['correct_letter'] and not tie
        is_invalid = pred == 'other'
        event = None if is_invalid else 'ABC'.index(pred)
        for key, expected in (('pred', pred), ('strict_correct', is_correct), ('invalid', is_invalid),
                              ('tie', tie), ('pred_event_index', event)):
            audit.equal(row_tag+'.'+key, prediction[key], expected)
        if not is_invalid:
            audit.equal(row_tag+'.reported_global_top_is_ABC_top', logits[event], largest)
        value = prediction['mass']
        numerical_exception = False
        if isinstance(value, (int, float)) and math.isfinite(value) and 1 < value <= 1+3e-5:
            # Preserve the observation. Accept only a separately replayed row
            # with a valid FP64 normalizer, not a generic relaxation of bounds.
            diagnostic = audit.read(OUT/'mass_numerical_diagnostic.json')
            if diagnostic is not None:
                matches = [r for r in diagnostic['records'] if r['id'] == row['id']]
                if len(matches) == 1:
                    d = matches[0]
                    numerical_exception = (diagnostic['status'] == 'PASS'
                        and diagnostic['original_prediction_sha256'] == digest(OUT/f'{name}.jsonl')
                        and diagnostic['source_sha256'] == audit.observe(ROOT/'diagnose_dream_mass.py')
                        and d['saved'] == prediction
                        and d['candidate_logits_replayed'] == logits
                        and d['argmax_replayed'] == top
                        and d['fp32_mass_replayed'] == value
                        and 0 <= d['fp64_mass_from_same_full_logits'] <= 1
                        and abs(value-d['fp64_mass_from_same_full_logits']) <= 3e-5)
                    if numerical_exception:
                        audit.derived.setdefault('documented_fp32_mass_overshoots', []).append(
                            {'model':name,'id':row['id'],'saved_mass':value,
                             'fp64_mass':d['fp64_mass_from_same_full_logits'],
                             'raw_prediction_not_modified':True})
        audit.check(row_tag+'.mass_probability_or_documented_fp32_roundoff',
                    isinstance(value, (int, float)) and math.isfinite(value)
                    and (0 <= value <= 1 or numerical_exception))
        sum_exp = sum(math.exp(logit-largest) for logit in logits)
        if is_invalid:
            audit.check(row_tag+'.mass_consistent_with_outside_top', value <= sum_exp/(sum_exp+1)+3e-5)
        else:
            audit.check(row_tag+'.mass_consistent_with_inside_top', value+3e-5 >= sum_exp/(sum_exp+vocab_size-3))
        normalizer_key = next((key for key in ('vocab_logsumexp', 'full_vocab_logsumexp', 'logsumexp') if key in prediction), None)
        if normalizer_key is not None:
            normalizer = prediction[normalizer_key]
            audit.check(row_tag+'.finite_vocab_logsumexp', isinstance(normalizer, (int, float)) and math.isfinite(normalizer))
            reconstructed = math.exp(largest+math.log(sum_exp)-normalizer)
            error = abs(value-reconstructed)
            audit.check(row_tag+'.ABC_mass_from_logits_and_normalizer', error <= 3e-5, observed=value, reconstructed=reconstructed)
            normalizer_count += 1
            max_mass_error = max(max_mass_error, error)
        correct.append(is_correct)
        invalid.append(is_invalid)
        tied.append(tie)
        mass.append(float(value))
    audit.derived.setdefault('mass_evidence', {})[name] = {
        'rows_with_saved_full_vocab_logsumexp': normalizer_count,
        'rows_using_saved_mass_observation': len(predictions)-normalizer_count,
        'maximum_mass_reconstruction_absolute_error': max_mass_error if normalizer_count else None,
    }
    return {'correct': np.asarray(correct, dtype=bool), 'invalid': np.asarray(invalid, dtype=bool),
            'tie': np.asarray(tied, dtype=bool), 'mass': np.asarray(mass, dtype=np.float64)}


def bootstrap_summaries(rows, observations):
    dialogues = sorted({r['dialogue_id'] for r in rows})
    group_lookup = {name: i for i, name in enumerate(dialogues)}
    memberships = np.asarray([group_lookup[r['dialogue_id']] for r in rows])
    count = len(dialogues)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    multiplicities = np.empty((BOOTSTRAP_DRAWS, count), dtype=np.float64)
    for draw in range(BOOTSTRAP_DRAWS):
        selected = rng.integers(count, size=count)
        multiplicities[draw] = np.bincount(selected, minlength=count)

    def statistic(values, eligible=None):
        values = np.asarray(values, dtype=np.float64)
        eligible = np.ones(len(rows)) if eligible is None else np.asarray(eligible, dtype=np.float64)
        numerator = np.bincount(memberships, weights=values, minlength=count)
        denominator = np.bincount(memberships, weights=eligible, minlength=count)
        bootstrap_denominator = multiplicities @ denominator
        valid = bootstrap_denominator > 0
        estimates = (multiplicities @ numerator)[valid]/bootstrap_denominator[valid]
        return {'estimate': float(values.sum()/eligible.sum()) if eligible.sum() else None,
                'ci95': np.quantile(estimates, [0.025, 0.975]).tolist() if len(estimates) else [None, None],
                'numerator': float(values.sum()), 'denominator': float(eligible.sum())}

    baseline = observations['base']['correct']
    result = {}
    for name in MODELS:
        current = observations[name]
        correct = current['correct']
        result[name] = {'rows': len(rows), 'dialogues': count, 'accuracy': statistic(correct),
                        'gain_vs_base': statistic(correct.astype(float)-baseline.astype(float)),
                        'harm': statistic(baseline & ~correct, baseline),
                        'invalid': statistic(current['invalid']), 'tie': statistic(current['tie']),
                        'abc_mass': statistic(current['mass']), 'bootstrap_draws': BOOTSTRAP_DRAWS,
                        'bootstrap_seed': BOOTSTRAP_SEED, 'cluster': 'dialogue'}
    return result


def complete(audit, prepared):
    summary = audit.read(OUT/'summary.json')
    checkpoint_manifest = audit.read(ROOT/'results'/'final_checkpoint_manifest.json')
    integrity = audit.read(ROOT/'results'/'integrity.json')
    raw = {name: audit.read(OUT/(name+'.jsonl'), rows=True) for name in MODELS}
    manifests = {name: audit.read(OUT/(name+'.manifest.json')) for name in MODELS}
    replay = audit.read(OUT/'base_replay.jsonl', rows=True)
    if prepared is None:
        return
    rows, label_ids, vocab_size, frozen = prepared
    protocol_sha = audit.hashes[str((EXT/'protocol.json').resolve())]
    checkpoints = checkpoint_manifest['locked']['models'] if checkpoint_manifest is not None else {}
    if checkpoint_manifest is not None:
        audit.equal('checkpoint_manifest.model_set', sorted(checkpoints), sorted(MODELS[1:]))
        audit.equal('checkpoint_manifest.study_manifest_sha256', checkpoint_manifest['locked']['study_manifest_sha256'],
                    audit.hashes[str((ROOT/'results'/'study_manifest.json').resolve())])
        audit.equal('checkpoint_manifest.no_test_selection', checkpoint_manifest['locked']['all_training_completed_before_first_test'], True)
    for name in MODELS:
        checkpoint_sha = None
        if name != 'base' and name in checkpoints:
            entry = checkpoints[name]
            arm, seed_string = name.rsplit('_s', 1)
            audit.equal('checkpoint.'+name+'.arm', entry['arm'], arm)
            audit.equal('checkpoint.'+name+'.seed', entry['seed'], int(seed_string))
            audit.equal('checkpoint.'+name+'.step', entry['step'], 300)
            checkpoint = Path(entry['checkpoint'])
            if not checkpoint.is_absolute():
                checkpoint = ROOT/checkpoint
            checkpoint_sha = audit.observe(checkpoint)
            audit.equal('checkpoint.'+name+'.sha256', checkpoint_sha, entry['checkpoint_sha256'])
            audit.equal('checkpoint.'+name+'.filename', checkpoint.name, name+'_step300.pt')
            log_path = ROOT/entry['training_log']
            training = audit.read(log_path)
            if training is not None:
                audit.equal('checkpoint.'+name+'.training_log_sha256', audit.hashes[str(log_path.resolve())], entry['training_log_sha256'])
                audit.equal('checkpoint.'+name+'.training_complete', training['complete'], True)
                audit.equal('checkpoint.'+name+'.training_steps', training['steps'], 300)
                audit.equal('checkpoint.'+name+'.training_checkpoint_sha256', training['checkpoint_sha256'], checkpoint_sha)
        if manifests[name] is not None:
            audit.equal('manifest.'+name+'.inputs', manifests[name]['inputs'],
                        {'protocol_sha256': protocol_sha, 'checkpoint_sha256': checkpoint_sha})
            if raw[name] is not None:
                audit.equal('manifest.'+name+'.output_sha256', manifests[name]['output_sha256'],
                            audit.hashes[str((OUT/(name+'.jsonl')).resolve())])
    observations = {}
    for name, predictions in raw.items():
        if predictions is not None:
            observation = audit.guard('predictions.'+name, lambda name=name, predictions=predictions:
                                      verify_predictions(audit, name, rows, predictions, label_ids, vocab_size))
            if observation is not None and len(predictions) == len(rows):
                observations[name] = observation
    if replay is not None and raw['base'] is not None:
        audit.check('base_replay.exact_saved_observations', replay == raw['base'])
        audit.check('base_replay.byte_identical', audit.hashes[str((OUT/'base_replay.jsonl').resolve())]
                    == audit.hashes[str((OUT/'base.jsonl').resolve())])
    if summary is not None:
        audit.equal('summary.complete', summary['complete'], True)
        audit.equal('summary.protocol_sha256', summary['protocol_sha256'], protocol_sha)
        audit.equal('summary.exact_model_set', sorted(summary['models']), sorted(MODELS))
        audit.equal('summary.original_weights_identical', summary['original_weights_identical'], True)
        audit.equal('summary.base_replay_exact', summary['base_replay_exact'], True)
        audit.equal('summary.base_replay_sha256', summary['base_replay_sha256'], audit.hashes.get(str((OUT/'base_replay.jsonl').resolve())))
        expected_prediction_paths = {str((OUT/(name+'.jsonl')).resolve()) for name in MODELS}
        claimed_hashes = {str(Path(path).resolve()): value for path, value in summary['input_sha256'].items()}
        audit.equal('summary.prediction_input_set', sorted(claimed_hashes), sorted(expected_prediction_paths))
        for path in expected_prediction_paths:
            audit.equal('summary.prediction_input_sha256.'+Path(path).name, claimed_hashes.get(path), audit.hashes.get(path))
        if integrity is not None:
            audit.equal('summary.primary_integrity_sha256', summary['primary_integrity_sha256'], audit.hashes[str((ROOT/'results'/'integrity.json').resolve())])
            audit.equal('integrity.before_after_parameter_hash', integrity['parameter_hash_after'], integrity['parameter_hash_before'])
            audit.equal('integrity.original_parameters_byte_identical', integrity['original_parameters_byte_identical'], True)
            audit.equal('integrity.base_parameter_hash', summary['base_parameter_sha256'], integrity['parameter_hash_before'])
            audit.equal('integrity.final_checkpoint_manifest_sha256', integrity['final_checkpoint_manifest_sha256'],
                        audit.hashes.get(str((ROOT/'results'/'final_checkpoint_manifest.json').resolve())))
        if set(observations) == set(MODELS):
            recomputed = bootstrap_summaries(rows, observations)
            audit.equal('summary.models', summary['models'], recomputed)
            decisions = {}
            for arm in ARMS:
                gains = [recomputed[f'{arm}_s{seed}']['gain_vs_base'] for seed in SEEDS]
                decisions[arm] = {'point_estimate_retention': all(gain['estimate'] >= -.03 for gain in gains),
                                  'confidence_qualified_retention': all(gain['ci95'][0] >= -.03 for gain in gains)}
            audit.equal('summary.arms', summary['arms'], decisions)
            audit.derived['models'] = recomputed
            audit.derived['arms'] = decisions
            audit.derived['bootstrap'] = {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                                          'resampling_unit': 'whole dialogue', 'paired_across_models': True,
                                          'aggregation': 'question-weighted ratio after dialogue resampling'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Write a separately named preparation-only report; never certify final results.')
    arguments = parser.parse_args()
    audit = Audit()
    prepared = audit.guard('preparation', lambda: preparation(audit))
    if not arguments.prepare_only:
        audit.guard('complete_results', lambda: complete(audit, prepared))
    return audit.finish(arguments.prepare_only)


if __name__ == '__main__':
    sys.exit(main())
