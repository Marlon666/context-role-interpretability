"""Independent CPU-only training/checkpoint audit for explicit-context fusion.

Public API: ``audit_training(root) -> dict``. It does not write any files.
Only NumPy and safetensors' NumPy reader are used; no experiment module, torch,
transformer model, optimizer, or GPU is loaded. Missing required evidence fails.
The parent verifier owns data semantics, prediction/statistical verification,
and evaluation intervention checks, which are outside this module's scope.
"""
from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['USE_TORCH'] = '0'
os.environ['USE_TF'] = '0'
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
from safetensors import safe_open

SEEDS = (17, 29, 43)
ARMS = ('response_only', 'context_CE', 'context_CE_plus_correspondence')
COMPONENTS = ('response_encoder', 'context_encoder', 'cross', 'pre_classifier', 'classifier', 'membership')
TAGS = tuple(f'{arm}_s{seed}' for seed in SEEDS for arm in ARMS)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_detail(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return safe_detail(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {str(k): safe_detail(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_detail(v) for v in value]
    if isinstance(value, set):
        return sorted(safe_detail(v) for v in value)
    return value


class TrainingAudit:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.checks = 0
        self.failed = 0
        self.failures = []
        self.missing = []
        self.hashes = {}
        self.derived = {}

    def need(self, condition, key, detail=None):
        self.checks += 1
        if not condition:
            self.failed += 1
            if len(self.failures) < 250:
                self.failures.append({'check': key, 'detail': safe_detail(detail)})
        return bool(condition)

    def equal(self, actual, expected, key):
        correct = actual == expected and (not isinstance(expected, bool) or isinstance(actual, bool))
        return self.need(correct, key, {'actual': actual, 'expected': expected})

    def near(self, actual, expected, key, atol=1e-6, rtol=1e-6):
        return self.need(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                         and math.isfinite(actual) and abs(actual-expected) <= atol+rtol*abs(expected),
                         key, {'actual': actual, 'expected': expected, 'atol': atol, 'rtol': rtol})

    def consume(self, path):
        path = Path(path).resolve()
        name = str(path)
        if name in self.hashes:
            return self.hashes[name]
        if not path.is_file():
            if name not in self.missing:
                self.missing.append(name)
                self.need(False, 'required_input_missing', name)
            return None
        self.hashes[name] = sha256(path)
        return self.hashes[name]

    def file(self, path, expected, key):
        actual = self.consume(path)
        self.need(isinstance(expected, str) and len(expected) == 64
                  and all(c in '0123456789abcdef' for c in expected), key+'/sha256_format')
        self.equal(actual, expected, key+'/sha256')

    def read(self, path, jsonl=False):
        if self.consume(path) is None:
            return None
        try:
            text = Path(path).read_text(encoding='utf-8')
            return [json.loads(line) for line in text.splitlines() if line.strip()] if jsonl else json.loads(text)
        except Exception as error:
            self.need(False, 'input_parse_failed', {'path': str(path), 'error': f'{type(error).__name__}: {error}'})
            return None

    def section(self, name, function):
        try:
            return function()
        except Exception as error:
            self.need(False, name+'/audit_exception', f'{type(error).__name__}: {error}')
            return None

    def report(self):
        for path, expected in self.hashes.items():
            self.section('immutability/'+Path(path).name,
                         lambda path=path, expected=expected:
                         self.need(Path(path).is_file() and sha256(path) == expected,
                                   'input_unchanged_during_audit', path))
        return {
            'status': 'PASS' if self.checks and not self.failed and not self.missing else 'FAIL',
            'scope': 'Fusion training only: prepared hashes and schedules, all nine fixed 400-step logs, '
                     'NumPy reconstruction of initial/final checkpoint and component state hashes, '
                     'foundation identity, frozen context tensors, actual parameter updates, unused '
                     'parameter invariance, and final-checkpoint lock before held-out evaluation.',
            'checks': self.checks, 'failed_checks': self.failed,
            'failures': self.failures, 'failure_details_truncated': self.failed > len(self.failures),
            'missing_inputs': self.missing, 'input_sha256': self.hashes, 'derived': self.derived,
            'verifier_sha256': sha256(__file__), 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'runtime': {'device': 'CPU', 'model_loaded': False, 'torch_imported_by_verifier': False,
                        'experiment_modules_imported': False, 'tensor_reader': 'safetensors numpy'},
            'limitations': [
                'Optimizer steps, intermediate gradient absence, context eval mode and initial per-arm state are audited through frozen source and saved observations; training is not independently rerun.',
                'Initial and final frozen-context bytes are independently compared. Endpoint equality alone cannot prove that a tensor never changed and was restored between those endpoints.',
                'Per-arm starting hashes are checked against the saved same-seed initial checkpoint; the framework random initializer is not independently replayed.',
                'This report verifies every source listed by the preparation manifest and its execution linkage. Independent coverage of analysis-code freeze, label semantics, model outputs, interventions and inferential statistics belongs to the enclosing verifier.',
                'Timestamp chronology and hashes establish consistency of recorded evidence, not an external trusted timestamp or proof of unrecorded execution history.',
            ],
        }


def encoder_keys():
    names = ['embeddings.word_embeddings.weight', 'embeddings.position_embeddings.weight',
             'embeddings.LayerNorm.weight', 'embeddings.LayerNorm.bias']
    for layer in range(6):
        for module in ('attention.q_lin', 'attention.k_lin', 'attention.v_lin', 'attention.out_lin',
                       'sa_layer_norm', 'ffn.lin1', 'ffn.lin2', 'output_layer_norm'):
            for parameter in ('weight', 'bias'):
                names.append(f'transformer.layer.{layer}.{module}.{parameter}')
    return names


def parameter_schema():
    """Independent complete parameter order and shapes of this fixed architecture."""
    encoder = {
        'embeddings.word_embeddings.weight': (30522, 768),
        'embeddings.position_embeddings.weight': (512, 768),
        'embeddings.LayerNorm.weight': (768,), 'embeddings.LayerNorm.bias': (768,),
    }
    for layer in range(6):
        for module in ('attention.q_lin', 'attention.k_lin', 'attention.v_lin', 'attention.out_lin',
                       'sa_layer_norm', 'ffn.lin1', 'ffn.lin2', 'output_layer_norm'):
            if module == 'ffn.lin1':
                weight, bias = (3072, 768), (3072,)
            elif module == 'ffn.lin2':
                weight, bias = (768, 3072), (768,)
            elif 'layer_norm' in module:
                weight, bias = (768,), (768,)
            else:
                weight, bias = (768, 768), (768,)
            encoder[f'transformer.layer.{layer}.{module}.weight'] = weight
            encoder[f'transformer.layer.{layer}.{module}.bias'] = bias
    result = {}
    for component in ('response_encoder', 'context_encoder'):
        for name in encoder_keys():
            result[component+'.'+name] = encoder[name]
    for projection in ('q', 'k', 'v', 'o'):
        result[f'cross.{projection}.weight'] = (768, 768)
    for name, shape in (('pre_classifier', (768, 768)), ('classifier', (2, 768)), ('membership', (2, 768))):
        result[name+'.weight'] = shape
        result[name+'.bias'] = (shape[0],)
    return result


def hash_tensor(hasher, name, value):
    # The saved runner hash includes module registration order and torch dtype text.
    if value.dtype != np.dtype('float32'):
        raise ValueError(f'Expected FP32 master tensor for {name}; got {value.dtype}')
    hasher.update(f'{name}:torch.float32:{tuple(value.shape)}'.encode())
    hasher.update(memoryview(np.ascontiguousarray(value)).cast('B'))


def same_bytes(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and bool(
        np.array_equal(left.view(np.uint8), right.view(np.uint8)))


def squared_change(left, right):
    """Float64 accumulation in bounded chunks; no full-size double tensor copies."""
    flat_left, flat_right = left.reshape(-1), right.reshape(-1)
    result = 0.0
    for start in range(0, len(flat_left), 262144):
        delta = flat_left[start:start+262144].astype(np.float64)-flat_right[start:start+262144]
        result += float(np.sum(delta*delta, dtype=np.float64))
    return result


def regenerate_schedule(seed, natural_count, quartets, cfg):
    generator = np.random.default_rng(seed+20261104)
    populations = {policy: np.asarray([i for i, q in enumerate(quartets) if q['policy'] == policy])
                   for policy in ('random', 'hard')}
    main_pending = []
    auxiliary_pending = {policy: [] for policy in populations}
    result = []
    for step in range(1, 401):
        while len(main_pending) < 16:
            main_pending.extend(generator.permutation(natural_count).tolist())
        main, main_pending = main_pending[:16], main_pending[16:]
        selected = []
        for policy, amount in cfg['aux_policy_counts'].items():
            if len(populations[policy]) < amount:
                raise ValueError(f'Insufficient quartet population for {policy}')
            while len(auxiliary_pending[policy]) < amount:
                auxiliary_pending[policy].extend(generator.permutation(populations[policy]).tolist())
            selected.extend(auxiliary_pending[policy][:amount])
            auxiliary_pending[policy] = auxiliary_pending[policy][amount:]
        result.append({'step': step, 'main_indices': main, 'quartet_indices': selected,
                       'aux_cell_indices': [4*quartet+cell for quartet in selected for cell in range(4)]})
    return result


def verify_preparation(a, p, prepared, execution):
    root = a.root
    cfg = p['training']
    a.equal(p['seeds'], list(SEEDS), 'protocol/three_fixed_seeds')
    expected = {'arms': list(ARMS), 'total_runs': 9, 'steps': 400, 'main_batch_size': 16,
                'aux_batch_size': 16, 'aux_quartets_per_step': 4,
                'aux_policy_counts': {'random': 2, 'hard': 2},
                'main_examples_per_run': 6400, 'aux_cells_per_run': 6400,
                'encoder_learning_rate': 2e-5, 'new_parameters_learning_rate': 1e-3,
                'optimizer': 'AdamW', 'weight_decay': .01, 'gradient_clip_norm': 1.,
                'warmup_steps': 40, 'auxiliary_weight': .5,
                'arm_specs': {'response_only': {'gate': 0, 'auxiliary_weight': 0},
                              'context_CE': {'gate': 1, 'auxiliary_weight': 0},
                              'context_CE_plus_correspondence': {'gate': 1, 'auxiliary_weight': .5}}}
    for key, value in expected.items():
        a.equal(cfg.get(key), value, 'protocol/fixed_training/'+key)
    a.equal(prepared['schema'], 'fusion-preparation-v1', 'preparation/schema')
    a.need({'engine.py', 'training_runner.py', 'protocol.json', 'causal_protocol.json'} <= set(prepared['source_hashes']),
           'preparation/core_source_coverage')
    for name, expected_hash in prepared['source_hashes'].items():
        a.file(root/name, expected_hash, 'preparation/source/'+name)
    data_root = Path(p['data_root'])
    input_paths = {str((data_root/f'{kind}_{split}.jsonl').resolve()) for split in ('train', 'val', 'test')
                   for kind in ('natural', 'quartets')}
    claimed_inputs = {str(Path(path).resolve()): value for path, value in prepared['input_hashes'].items()}
    a.equal(set(claimed_inputs), input_paths, 'preparation/all_six_original_data_inputs')
    for path, expected_hash in claimed_inputs.items():
        a.file(path, expected_hash, 'preparation/input/'+Path(path).name)
    outputs = {str(Path(name)) for name in prepared['output_hashes']}
    required_outputs = {str(Path('data')/f'{split}_encoded.npz') for split in ('train', 'val', 'test')}
    required_outputs.update(str(Path('data')/f'donors_{split}_{policy}.json')
                            for split in ('train', 'val', 'test') for policy in ('random', 'hard'))
    required_outputs.update(str(Path('schedules')/f'seed_{seed}.json') for seed in SEEDS)
    a.equal(outputs, required_outputs, 'preparation/exact_output_coverage')
    for name, expected_hash in prepared['output_hashes'].items():
        a.file(root/name, expected_hash, 'preparation/output/'+name)
    a.equal(prepared['self_check']['status'], 'PASS', 'preparation/CPU_fixture_pass')
    natural = a.read(data_root/'natural_train.jsonl', jsonl=True)
    quartets = a.read(data_root/'quartets_train.jsonl', jsonl=True)
    if natural is not None and quartets is not None:
        a.equal(len(natural), 2113, 'schedule/original_natural_train_count')
        a.equal(dict(Counter(q['policy'] for q in quartets)), {'random': 995, 'hard': 995}, 'schedule/original_quartet_train_counts')
        for seed in SEEDS:
            saved = a.read(root/'schedules'/f'seed_{seed}.json')
            if saved is None:
                continue
            rebuilt = regenerate_schedule(seed, len(natural), quartets, cfg)
            a.need(saved == rebuilt, f'schedule/seed{seed}/independent_exact_reconstruction')
            a.equal(len(saved), 400, f'schedule/seed{seed}/400_steps')
            for step in saved:
                tag = f'schedule/seed{seed}/step{step["step"]}'
                mi, qi, ai = step['main_indices'], step['quartet_indices'], step['aux_cell_indices']
                a.equal(len(mi), 16, tag+'/main_batch')
                a.equal(len(qi), 4, tag+'/quartet_batch')
                a.equal(len(ai), 16, tag+'/aux_batch')
                a.need(all(isinstance(i, int) and 0 <= i < len(natural) for i in mi), tag+'/train_main_bounds')
                a.need(all(isinstance(i, int) and 0 <= i < len(quartets) for i in qi), tag+'/train_quartet_bounds')
                a.equal(dict(Counter(quartets[i]['policy'] for i in qi)), {'random': 2, 'hard': 2}, tag+'/balanced_policies')
                a.equal(ai, [4*q+c for q in qi for c in range(4)], tag+'/complete_quartets')
        a.derived['schedule'] = {'steps': 400, 'main_examples_per_run': 6400, 'aux_cells_per_run': 6400,
                                 'seed_offset': 20261104, 'independently_regenerated': True}
    if execution is not None:
        a.file(root/'data/prepared_manifest.json', execution['preparation_manifest_sha256'], 'execution/preparation_link')
        a.equal(execution['sources'], prepared['source_hashes'], 'execution/source_hashes_identical')
        a.equal(execution['configuration'], cfg, 'execution/frozen_training_configuration')
        a.need(prepared['created_epoch'] <= execution['created_epoch'], 'chronology/preparation_before_execution')
        a.file(Path(p['pretrained_path'])/'model.safetensors', execution['foundation_model_sha256'], 'execution/foundation_model')


def scan_initial(a, path, foundation, tag):
    schema = parameter_schema()
    state = hashlib.sha256()
    components = {name: hashlib.sha256() for name in COMPONENTS}
    with safe_open(str(path), framework='numpy') as saved, safe_open(str(foundation), framework='numpy') as base:
        a.equal(set(saved.keys()), set(schema), tag+'/complete_parameter_schema')
        a.need({'distilbert.'+key for key in encoder_keys()} <= set(base.keys()), tag+'/foundation_encoder_schema')
        for name, shape in schema.items():
            value = saved.get_tensor(name)
            a.equal(tuple(value.shape), shape, tag+'/shape/'+name)
            a.equal(str(value.dtype), 'float32', tag+'/dtype/'+name)
            a.need(bool(np.isfinite(value).all()), tag+'/finite/'+name)
            component, relative = name.split('.', 1)
            hash_tensor(state, name, value)
            hash_tensor(components[component], relative, value)
            if component in ('response_encoder', 'context_encoder'):
                original = base.get_tensor('distilbert.'+relative)
                a.need(same_bytes(value, original), tag+'/foundation_bitwise/'+name)
                del original
            elif name == 'cross.o.weight' or name.endswith('.bias'):
                a.need(bool(np.count_nonzero(value) == 0), tag+'/zero_initialization/'+name)
            else:
                a.need(bool(np.any(value != 0)), tag+'/nonzero_initialization/'+name)
                # Distribution checks cannot reconstruct the framework's seeded RNG.
                a.need(abs(float(value.mean(dtype=np.float64))) < .003 and .015 < float(value.std(dtype=np.float64)) < .025,
                       tag+'/declared_normal_initialization_scale/'+name)
            del value
    return {'state_hash': state.hexdigest(), 'component_hashes': {key: h.hexdigest() for key, h in components.items()}}


def verify_initial(a, p, seed):
    tag = f'initial_s{seed}'
    path = a.root/'checkpoints'/f'{tag}.safetensors'
    record = a.read(a.root/'results'/f'{tag}.json')
    foundation = Path(p['pretrained_path'])/'model.safetensors'
    if record is None or a.consume(path) is None or a.consume(foundation) is None:
        return None
    a.file(path, record['checkpoint_sha256'], tag+'/checkpoint')
    result = scan_initial(a, path, foundation, tag)
    a.equal(record['state_hash'], result['state_hash'], tag+'/reconstructed_full_state_hash')
    a.equal(record['component_hashes'], result['component_hashes'], tag+'/reconstructed_component_hashes')
    a.equal(record['context_encoder_hash'], result['component_hashes']['context_encoder'], tag+'/reconstructed_context_hash')
    a.equal(result['component_hashes']['response_encoder'], result['component_hashes']['context_encoder'], tag+'/independent_foundation_encoders_identical')
    a.equal(record['zero_output_weight'], True, tag+'/recorded_zero_output_weight')
    return result


def scan_final(a, initial_path, final_path, tag, arm):
    schema = parameter_schema()
    state = hashlib.sha256()
    components = {name: hashlib.sha256() for name in COMPONENTS}
    changed = {name: [] for name in COMPONENTS}
    component_l2_squared = {name: 0. for name in COMPONENTS}
    per_layer_changed = {f'transformer.layer.{layer}.': False for layer in range(6)}
    with safe_open(str(initial_path), framework='numpy') as initial, safe_open(str(final_path), framework='numpy') as final:
        a.equal(set(final.keys()), set(schema), tag+'/complete_final_parameter_schema')
        for name, shape in schema.items():
            left, right = initial.get_tensor(name), final.get_tensor(name)
            a.equal(tuple(right.shape), shape, tag+'/shape/'+name)
            a.equal(str(right.dtype), 'float32', tag+'/dtype/'+name)
            a.need(bool(np.isfinite(right).all()), tag+'/finite/'+name)
            component, relative = name.split('.', 1)
            hash_tensor(state, name, right)
            hash_tensor(components[component], relative, right)
            identical = same_bytes(left, right)
            if component == 'context_encoder':
                a.need(identical, tag+'/frozen_context_bitwise/'+relative)
            elif component == 'cross' and arm == 'response_only':
                a.need(identical, tag+'/unused_cross_bitwise/'+relative)
            elif component == 'membership' and arm != 'context_CE_plus_correspondence':
                a.need(identical, tag+'/unused_membership_bitwise/'+relative)
            if not identical:
                changed[component].append(relative)
                component_l2_squared[component] += squared_change(left, right)
                if component == 'response_encoder':
                    for prefix in per_layer_changed:
                        if relative.startswith(prefix):
                            per_layer_changed[prefix] = True
            if component in ('pre_classifier', 'classifier'):
                a.need(not identical, tag+'/actual_trained_head_update/'+name)
            if component == 'cross' and arm != 'response_only':
                a.need(not identical, tag+'/actual_cross_projection_update/'+relative)
            if component == 'membership' and arm == 'context_CE_plus_correspondence':
                a.need(not identical, tag+'/actual_membership_update/'+relative)
            del left, right
    a.need(any(name.startswith('embeddings.') for name in changed['response_encoder']), tag+'/actual_response_embedding_update')
    for layer, updated in per_layer_changed.items():
        a.need(updated, tag+'/actual_response_layer_update/'+layer)
    a.equal(bool(changed['cross']), arm != 'response_only', tag+'/cross_update_policy')
    a.equal(bool(changed['membership']), arm == 'context_CE_plus_correspondence', tag+'/membership_update_policy')
    a.equal(changed['context_encoder'], [], tag+'/context_never_changes_at_endpoints')
    return {'state_hash': state.hexdigest(), 'component_hashes': {key: h.hexdigest() for key, h in components.items()},
            'changed_tensors': {key: len(value) for key, value in changed.items()},
            'component_change_l2': {key: math.sqrt(value) for key, value in component_l2_squared.items()}}


def verify_log(a, p, tag, log, initial):
    arm, seed = tag.rsplit('_s', 1)
    cfg = p['training']
    for key, value in (('complete', True), ('arm', arm), ('seed', int(seed)), ('steps', 400),
                       ('main_exposures', 6400), ('aux_exposures', 6400), ('selected_on_test', False)):
        a.equal(log.get(key), value, tag+'/training/'+key)
    history = log['training']
    a.equal([entry['step'] for entry in history], list(range(1, 401)), tag+'/all_400_optimizer_step_records')
    a.equal([entry['step'] for entry in log['dev']], [100, 200, 300, 400], tag+'/fixed_DEV_monitoring_steps')
    a.need(isinstance(log['seconds'], (int, float)) and math.isfinite(log['seconds']) and log['seconds'] > 0, tag+'/finite_training_duration')
    for entry in history:
        step = entry['step']
        for key in ('main_loss', 'aux_loss', 'combined_loss', 'gradient_norm_before_clip'):
            value = entry[key]
            a.need(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, tag+f'/step{step}/finite_'+key)
        expected_loss = entry['main_loss']+(.5*entry['aux_loss'] if arm == 'context_CE_plus_correspondence' else 0.)
        a.near(entry['combined_loss'], expected_loss, tag+f'/step{step}/arm_specific_loss_equation')
        factor = step/40 if step < 40 else max(0., (400-step)/360)
        rates = entry['learning_rates_after_step']
        a.equal(len(rates), 2, tag+f'/step{step}/two_optimizer_groups')
        for index, rate in enumerate((cfg['encoder_learning_rate'], cfg['new_parameters_learning_rate'])):
            a.near(rates[index], rate*factor, tag+f'/step{step}/fixed_learning_rate{index}', atol=1e-15, rtol=1e-12)
    a.need(any(entry['gradient_norm_before_clip'] > 0 for entry in history), tag+'/nonzero_recorded_gradients')
    if initial is not None:
        a.equal(log['starting_state_hash'], initial['state_hash'], tag+'/same_seed_initial_full_state')
        a.equal(log['initial_component_hashes'], initial['component_hashes'], tag+'/same_seed_initial_components')
        expected_context = initial['component_hashes']['context_encoder']
        a.equal(log['context_encoder_hash_before'], expected_context, tag+'/initial_context_hash')
        a.equal(log['context_encoder_hash_after'], expected_context, tag+'/final_context_hash')


def verify_run(a, p, tag, lock, initial):
    arm, seed = tag.rsplit('_s', 1)
    log = a.read(a.root/'results/training'/f'{tag}.json')
    if log is not None:
        verify_log(a, p, tag, log, initial)
    if lock is None or tag not in lock['checkpoints']:
        a.need(False, tag+'/required_locked_checkpoint_entry')
        return None
    record = lock['checkpoints'][tag]
    expected_path = (a.root/'checkpoints'/f'{tag}.safetensors').resolve()
    claimed_path = Path(record['path'])
    if not claimed_path.is_absolute():
        claimed_path = a.root/claimed_path
    a.equal(str(claimed_path.resolve()), str(expected_path), tag+'/fixed_checkpoint_path')
    a.file(claimed_path, record['sha256'], tag+'/locked_checkpoint')
    if log is not None:
        a.equal(log['checkpoint_sha256'], record['sha256'], tag+'/training_log_checkpoint_hash')
    initial_path = a.root/'checkpoints'/f'initial_s{seed}.safetensors'
    if initial is None or a.consume(claimed_path) is None or a.consume(initial_path) is None:
        return None
    result = scan_final(a, initial_path, claimed_path, tag, arm)
    a.equal(record['state_hash'], result['state_hash'], tag+'/locked_reconstructed_state_hash')
    a.equal(result['component_hashes']['context_encoder'], initial['component_hashes']['context_encoder'], tag+'/reconstructed_frozen_context_hash')
    if log is not None:
        a.equal(log['final_state_hash'], result['state_hash'], tag+'/logged_reconstructed_final_state_hash')
        cross_same = result['component_hashes']['cross'] == initial['component_hashes']['cross']
        aux_same = result['component_hashes']['membership'] == initial['component_hashes']['membership']
        a.equal(log['cross_unchanged'], cross_same, tag+'/cross_change_log_matches_bytes')
        a.equal(log['auxiliary_head_unchanged'], aux_same, tag+'/membership_change_log_matches_bytes')
    return result


def verify_chronology(a, execution, lock, evaluation, events):
    if lock is not None:
        a.equal(set(lock['checkpoints']), set(TAGS), 'lock/all_nine_fixed_final_checkpoints')
        a.file(a.root/'results/execution_manifest.json', lock['execution_manifest_sha256'], 'lock/execution_link')
    if lock is not None and evaluation is not None:
        a.need(lock['locked_before_test_epoch'] < evaluation['epoch'], 'chronology/final_lock_before_heldout_evaluation')
        a.file(a.root/'results/final_checkpoint_manifest.json', evaluation['final_manifest_sha256'], 'evaluation/final_lock_link')
    if events is None:
        return
    a.need(all(isinstance(entry.get('epoch'), (int, float)) and math.isfinite(entry['epoch']) for entry in events), 'events/finite_recorded_epochs')
    starts, ends = {}, {}
    for tag in TAGS:
        starts[tag] = [entry for entry in events if entry['event'] == 'training_start' and entry.get('tag') == tag]
        ends[tag] = [entry for entry in events if entry['event'] == 'training_complete' and entry.get('tag') == tag]
        progress = [entry for entry in events if entry['event'] == 'training_progress' and entry.get('tag') == tag]
        a.equal(len(starts[tag]), 1, tag+'/single_training_start_event')
        a.equal(len(ends[tag]), 1, tag+'/single_training_complete_event')
        a.equal([entry['step'] for entry in progress], [100, 200, 300, 400], tag+'/all_fixed_training_progress_events')
        if len(starts[tag]) == len(ends[tag]) == 1:
            start, end = starts[tag][0]['epoch'], ends[tag][0]['epoch']
            a.need(start < end, tag+'/training_start_before_finish')
            if execution is not None:
                a.need(execution['created_epoch'] <= start, tag+'/execution_manifest_precedes_training')
            if lock is not None:
                a.need(end < lock['locked_before_test_epoch'], tag+'/completed_before_final_lock')
            a.need(all(start <= entry['epoch'] <= end for entry in progress), tag+'/DEV_monitoring_inside_training')
    training_events = [entry for entry in events if entry['event'] in ('training_start', 'training_complete', 'training_progress')]
    a.need(all(entry.get('tag') in TAGS for entry in training_events), 'events/no_extra_training_runs')
    completed = [entry for entry in events if entry['event'] == 'all_training_complete']
    a.equal(len(completed), 1, 'events/single_all_training_complete')
    if len(completed) == 1:
        a.equal(completed[0]['checkpoints'], 9, 'events/all_nine_training_runs_complete')
        if lock is not None:
            a.need(lock['locked_before_test_epoch'] <= completed[0]['epoch'], 'chronology/lock_before_all_training_complete_event')
        if evaluation is not None:
            a.need(completed[0]['epoch'] < evaluation['epoch'], 'chronology/all_training_complete_before_evaluation')
    for entry in events:
        if entry['event'] == 'evaluation_start':
            a.need(entry.get('tag') in TAGS, 'events/known_evaluation_model', entry.get('tag'))
            if evaluation is not None:
                a.need(entry['epoch'] >= evaluation['epoch'], 'chronology/global_evaluation_manifest_precedes_model_evaluation', entry.get('tag'))
            if lock is not None:
                a.need(entry['epoch'] > lock['locked_before_test_epoch'], 'chronology/every_evaluation_starts_after_lock', entry.get('tag'))


def verify_preflight(a):
    """Audit existing saved GPU observations without claiming an independent rerun."""
    path = a.root/'results/preflight.json'
    if not path.is_file():
        a.derived['preflight'] = {'present': False, 'required_by_enclosing_audit': True}
        return
    record = a.read(path)
    if record is None:
        return
    a.equal(record['status'], 'PASS', 'preflight/recorded_status')
    a.equal(record['main_rows'], 16, 'preflight/main_rows')
    a.equal(record['aux_rows'], 16, 'preflight/aux_rows')
    for field in ('finite_gradients', 'context_no_grad', 'context_eval', 'weights_unchanged',
                  'gate0_context_invariance_exact'):
        a.equal(record[field], True, 'preflight/recorded_'+field)
    a.need(isinstance(record['seconds'], (int, float)) and math.isfinite(record['seconds']) and record['seconds'] > 0,
           'preflight/finite_duration')
    a.need(0 < record['peak_allocated_bytes'] <= record['peak_reserved_bytes'], 'preflight/recorded_memory_bounds')
    a.derived['preflight'] = {'present': True, 'gpu_observations_audited': True,
                              'independently_rerun': False, 'chronology_owned_by_enclosing_audit': True}


def audit_training(root=None):
    """Return a JSON-serializable independent audit; never creates result files."""
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent
    a = TrainingAudit(root)
    p = a.read(root/'protocol.json')
    a.read(root/'causal_protocol.json')
    prepared = a.read(root/'data/prepared_manifest.json')
    execution = a.read(root/'results/execution_manifest.json')
    lock = a.read(root/'results/final_checkpoint_manifest.json')
    evaluation = a.read(root/'results/evaluation_start.json')
    events = a.read(root/'results/events.jsonl', jsonl=True)
    a.section('preflight', lambda: verify_preflight(a))
    # Inventory every run even when another required input is absent.
    for seed in SEEDS:
        for relative in (f'checkpoints/initial_s{seed}.safetensors', f'results/initial_s{seed}.json', f'schedules/seed_{seed}.json'):
            a.consume(root/relative)
    for tag in TAGS:
        a.consume(root/'results/training'/f'{tag}.json')
        a.consume(root/'checkpoints'/f'{tag}.safetensors')
    if p is not None and not a.need(isinstance(p, dict) and isinstance(p.get('pretrained_path'), str),
                                    'protocol/required_pretrained_path'):
        p = None
    if p is not None:
        foundation = Path(p['pretrained_path'])
        config = a.read(foundation/'config.json')
        a.consume(foundation/'model.safetensors')
        if config is not None:
            for name, value in {'dim': 768, 'hidden_dim': 3072, 'n_heads': 12, 'n_layers': 6,
                                'vocab_size': 30522, 'max_position_embeddings': 512}.items():
                a.equal(config.get(name), value, 'foundation/fixed_configuration/'+name)
        if prepared is not None:
            a.section('preparation', lambda: verify_preparation(a, p, prepared, execution))
        initial_states = {}
        for seed in SEEDS:
            initial_states[seed] = a.section(f'initial_s{seed}', lambda seed=seed: verify_initial(a, p, seed))
        available = [value for value in initial_states.values() if value is not None]
        if len(available) == 3:
            a.equal(len({value['state_hash'] for value in available}), 3, 'initialization/distinct_states_across_seeds')
            for component in ('response_encoder', 'context_encoder'):
                a.equal(len({value['component_hashes'][component] for value in available}), 1, 'initialization/shared_foundation_across_seeds/'+component)
            for component in ('cross', 'pre_classifier', 'classifier', 'membership'):
                a.equal(len({value['component_hashes'][component] for value in available}), 3, 'initialization/seeded_new_parameters/'+component)
        final_states = {}
        for seed in SEEDS:
            for arm in ARMS:
                tag = f'{arm}_s{seed}'
                result = a.section(tag, lambda tag=tag, seed=seed: verify_run(a, p, tag, lock, initial_states[seed]))
                if result is not None:
                    final_states[tag] = result
        a.derived['initial_states'] = {str(seed): value for seed, value in initial_states.items() if value is not None}
        a.derived['final_states'] = final_states
        a.derived['model_state_hashes'] = {tag: value['state_hash'] for tag, value in final_states.items()}
        a.need(set(final_states) == set(TAGS), 'training/all_nine_final_tensor_audits_complete')
    a.section('chronology', lambda: verify_chronology(a, execution, lock, evaluation, events))
    a.derived['expected_runs'] = list(TAGS)
    a.derived['expected_steps_per_run'] = 400
    return a.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, help='Optional explicit JSON destination; otherwise print the report.')
    args = parser.parse_args()
    result = audit_training(args.root)
    if args.output is None:
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(json.dumps({'status': result['status'], 'checks': result['checks'], 'failed': result['failed_checks'],
                          'missing': len(result['missing_inputs']), 'path': str(args.output.resolve())}, ensure_ascii=True))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
