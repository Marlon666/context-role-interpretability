"""Independent TRAIN/VAL-only audit of learning-diagnostic training artifacts.

API: audit_training(root=None) -> JSON-serializable dict, with no file writes.
This module never imports the diagnostic runner, fusion engine, or any model.
All tensor checks use safetensors' NumPy reader. Source checkpoint files and
the source runs' training logs are allowed; old aggregate evidence and TEST
files are deliberately outside the file-access allowlist.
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
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from safetensors import safe_open

SEEDS = (17, 29, 43)
COMPONENTS = ('response_encoder', 'context_encoder', 'cross', 'pre_classifier', 'classifier', 'membership')
MEM_STEPS = (0, 100, 250, 500, 1000)
MLP_STEPS = (0, 400, 1000, 2000)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [clean(item) for item in value]
    return value


class Audit:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.source = self.root.parent/'research_context_fusion'
        self.allowed = {str((self.source/'engine.py').resolve())}
        for seed in SEEDS:
            tag = f'context_CE_plus_correspondence_s{seed}'
            self.allowed.add(str((self.source/'checkpoints'/f'{tag}.safetensors').resolve()))
            self.allowed.add(str((self.source/'results/training'/f'{tag}.json').resolve()))
        self.checks, self.failed = 0, 0
        self.failures, self.missing, self.blocked_paths = [], [], []
        self.hashes, self.derived = {}, {}

    def need(self, condition, key, detail=None):
        self.checks += 1
        if not condition:
            self.failed += 1
            if len(self.failures) < 250:
                self.failures.append({'check': key, 'detail': clean(detail)})
        return bool(condition)

    def equal(self, actual, expected, key):
        good = actual == expected and (not isinstance(expected, bool) or isinstance(actual, bool))
        return self.need(good, key, {'actual': actual, 'expected': expected})

    def configure(self, protocol):
        self.equal(str(Path(protocol['source_root']).resolve()), str(self.source.resolve()), 'protocol/source_root')
        data_root = Path(protocol['data_root'])
        for split in ('train', 'val'):
            for kind in ('natural', 'quartets'):
                self.allowed.add(str((data_root/f'{kind}_{split}.jsonl').resolve()))
        for name in ('model.safetensors', 'config.json'):
            self.allowed.add(str((Path(protocol['pretrained_path'])/name).resolve()))

    def permitted(self, path):
        path = Path(path).resolve()
        # Reject before opening or hashing. Match path-component words, not prose.
        has_test_component = any('test' in re.split(r'[^a-z0-9]+', part.lower()) for part in path.parts)
        inside_new_root = path.is_relative_to(self.root)
        good = not has_test_component and (inside_new_root or str(path) in self.allowed)
        if not good:
            if str(path) not in self.blocked_paths:
                self.blocked_paths.append(str(path))
                self.need(False, 'forbidden_or_unlisted_path_not_opened', str(path))
        return good

    def consume(self, path):
        path = Path(path).resolve()
        if not self.permitted(path):
            return None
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
        self.need(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None, key+'/sha256_format')
        self.equal(self.consume(path), expected, key+'/sha256')

    def read(self, path):
        if self.consume(path) is None:
            return None
        try:
            return json.loads(Path(path).read_text(encoding='utf-8'))
        except Exception as error:
            self.need(False, 'JSON_parse_failed', {'path': str(path), 'error': f'{type(error).__name__}: {error}'})
            return None

    def section(self, name, function):
        try:
            return function()
        except Exception as error:
            self.need(False, name+'/audit_exception', f'{type(error).__name__}: {error}')
            return None

    def finish(self):
        for path, expected in self.hashes.items():
            self.section('immutability/'+Path(path).name,
                         lambda path=path, expected=expected:
                         self.need(self.permitted(path) and Path(path).is_file() and sha256(path) == expected,
                                   'input_unchanged_during_audit', path))
        return {
            'status': 'PASS' if self.checks and not self.failed and not self.missing else 'FAIL',
            'scope': 'TRAIN/VAL learning diagnostic training/checkpoint audit: frozen manifest links, '
                     'source model states, 1000 memorization and 2000 MLP step records, scheduled batch '
                     'exposures, all fixed curve steps, NumPy tensor/state-hash reconstruction, frozen '
                     'context and empathy classifier bytes, actual trainable-component changes, and '
                     'four saved MLP states. Does not verify output metrics, feature pooling or optimization by replay.',
            'checks': self.checks, 'failed_checks': self.failed, 'failures': self.failures,
            'failure_details_truncated': self.failed > len(self.failures),
            'missing_inputs': self.missing, 'blocked_paths_not_opened': self.blocked_paths,
            'input_sha256': self.hashes, 'derived': self.derived,
            'verifier_sha256': sha256(__file__), 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'runtime': {'device': 'CPU', 'torch_imported_by_verifier': False, 'model_loaded': False,
                        'experiment_modules_imported': False, 'tensor_reader': 'safetensors numpy',
                        'allowed_dataset_splits': ['train', 'val']},
            'limitations': [
                'The saved loss/gradient records and endpoint tensors are checked; optimizer steps and intermediate gradients are not independently replayed.',
                'Per-step learning rates and optimizer states are not saved by this runner. Their actual execution cannot be independently reconstructed from step counts and source code alone.',
                'Endpoint byte identity verifies preserved context/classifier checkpoints, not that a parameter could never have changed and been restored in between.',
                'The final empathy classifier is unchanged during memorization; its outputs can still change because response encoder and shared preclassifier parameters update.',
                'A positive finite training loss is checked for numerical validity. Loss logs alone do not establish memorization, generalization, context utility or any scientific success indicator.',
                'The enclosing verifier owns subset identity, exact schedule RNG reconstruction, TRAIN-only feature scaling, prediction/metric reconstruction, pooling fixtures and diagnostic indicators.',
            ],
        }


def encoder_schema():
    shapes = {'embeddings.word_embeddings.weight': (30522, 768), 'embeddings.position_embeddings.weight': (512, 768),
              'embeddings.LayerNorm.weight': (768,), 'embeddings.LayerNorm.bias': (768,)}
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
            shapes[f'transformer.layer.{layer}.{module}.weight'] = weight
            shapes[f'transformer.layer.{layer}.{module}.bias'] = bias
    return shapes


def fusion_schema():
    result = {}
    for name in ('response_encoder', 'context_encoder'):
        result.update({name+'.'+key: shape for key, shape in encoder_schema().items()})
    result.update({f'cross.{part}.weight': (768, 768) for part in ('q', 'k', 'v', 'o')})
    for name, shape in (('pre_classifier', (768, 768)), ('classifier', (2, 768)), ('membership', (2, 768))):
        result[name+'.weight'], result[name+'.bias'] = shape, (shape[0],)
    return result


def mlp_schema():
    return {'hidden.weight': (256, 3072), 'hidden.bias': (256,),
            'output.weight': (2, 256), 'output.bias': (2,)}


def hash_tensor(hasher, name, value):
    if value.dtype != np.dtype('float32'):
        raise ValueError(f'{name}: expected FP32 master tensor, got {value.dtype}')
    hasher.update(f'{name}:torch.float32:{tuple(value.shape)}'.encode())
    hasher.update(memoryview(np.ascontiguousarray(value)).cast('B'))


def same_bytes(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and bool(np.array_equal(left.view(np.uint8), right.view(np.uint8)))


def squared_change(left, right):
    left, right = left.reshape(-1), right.reshape(-1)
    total = 0.
    for start in range(0, left.size, 262144):
        delta = left[start:start+262144].astype(np.float64)-right[start:start+262144]
        total += float(np.sum(delta*delta, dtype=np.float64))
    return total


def scan_state(a, path, schema, tag, foundation=False):
    if a.consume(path) is None:
        return None
    state = hashlib.sha256()
    components = {name: hashlib.sha256() for name in COMPONENTS} if len(schema) == 210 else {}
    with safe_open(str(path), framework='numpy') as tensors:
        expected = {'distilbert.'+name for name in schema} if foundation else set(schema)
        a.need(expected <= set(tensors.keys()) if foundation else expected == set(tensors.keys()), tag+'/complete_parameter_schema')
        for name, shape in schema.items():
            value = tensors.get_tensor('distilbert.'+name if foundation else name)
            a.equal(tuple(value.shape), shape, tag+'/shape/'+name)
            a.equal(str(value.dtype), 'float32', tag+'/dtype/'+name)
            a.need(bool(np.isfinite(value).all()), tag+'/finite/'+name)
            hash_tensor(state, name, value)
            if components:
                component, relative = name.split('.', 1)
                hash_tensor(components[component], relative, value)
            del value
    return {'state_hash': state.hexdigest(), 'component_hashes': {name: h.hexdigest() for name, h in components.items()}}


def compare_states(a, initial, final, schema, tag, frozen):
    if a.consume(initial) is None or a.consume(final) is None:
        return None
    changed = {}
    delta_squared = {}
    names_changed = []
    with safe_open(str(initial), framework='numpy') as before, safe_open(str(final), framework='numpy') as after:
        a.equal(set(before.keys()), set(schema), tag+'/initial_schema')
        a.equal(set(after.keys()), set(schema), tag+'/final_schema')
        for name, shape in schema.items():
            left, right = before.get_tensor(name), after.get_tensor(name)
            a.equal(tuple(left.shape), shape, tag+'/initial_shape/'+name)
            a.equal(tuple(right.shape), shape, tag+'/final_shape/'+name)
            component = name.split('.', 1)[0]
            equal = same_bytes(left, right)
            if component in frozen:
                a.need(equal, tag+'/frozen_parameter_bitwise/'+name)
            if not equal:
                names_changed.append(name)
                changed[component] = changed.get(component, 0)+1
                delta_squared[component] = delta_squared.get(component, 0.)+squared_change(left, right)
            del left, right
    if len(schema) == 210:
        for component in ('response_encoder', 'cross', 'pre_classifier', 'membership'):
            a.need(changed.get(component, 0) > 0, tag+'/actual_component_update/'+component)
        for name in ('cross.q.weight', 'cross.k.weight', 'cross.v.weight', 'cross.o.weight',
                     'pre_classifier.weight', 'pre_classifier.bias', 'membership.weight', 'membership.bias'):
            a.need(name in names_changed, tag+'/actual_tensor_update/'+name)
        for layer in range(6):
            a.need(any(name.startswith(f'response_encoder.transformer.layer.{layer}.') for name in names_changed), tag+f'/actual_response_layer_update/{layer}')
        a.need(any(name.startswith('response_encoder.embeddings.') for name in names_changed), tag+'/actual_response_embedding_update')
    else:
        for name in schema:
            a.need(name in names_changed, tag+'/actual_MLP_tensor_update/'+name)
    return {'changed_tensor_counts': changed, 'component_change_l2': {name: math.sqrt(value) for name, value in delta_squared.items()},
            'frozen_components_bitwise': list(frozen)}


def verify_manifest(a, p, manifest):
    a.equal(p['allowed_splits'], ['train', 'val'], 'protocol/TRAIN_VAL_only')
    a.equal(manifest['schema'], 'learning-adequacy-manifest-v1', 'manifest/schema')
    a.equal(manifest['allowed_data_splits'], ['train', 'val'], 'manifest/TRAIN_VAL_only')
    a.equal(manifest['test_data_opened'], False, 'manifest/recorded_no_TEST_data')
    expected_sources = {str((a.root/'protocol.json').resolve()), str((a.root/'diagnostic_runner.py').resolve()), str((a.source/'engine.py').resolve())}
    sources = {str(Path(path).resolve()): value for path, value in manifest['source_hashes'].items()}
    a.equal(set(sources), expected_sources, 'manifest/exact_frozen_sources')
    expected_inputs = set(a.allowed)-{str((a.source/'engine.py').resolve()), str((Path(p['pretrained_path'])/'config.json').resolve())}
    inputs = {str(Path(path).resolve()): value for path, value in manifest['input_hashes'].items()}
    a.equal(set(inputs), expected_inputs, 'manifest/exact_TRAIN_VAL_and_checkpoint_inputs')
    expected_outputs = {str((a.root/'data'/name).resolve()) for name in
                        ('train_encoded.npz', 'val_encoded.npz', 'memorization_subset.json',
                         'memorization_schedule.json', 'frozen_mlp_schedule.json')}
    outputs = {str(Path(path).resolve()): value for path, value in manifest['output_hashes'].items()}
    a.equal(set(outputs), expected_outputs, 'manifest/exact_prepared_outputs')
    for group, hashes in (('source', sources), ('input', inputs), ('output', outputs)):
        for path, expected in hashes.items():
            a.file(path, expected, 'manifest/'+group+'/'+Path(path).name)
    memory = p['diagnostic_2_memorization']
    mlp = p['diagnostic_3_frozen_pair_features']
    for key, value in {'seed': 17, 'n_quartets': 64, 'n_cells': 256, 'steps': 1000, 'batch_quartets': 4,
                       'batch_cells': 16, 'policy_counts_per_step': {'random': 2, 'hard': 2},
                       'encoder_learning_rate': 2e-5, 'new_parameters_learning_rate': 1e-3,
                       'weight_decay': .01, 'warmup_steps': 100, 'gradient_clip_norm': 1.,
                       'eval_subset_steps': list(MEM_STEPS), 'eval_dev_steps': [0, 1000]}.items():
        a.equal(memory[key], value, 'protocol/fixed_memorization/'+key)
    for key, value in {'seed': 17, 'steps': 2000, 'batch_quartets': 32, 'batch_cells': 128,
                       'policy_counts_per_step': {'random': 16, 'hard': 16}, 'learning_rate': .001,
                       'weight_decay': .01, 'gradient_clip_norm': 1., 'eval_steps': list(MLP_STEPS)}.items():
        a.equal(mlp[key], value, 'protocol/fixed_MLP/'+key)


def verify_log_and_schedule(a, summary, progress, schedule, tag, steps, batch_quartets, population, curve_steps):
    a.equal(summary['steps'], steps, tag+'/fixed_final_step')
    a.equal([entry['step'] for entry in summary['training']], list(range(1, steps+1)), tag+'/every_training_step_recorded')
    a.equal([entry['step'] for entry in summary['curve']], list(curve_steps), tag+'/every_fixed_curve_point')
    if progress is not None:
        a.need(progress['training'] == summary['training'], tag+'/progress_final_log_exact')
        a.need(progress['curve'] == summary['curve'], tag+'/progress_final_curve_exact')
    losses, norms = [], []
    for entry in summary['training']:
        step = entry['step']
        loss, norm = entry['row_ce'], entry['gradient_norm_before_clip']
        a.need(isinstance(loss, (int, float)) and not isinstance(loss, bool) and math.isfinite(loss) and loss > 0,
               tag+f'/step{step}/positive_finite_row_CE')
        a.need(isinstance(norm, (int, float)) and not isinstance(norm, bool) and math.isfinite(norm) and norm >= 0,
               tag+f'/step{step}/finite_gradient_norm')
        losses.append(loss)
        norms.append(norm)
    a.need(any(norm > 0 for norm in norms), tag+'/nonzero_recorded_training_gradient')
    if schedule is not None:
        a.equal([entry['step'] for entry in schedule], list(range(1, steps+1)), tag+'/every_scheduled_step')
        for entry in schedule:
            step = entry['step']
            quartets, cells = entry['quartet_indices'], entry['cell_indices']
            a.equal(len(quartets), batch_quartets, tag+f'/step{step}/scheduled_quartet_batch')
            a.equal(len(cells), batch_quartets*4, tag+f'/step{step}/scheduled_cell_batch')
            a.need(all(isinstance(index, int) and 0 <= index < population for index in quartets), tag+f'/step{step}/scheduled_population_bounds')
            a.equal(cells, [4*index+cell for index in quartets for cell in range(4)], tag+f'/step{step}/scheduled_complete_quartets')
        a.equal([entry['step'] for entry in summary['training']], [entry['step'] for entry in schedule], tag+'/logged_vs_scheduled_steps')
    if all(math.isfinite(value) for value in losses+norms):
        a.derived.setdefault('training_logs', {})[tag] = {
            'steps': len(losses), 'loss_min': min(losses), 'loss_max': max(losses),
            'mean_first100_loss': float(np.mean(losses[:100])), 'mean_last100_loss': float(np.mean(losses[-100:])),
            'gradient_norm_max': max(norms), 'optimizer_replayed': False, 'per_step_learning_rates_available': False}


def verify_source(a, seed, existing):
    tag = f'context_CE_plus_correspondence_s{seed}'
    path = a.source/'checkpoints'/f'{tag}.safetensors'
    history = a.read(a.source/'results/training'/f'{tag}.json')
    state = scan_state(a, path, fusion_schema(), 'source/'+tag)
    if history is not None:
        a.equal(history['complete'], True, 'source/'+tag+'/training_complete')
        a.equal(history['steps'], 400, 'source/'+tag+'/fixed_step400')
        a.equal(history['seed'], seed, 'source/'+tag+'/fixed_seed')
        a.equal(history['arm'], 'context_CE_plus_correspondence', 'source/'+tag+'/fixed_arm')
        a.equal(history['selected_on_test'], False, 'source/'+tag+'/recorded_no_test_selection')
        a.file(path, history['checkpoint_sha256'], 'source/'+tag+'/training_checkpoint_link')
        if state is not None:
            a.equal(history['final_state_hash'], state['state_hash'], 'source/'+tag+'/actual_final_state_hash')
    if existing is not None and state is not None:
        a.equal(existing[str(seed)]['evaluation_state_hash'], state['state_hash'], 'existing/'+tag+'/evaluated_actual_source_state')
    return state


def verify_memorization(a, summary, progress, schedule, source_state):
    verify_log_and_schedule(a, summary, progress, schedule, 'memorization', 1000, 4, 64, MEM_STEPS)
    a.equal(summary['auxiliary_cell_exposures'], 16000, 'memorization/fixed_cell_exposures')
    a.equal(summary['empathy_classifier_unchanged'], True, 'memorization/recorded_classifier_preservation')
    a.equal(summary['shared_encoder_and_preclassifier_can_drift'], True, 'memorization/disclosed_upstream_drift')
    a.equal(set(summary['dev_initial']), {'val'}, 'memorization/initial_eval_VAL_only')
    a.equal(set(summary['dev_final']), {'val'}, 'memorization/final_eval_VAL_only')
    path = a.root/'checkpoints/memorization_s17_step1000.safetensors'
    a.file(path, summary['checkpoint_sha256'], 'memorization/fixed_final_checkpoint')
    final_state = scan_state(a, path, fusion_schema(), 'memorization/final')
    if final_state is not None:
        a.equal(summary['final_state_hash'], final_state['state_hash'], 'memorization/reconstructed_final_state_hash')
    if source_state is not None:
        a.equal(summary['initial_state_hash'], source_state['state_hash'], 'memorization/starts_at_original_aux17')
        a.equal(summary['context_encoder_hash'], source_state['component_hashes']['context_encoder'], 'memorization/recorded_frozen_context')
        if final_state is not None:
            for component in ('context_encoder', 'classifier'):
                a.equal(final_state['component_hashes'][component], source_state['component_hashes'][component], 'memorization/frozen_component_hash/'+component)
            changes = compare_states(a, a.source/'checkpoints/context_CE_plus_correspondence_s17.safetensors', path,
                                     fusion_schema(), 'memorization', ('context_encoder', 'classifier'))
            final_state['changes'] = changes
    a.derived['memorization'] = final_state


def verify_mlp(a, summary, progress, schedule, foundation_state):
    verify_log_and_schedule(a, summary, progress, schedule, 'frozen_mlp', 2000, 32, 1990, MLP_STEPS)
    a.equal(summary['auxiliary_quartet_exposures'], 64000, 'MLP/fixed_quartet_exposures')
    a.equal(summary['auxiliary_cell_exposures'], 256000, 'MLP/fixed_cell_exposures')
    if foundation_state is not None:
        a.equal(summary['foundation_state_hash_unchanged'], foundation_state['state_hash'], 'MLP/actual_foundation_encoder_state')
    states = {}
    for entry in summary['curve']:
        step = entry['step']
        a.equal(set(entry['splits']), {'train', 'val'}, f'MLP/step{step}/TRAIN_VAL_only')
        if step not in MLP_STEPS:
            continue
        path = a.root/'checkpoints'/f'frozen_mlp_s17_step{step:04d}.safetensors'
        a.file(path, entry['checkpoint_sha256'], f'MLP/step{step}/curve_checkpoint_link')
        states[str(step)] = scan_state(a, path, mlp_schema(), f'MLP/step{step}')
    if states.get('0') is not None:
        a.equal(summary['initial_mlp_state_hash'], states['0']['state_hash'], 'MLP/reconstructed_initial_state_hash')
    if states.get('2000') is not None:
        a.equal(summary['final_mlp_state_hash'], states['2000']['state_hash'], 'MLP/reconstructed_final_state_hash')
        a.file(a.root/'checkpoints/frozen_mlp_s17_step2000.safetensors', summary['checkpoint_sha256'], 'MLP/fixed_final_checkpoint')
    if states.get('0') is not None and states.get('2000') is not None:
        changes = compare_states(a, a.root/'checkpoints/frozen_mlp_s17_step0000.safetensors',
                                 a.root/'checkpoints/frozen_mlp_s17_step2000.safetensors', mlp_schema(), 'MLP/initial_to_final', ())
        a.derived['MLP_changes'] = changes
    a.derived['MLP_states'] = states


def audit_training(root=None):
    """Audit only permitted training evidence; return FAIL on any missing input."""
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent
    a = Audit(root)
    p = a.read(root/'protocol.json')
    configured = a.section('access_configuration', lambda: a.configure(p)) if isinstance(p, dict) else None
    manifest = a.read(root/'data/manifest.json')
    existing = a.read(root/'results/existing_summary.json')
    memory = a.read(root/'results/memorization_summary.json')
    memory_progress = a.read(root/'results/memorization_progress.json')
    mlp = a.read(root/'results/frozen_mlp_summary.json')
    mlp_progress = a.read(root/'results/frozen_mlp_progress.json')
    memory_schedule = a.read(root/'data/memorization_schedule.json')
    mlp_schedule = a.read(root/'data/frozen_mlp_schedule.json')
    for step in MLP_STEPS:
        a.consume(root/'checkpoints'/f'frozen_mlp_s17_step{step:04d}.safetensors')
    a.consume(root/'checkpoints/memorization_s17_step1000.safetensors')
    if p is not None and manifest is not None:
        a.section('manifest', lambda: verify_manifest(a, p, manifest))
    sources = {}
    for seed in SEEDS:
        sources[seed] = a.section(f'source{seed}', lambda seed=seed: verify_source(a, seed, existing))
    if existing is not None:
        a.equal(set(existing), {'17', '29', '43'}, 'existing/all_three_fixed_source_models')
    foundation = None
    if isinstance(p, dict) and isinstance(p.get('pretrained_path'), str):
        foundation = a.section('foundation', lambda: scan_state(a, Path(p['pretrained_path'])/'model.safetensors',
                                                               encoder_schema(), 'foundation', foundation=True))
    if memory is not None:
        a.section('memorization', lambda: verify_memorization(a, memory, memory_progress, memory_schedule, sources[17]))
    if mlp is not None:
        a.section('MLP', lambda: verify_mlp(a, mlp, mlp_progress, mlp_schedule, foundation))
    a.derived['source_states'] = {str(seed): state for seed, state in sources.items() if state is not None}
    a.derived['foundation_state'] = foundation
    a.derived['no_TEST_or_old_aggregate_reads'] = True
    return a.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, help='Explicit optional report destination; default prints only.')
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
