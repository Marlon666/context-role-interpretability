"""Independent selection/checkpoint binding audit; no neural execution or raw re-audit."""
from datetime import datetime, timezone
import hashlib, json, traceback
from pathlib import Path
import numpy as np
from safetensors import safe_open
from verify_causal import Audit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/repeated'
ARMS = ('full', 'frozen_encoder', 'roleblind')
SEEDS = (17, 29, 43)
THRESHOLDS = (-3, -2, -1, 0, 1, 2, 3)


def actual_state(a, path):
    # Ordered tensor list independently transcribed from the native architecture,
    # rather than importing the author's checkpoint/state-hash implementation.
    order = ['embeddings.word_embeddings.weight', 'embeddings.position_embeddings.weight',
             'embeddings.LayerNorm.weight', 'embeddings.LayerNorm.bias']
    for layer in range(6):
        for module in ('attention.q_lin', 'attention.k_lin', 'attention.v_lin', 'attention.out_lin',
                       'sa_layer_norm', 'ffn.lin1', 'ffn.lin2', 'output_layer_norm'):
            order += [f'transformer.layer.{layer}.{module}.{suffix}' for suffix in ('weight', 'bias')]
    order = ['encoder.' + name for name in order] + ['span_head.weight', 'span_head.bias']
    total = hashlib.sha256()
    components = {name: hashlib.sha256() for name in ('encoder', 'span_head')}
    with safe_open(str(path), framework='numpy') as f:
        a.equal(set(f.keys()), set(order), 'selected checkpoint complete tensor schema')
        for name in order:
            value = f.get_tensor(name)
            a.check(value.dtype == np.float32 and np.isfinite(value).all(), 'selected finite FP32 tensor/' + name)
            component, relative = name.split('.', 1)
            total.update(f'{name}:torch.float32:{tuple(value.shape)}'.encode())
            total.update(value.tobytes())
            components[component].update(f'{relative}:torch.float32:{tuple(value.shape)}'.encode())
            components[component].update(value.tobytes())
    return dict(state_hash=total.hexdigest(), encoder_state_hash=components['encoder'].hexdigest(),
                head_state_hash=components['span_head'].hexdigest())


def metrics(a, primary, label):
    c, p, g = (primary[k] for k in ('correct', 'predicted', 'gold'))
    a.check(0 <= c <= min(p, g) and g == 2188, label + '/valid complete-DEV counts')
    a.near(primary['precision'], c / p if p else 0., label + '/precision from counts')
    a.near(primary['recall'], c / g if g else 0., label + '/recall from counts')
    f1 = 2 * c / (p + g) if p + g else 0.
    a.near(primary['f1'], f1, label + '/F1 from counts')
    return f1


def main():
    a = Audit()
    try:
        a.file(__file__)
        a.file(ROOT / 'check_repeated_results.py')
        a.file(ROOT / 'check_pilot_results.py')
        prep = a.read(OUT / 'preparation_manifest.json')
        protocol = a.read(ROOT / 'repetition_protocol.json')
        for name, digest in prep['sources'].items():
            a.file(ROOT / name, digest)
        for name, digest in prep['protected_pilot_hashes'].items():
            a.file(name, digest)
        locked = a.read(OUT / 'selected_checkpoint_manifest.json')
        a.equal(locked['status'], 'ALL9_DEV_SELECTIONS_LOCKED_BEFORE_TEST', 'lock status')
        a.equal(locked['test_neural_inference'], False, 'lock uses no TEST neural selection')
        a.file(OUT / 'preparation_manifest.json', locked['repetition_preparation_sha256'])
        a.equal(set(locked['selected']), {f'{arm}_s{seed}' for arm in ARMS for seed in SEEDS}, 'exact nine arm/seed identities')
        a.equal(protocol['reporting_seeds'], list(SEEDS), 'fixed reporting seeds')
        a.equal(protocol['arms'], list(ARMS), 'fixed arms')
        a.equal(protocol['threshold_grid'], list(THRESHOLDS), 'fixed thresholds')
        expected_sources = set()
        selections = {}
        for seed in SEEDS:
            directory = ROOT / 'results' if seed == 17 else OUT / f'seed_{seed}'
            source = directory / 'summary.json'
            expected_sources.add(str(source.resolve()))
            summary = a.read(source)
            a.file(source, locked['source_summary_hashes'][str(source.resolve())])
            a.equal(summary['test_neural_inference'], False, 'source selection has no TEST forward')
            a.equal(set(summary['selected']), set(ARMS), 'source includes every arm')
            execution = a.read(directory / 'execution_manifest.json')
            a.check(execution['created_epoch'] < locked['created_epoch'], 'training starts before lock')
            if seed != 17:
                a.check(prep['created_epoch'] < execution['created_epoch'] < summary['completed_epoch'] < locked['created_epoch'], 'repetition execution-completion-lock chronology')
                a.file(OUT / 'preparation_manifest.json', execution['preparation_manifest_sha256'])
            for arm in ARMS:
                tag = f'{arm}_s{seed}'
                training_path = directory / 'training' / f'{tag}.json'
                training = a.read(training_path)
                a.file(training_path, summary['training_records'][arm]['training_log_sha256'])
                a.equal(training['seed'], seed, tag + '/training seed')
                a.equal(training['arm'], arm, tag + '/training arm')
                a.equal(training['complete'], True, tag + '/training complete')
                a.equal(training['steps'], 5148, tag + '/fixed updates')
                a.equal(training['epochs'], 3, tag + '/fixed epochs')
                a.equal(training['selection_only_dev'], True, tag + '/selection only DEV')
                a.equal(training['test_neural_inference'], False, tag + '/training no TEST')
                curve = training['dev_curve']
                a.equal([e['epoch'] for e in curve], [1, 2, 3], tag + '/all epoch records')
                every_choice = []
                for epoch, record in enumerate(curve, 1):
                    suffix = '' if seed == 17 else '_dev'
                    evaluation = a.read(directory / 'evaluation' / f'{tag}_epoch{epoch}{suffix}.json')
                    for key, val in evaluation.items():
                        a.equal(record.get(key), val, tag + f'/epoch{epoch}/curve binds evaluation/' + key)
                    a.equal(evaluation['seed'], seed, tag + '/evaluation seed')
                    a.equal(evaluation['arm'], arm, tag + '/evaluation arm')
                    a.equal(evaluation['epoch'], epoch, tag + '/evaluation epoch')
                    a.equal(set(evaluation['threshold_grid']), set(map(str, THRESHOLDS)), tag + '/all fixed thresholds')
                    local = []
                    for threshold in THRESHOLDS:
                        primary = evaluation['threshold_grid'][str(threshold)]['primary']
                        f1 = metrics(a, primary, tag + f'/e{epoch}t{threshold}')
                        choice = (f1, epoch, threshold, primary, record['checkpoint'])
                        local.append(choice)
                        every_choice.append(choice)
                    best = min(local, key=lambda x: (-x[0], abs(x[2]), x[2]))
                    a.equal(record['threshold'], best[2], tag + '/per-epoch threshold chosen by fixed tie rule')
                    a.equal(record['metrics']['primary'], best[3], tag + '/per-epoch primary selected grid exact')
                    a.equal(record['state_before'], record['state_after'], tag + '/eval state unchanged')
                    a.equal(record['state_before'], record['checkpoint']['state_hash'], tag + '/curve checkpoint binds evaluated state')
                chosen = min(every_choice, key=lambda x: (-x[0], x[1], abs(x[2]), x[2]))
                f1, epoch, threshold, primary, cp = chosen
                a.equal(training['selected_epoch'], epoch, tag + '/training chosen epoch')
                a.equal(training['selected_threshold'], threshold, tag + '/training chosen threshold')
                selected = summary['selected'][arm]
                a.equal(selected['epoch'], epoch, tag + '/summary chosen epoch')
                a.equal(selected['threshold'], threshold, tag + '/summary chosen threshold')
                a.equal(selected['metrics']['primary'], primary, tag + '/summary selected metrics exact')
                a.equal(selected['checkpoint'], cp, tag + '/summary complete checkpoint dict binds chosen epoch')
                expected = dict(seed=seed, arm=arm, epoch=epoch, threshold=threshold, checkpoint=cp, dev_primary=primary)
                a.equal(locked['selected'][tag], expected, tag + '/locked complete selection dict binds chosen evaluation and checkpoint')
                a.file(cp['path'], cp['sha256'])
                actual = actual_state(a, cp['path'])
                for key, value in actual.items():
                    a.equal(value, cp[key], tag + '/actual selected checkpoint/' + key)
                selections[tag] = dict(epoch=epoch, threshold=threshold, f1=f1, checkpoint_sha256=cp['sha256'], actual_state=actual)
        a.equal(set(locked['source_summary_hashes']), expected_sources, 'exact three source summaries')
        a.derived['selected'] = selections
        a.derived['full_minus_roleblind_dev_f1'] = {str(s): selections[f'full_s{s}']['f1'] - selections[f'roleblind_s{s}']['f1'] for s in SEEDS}
        freeze_path = ROOT / 'results/causal_dev_selection_freeze.json'
        if freeze_path.exists():
            freeze = a.read(freeze_path)
            a.equal(freeze['status'], 'FROZEN_BEFORE_TEST_NEURAL_INFERENCE', 'freeze status if present')
            a.file(OUT / 'selected_checkpoint_manifest.json', freeze['selected_checkpoint_manifest_sha256'])
            a.check(locked['created_epoch'] <= freeze['created_epoch'], 'lock before causal freeze')
            a.derived['freeze_observed'] = True
        else:
            a.derived['freeze_observed'] = False
        a.derived['full_task_test_execution_present_at_review'] = (ROOT / 'results/confirmation_test/execution_manifest.json').exists()
    except Exception as exc:
        a.check(False, 'audit exception', dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
    for path, digest in list(a.hashes.items()):
        a.file(path, digest)
    result = dict(status='FAIL' if a.failed else 'PASS', checks=a.checks, failed_checks=a.failed,
        failures=a.failures, derived=a.derived, input_sha256=a.hashes, timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent reviewer, not runner/check_repeated_results author. Source-reviewed secondary raw checker; independently reconstructed all 9 DEV checkpoint/threshold choices from 27 complete epoch grids, recomputed F1 from counts, linked full selection checkpoint dictionaries and verified actual selected checkpoint bytes/state hashes. Did not duplicate author-side full raw decoding/PIT/parameter audit.',
        runtime=dict(device='CPU', production_modules_imported=False, transformer_forward=False, GPU_used=False, TEST_neural_outputs_read=False),
        limitations=['Threshold-grid counts are read from immutable evaluation records; the separate author-side raw audit recomputes them from logits.',
            'Actual selected checkpoint identity is independently checked, but this audit does not replay optimization or transformer inference.',
            'A valid DEV selection lock does not establish TEST performance or any interpretability claim.'])
    path = OUT / 'independent_selection_review.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: sorted(x) if isinstance(x, set) else str(x)) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks', 'failed_checks', 'failures', 'derived')}, ensure_ascii=False, default=str))
    return 1 if a.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
