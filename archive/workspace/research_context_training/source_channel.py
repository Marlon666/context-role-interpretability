"""Fixed final-layer CLS source-channel intervention; no head selection.

This module changes only the input of layer5 attention.out_lin at CLS. It
subtracts all12 heads' attention-weighted V contribution from context token
positions, preserving the original attention softmax and output-projection
bias. A position's V can already contain information from both text segments.

Importing this module loads no model and starts no GPU work. The caller owns
model construction, data split, labels, checkpoints, statistics and persistence.
"""
from __future__ import annotations
import hashlib
import math
import numpy as np
import torch


def source_masks(encoded, *, cls_token_id, sep_token_id):
    """Locate structural separators from explicit response span, not token ID.

    Literal [SEP]/[CLS] tokens inside either text remain ordinary source tokens.
    Attention must be right-padded, and response_mask must mark every response
    token (including any literal special-token spelling) in contiguous slots.
    """
    required = ('input_ids', 'attention_mask', 'response_mask')
    if any(k not in encoded for k in required):
        raise ValueError('source_channel requires input_ids, attention_mask and explicit response_mask')
    ids = torch.as_tensor(encoded['input_ids']).detach().cpu()
    attention = torch.as_tensor(encoded['attention_mask']).detach().cpu()
    response = torch.as_tensor(encoded['response_mask']).detach().cpu()
    if ids.ndim != 2 or ids.shape != attention.shape or ids.shape != response.shape:
        raise ValueError('Input, attention and response masks must be matching NxL matrices')
    if not torch.all((attention == 0) | (attention == 1)) or not torch.all((response == 0) | (response == 1)):
        raise ValueError('Masks must be binary')
    attention, response = attention.bool(), response.bool()
    context = torch.zeros_like(attention)
    special = torch.zeros_like(attention)
    metadata = []
    positions = torch.arange(ids.shape[1])
    for i in range(len(ids)):
        n = int(attention[i].sum())
        nr = int(response[i].sum())
        first_sep, final_sep = nr + 1, n - 1
        if n < 3 or first_sep >= final_sep:
            raise ValueError(f'Row{i} has invalid pair framing or empty context')
        if not torch.equal(attention[i], positions < n):
            raise ValueError(f'Row{i} must use contiguous right-padding')
        if not torch.equal(response[i], (positions >= 1) & (positions <= nr)):
            raise ValueError(f'Row{i} response_mask must specify the exact contiguous response span')
        if int(ids[i, 0]) != cls_token_id or int(ids[i, first_sep]) != sep_token_id or int(ids[i, final_sep]) != sep_token_id:
            raise ValueError(f'Row{i} structural boundary token mismatch')
        context[i, first_sep+1:final_sep] = True
        special[i, [0, first_sep, final_sep]] = True
        if not torch.equal(response[i] | context[i] | special[i], attention[i]):
            raise AssertionError('Source masks must partition all attended positions')
        metadata.append({'response_tokens': nr, 'context_tokens': final_sep-first_sep-1,
                         'first_sep_position': first_sep, 'final_sep_position': final_sep,
                         'attended_tokens': n,
                         'body_sep_tokens_preserved': int(((ids[i] == sep_token_id) & (response[i] | context[i])).sum()),
                         'mask_partition_exact': True})
    return {'response': response, 'context': context, 'special': special,
            'attention': attention, 'metadata': metadata}


def _row_random(row_id, seed, dim):
    seed_bytes = hashlib.sha256(f'source_channel|{seed}|{row_id}'.encode('utf-8')).digest()
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int.from_bytes(seed_bytes[:8], 'big') % (2**63-1))
    return torch.randn(dim, generator=generator, dtype=torch.float32)


def _actual_cls_mask(mask, expected, heads):
    """Return the actual additive SDPA mask at query CLS, checking its meaning."""
    batch, length = expected.shape
    if mask is None:
        if not bool(expected.all()):
            raise AssertionError('SDPA received no mask despite padded tokens')
        return torch.zeros((batch, heads, length), device=expected.device, dtype=torch.float32)
    if mask.ndim != 4 or mask.shape[0] != batch or mask.shape[-1] != length:
        raise AssertionError(f'Expected the actual 4D DistilBERT SDPA mask; got {tuple(mask.shape)}')
    row = mask[:, :, 0, :]
    if row.shape[1] == 1:
        row = row.expand(-1, heads, -1)
    if row.shape != (batch, heads, length):
        raise AssertionError('Unexpected head/broadcast dimensions in SDPA mask')
    if row.dtype == torch.bool:
        allowed = row
        additive = torch.zeros_like(row, dtype=torch.float32).masked_fill(~row, -torch.inf)
    else:
        row = row.float()
        allowed = row == 0
        if not torch.all((row == 0) | (row < -1e10)):
            raise AssertionError('Unexpected learned or non-binary additive attention bias')
        additive = row
    if not torch.equal(allowed, expected[:, None, :].expand(-1, heads, -1)):
        raise AssertionError('Actual SDPA CLS key mask differs from prepared attention_mask')
    return additive


@torch.inference_mode()
def run_source_channel(model, encoded, row_ids, *, cls_token_id, sep_token_id,
                       batch_size=16, random_seeds=(101, 202),
                       reconstruction_atol=2e-5, reconstruction_rtol=2e-5):
    """Return row-aligned raw predictions and diagnostic measurements.

    predictions[condition] has empathy_logits and membership_logits Nx2 NumPy
    arrays. rows lists mask positions, reconstruction errors and source norms.
    Conditions are baseline, remove_context, remove_response_normmatched,
    random_norm_{seed}, remove_add_context, restore_original, baseline_replay.

    Norm matching is in the actual 768D pre-output-projection intervention
    coordinates. No output-layer bias is part of any subtracted contribution.
    No labels enter this function. Every head in the final layer is included.
    """
    if len(model.layers) != 6:
        raise ValueError('This preregistered diagnostic is specific to six-layer DistilBERT')
    attention = model.layers[5].attention
    if attention.n_heads != 12 or attention.dim != 768:
        raise ValueError('Expected all12heads,64dimensions each')
    if len(set(row_ids)) != len(row_ids) or len(row_ids) != len(encoded['input_ids']):
        raise ValueError('row_ids must be unique and exactly aligned')
    if len(set(random_seeds)) != len(random_seeds):
        raise ValueError('Random control seeds must be distinct')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    masks = source_masks(encoded, cls_token_id=cls_token_id, sep_token_id=sep_token_id)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    methods = ['baseline', 'remove_context', 'remove_response_normmatched'] + [f'random_norm_{s}' for s in random_seeds]
    methods += ['remove_add_context', 'restore_original', 'baseline_replay']
    values = {method: {'empathy_logits': [], 'membership_logits': []} for method in methods}
    row_records = []
    technical = {'reconstruction_pass': True, 'restore_original_exact': True,
                 'baseline_replay_exact': True, 'non_cls_unchanged': True,
                 'max_reconstruction_abs_error': 0., 'max_addback_roundtrip_abs_error': 0.,
                 'max_addback_empathy_logit_error': 0., 'max_addback_membership_logit_error': 0.,
                 'response_normmatch_invalid_rows': 0}
    try:
        for start in range(0, len(row_ids), batch_size):
            end = min(start + batch_size, len(row_ids))
            batch_ids = list(row_ids[start:end])
            batch_inputs = {k: torch.as_tensor(encoded[k][start:end], device=device) for k in ('input_ids', 'attention_mask')}
            batch_masks = {k: masks[k][start:end].to(device) for k in ('response', 'context', 'special', 'attention')}
            cached = {}
            handles = []
            def attention_input(module, args, kwargs):
                if kwargs.get('head_mask') is not None or kwargs.get('output_attentions', False):
                    raise AssertionError('Source diagnostic requires normal SDPA, no head mask/fallback')
                if 'mask' in kwargs:
                    cached['actual_mask'] = kwargs['mask']
                elif len(args) >= 4:
                    cached['actual_mask'] = args[3]
                else:
                    raise AssertionError('Could not observe attention mask argument')
            handles.append(attention.register_forward_pre_hook(attention_input, with_kwargs=True))
            for name in ('q', 'k', 'v'):
                def remember(module, args, output, name=name):
                    if name in cached:
                        raise AssertionError('Projection called more than once per model pass')
                    cached[name] = output.detach()
                handles.append(getattr(attention, name+'_lin').register_forward_hook(remember))
            def remember_preproj(module, args):
                cached['preproj'] = args[0].detach().clone()
            handles.append(attention.out_lin.register_forward_pre_hook(remember_preproj))
            try:
                base = model(**batch_inputs)
            finally:
                for handle in handles:
                    handle.remove()
            b, length, dim = cached['preproj'].shape
            shape = lambda x: x.float().reshape(b, length, 12, 64).transpose(1, 2)
            q, k, v = (shape(cached[name]) for name in ('q', 'k', 'v'))
            actual_mask = _actual_cls_mask(cached['actual_mask'], batch_masks['attention'], 12)
            logits = (q[:, :, 0:1, :] @ k.transpose(-1, -2)).squeeze(-2) / math.sqrt(64)
            weights = (logits + actual_mask).softmax(-1)
            if not torch.isfinite(weights).all():
                raise AssertionError('Non-finite reconstructed attention')
            if torch.any(weights.masked_select(~batch_masks['attention'][:, None, :].expand_as(weights)) != 0):
                raise AssertionError('Masked key positions have nonzero attention')
            contributions = {}
            for source in ('context', 'response', 'special'):
                restricted = weights * batch_masks[source][:, None, :]
                contributions[source] = (restricted.unsqueeze(-2) @ v).squeeze(-2).reshape(b, dim)
            rebuilt = (weights.unsqueeze(-2) @ v).squeeze(-2).reshape(b, dim)
            observed = cached['preproj'][:, 0, :].float()
            errors = (rebuilt-observed).abs()
            source_errors = (sum(contributions.values())-rebuilt).abs().amax(-1)
            acceptable = errors <= reconstruction_atol + reconstruction_rtol*observed.abs()
            if not bool(acceptable.all()):
                technical['reconstruction_pass'] = False
                raise AssertionError(f'FP32 CLS reconstruction exceeds frozen tolerance: {float(errors.max())}')
            dc, dr = contributions['context'], contributions['response']
            cnorm, rnorm = dc.norm(dim=-1), dr.norm(dim=-1)
            response_valid = (rnorm > 1e-12) | (cnorm <= 1e-12)
            matched_response = dr * torch.where(rnorm > 1e-12, cnorm/rnorm.clamp_min(1e-12), torch.zeros_like(cnorm))[:, None]
            removals = {'remove_context': dc, 'remove_response_normmatched': matched_response}
            for seed in random_seeds:
                random = torch.stack([_row_random(i, seed, dim) for i in batch_ids]).to(device)
                random = random/random.norm(dim=-1, keepdim=True)*cnorm[:, None]
                removals[f'random_norm_{seed}'] = random
            rounds = []
            baseline_arrays = {head: base[head].float().cpu().numpy().copy() for head in ('empathy', 'membership')}
            for head in ('empathy', 'membership'):
                values['baseline'][head+'_logits'].append(baseline_arrays[head])
            patch_checks = {}
            for method in methods[1:-1]:
                info = {'calls': 0}
                def replace(module, args, method=method):
                    original = args[0]
                    current = original[:, 0, :]
                    if not torch.equal(current, cached['preproj'][:, 0, :]):
                        raise AssertionError('Upstream state changed across identical deterministic passes')
                    changed = original.clone()
                    if method in ('remove_add_context', 'restore_original'):
                        delta = dc.to(dtype=current.dtype)
                        roundtrip = (current-delta)+delta
                        info['roundtrip_abs_error'] = (roundtrip-current).abs().amax(-1).float().cpu().numpy()
                        changed[:, 0, :] = roundtrip if method == 'remove_add_context' else current
                    else:
                        changed[:, 0, :] = current-removals[method].to(dtype=current.dtype)
                    if not torch.equal(changed[:, 1:, :], original[:, 1:, :]):
                        raise AssertionError('Intervention changed non-CLS token states')
                    info['calls'] += 1
                    info['actual_intervention_norm'] = (changed[:, 0, :]-current).float().norm(dim=-1).cpu().numpy()
                    return (changed,) + tuple(args[1:])
                handle = attention.out_lin.register_forward_pre_hook(replace)
                try:
                    output = model(**batch_inputs)
                finally:
                    handle.remove()
                if info['calls'] != 1:
                    raise AssertionError('Expected exactly one final out_lin call')
                patch_checks[method] = info
                for head in ('empathy', 'membership'):
                    array = output[head].float().cpu().numpy().copy()
                    values[method][head+'_logits'].append(array)
                    if method == 'restore_original' and not np.array_equal(array, baseline_arrays[head]):
                        technical['restore_original_exact'] = False
                        raise AssertionError('Restoring original state changed output logits')
                    if method == 'remove_add_context':
                        err = float(np.max(np.abs(array-baseline_arrays[head])))
                        name = 'max_addback_'+head+'_logit_error'
                        technical[name] = max(technical[name], err)
            replay = model(**batch_inputs)
            for head in ('empathy', 'membership'):
                array = replay[head].float().cpu().numpy().copy()
                values['baseline_replay'][head+'_logits'].append(array)
                if not np.array_equal(array, baseline_arrays[head]):
                    technical['baseline_replay_exact'] = False
                    raise AssertionError('Hook removal baseline replay changed logits')
            max_errors = errors.amax(-1).cpu().numpy()
            relative = errors.norm(dim=-1)/observed.norm(dim=-1).clamp_min(1e-12)
            for i, row_id in enumerate(batch_ids):
                row = {'id': row_id, **masks['metadata'][start+i],
                       'context_preproj_norm': float(cnorm[i]), 'response_preproj_norm': float(rnorm[i]),
                       'response_normmatch_valid': bool(response_valid[i]),
                       'cls_preproj_norm': float(observed[i].norm()),
                       'reconstruction_max_abs_error': float(max_errors[i]),
                       'reconstruction_relative_l2_error': float(relative[i]),
                       'source_partition_max_abs_error': float(source_errors[i]),
                       'attention_mask_matches_prepared': True,
                       'attention_weight_sum_max_error': float((weights[i].sum(-1)-1).abs().max()),
                       'actual_intervention_norms': {m: float(info['actual_intervention_norm'][i]) for m, info in patch_checks.items()},
                       'addback_roundtrip_max_abs_error': float(patch_checks['remove_add_context']['roundtrip_abs_error'][i])}
                row_records.append(row)
            technical['max_reconstruction_abs_error'] = max(technical['max_reconstruction_abs_error'], float(errors.max()))
            technical['max_addback_roundtrip_abs_error'] = max(technical['max_addback_roundtrip_abs_error'],
                float(patch_checks['remove_add_context']['roundtrip_abs_error'].max()))
            technical['response_normmatch_invalid_rows'] += int((~response_valid).sum())
    finally:
        model.train(was_training)
    predictions = {method: {name: np.concatenate(parts, axis=0) for name, parts in heads.items()}
                   for method, heads in values.items()}
    return {'schema': 'last-cls-source-channel-v1', 'predictions': predictions,
            'rows': row_records, 'checks': technical,
            'settings': {'layer': 5, 'heads': list(range(12)), 'site': 'attention.out_lin input at CLS',
                         'random_seeds': list(random_seeds), 'batch_size': batch_size,
                         'norm_coordinate': '768D concatenated attention-head outputs before out_lin',
                         'reconstruction_atol': reconstruction_atol, 'reconstruction_rtol': reconstruction_rtol},
            'limitations': ['Position source, not pure semantic origin; context V already mixes both segments.',
                            'Only the final attention-to-CLS channel is intervened on, not all context paths.',
                            'No attention renormalization; all out_lin bias and non-CLS states remain unchanged.',
                            'Membership-head changes are distinct from empathy correctness.',
                            'No gold label, learned component selection or test-driven threshold enters the intervention.']}
