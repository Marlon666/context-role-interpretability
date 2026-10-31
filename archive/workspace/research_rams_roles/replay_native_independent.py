"""Independent fixed DEV-batch replay using NEXT-block input hooks, never TEST."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, time, traceback
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from torch import nn
from transformers import DistilBertModel
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/causal_dev/independent_replay'
LAYER = 2
CONDITIONS = ('natural_a', 'natural_b', 'query', 'self', 'random_103', 'random_211', 'random_307', 'random_401')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class IndependentSpanNetwork(nn.Module):
    def __init__(self, local_path):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(local_path, local_files_only=True, attn_implementation='sdpa')
        self.span_head = nn.Linear(self.encoder.config.dim, 4)

    def forward(self, ids, mask):
        result = self.encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
        return self.span_head(result.last_hidden_state), result.hidden_states


def state_digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(f'{key}:{value.dtype}:{tuple(value.shape)}'.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    if (OUT / 'summary.json').exists():
        raise RuntimeError('Independent replay already exists; do not overwrite')
    OUT.mkdir(parents=True, exist_ok=True)
    failures, checks, hashes, errors, norm_records = [], 0, {}, {}, {}
    started = time.time()
    def check(value, label, detail=None):
        nonlocal checks
        checks += 1
        if not bool(value):
            failures.append(dict(check=label, detail=detail))
    def source(path):
        hashes[str(Path(path).resolve())] = digest(path)
        return Path(path)
    def read(path, lines=False):
        content = source(path).read_text(encoding='utf-8')
        return [json.loads(line) for line in content.splitlines() if line.strip()] if lines else json.loads(content)
    def close(actual, expected, label, atol=1e-5, rtol=0.):
        av, ev = np.asarray(actual), np.asarray(expected)
        err = float(np.max(np.abs(av.astype(float) - ev.astype(float)))) if av.size else 0.
        errors[label] = err
        check(av.shape == ev.shape and np.isfinite(av).all() and np.isfinite(ev).all() and np.allclose(av, ev, atol=atol, rtol=rtol), label, dict(max_abs=err, atol=atol, rtol=rtol))
    try:
        source(__file__)
        protocol = read(ROOT / 'protocol.json')
        execution = read(ROOT / 'results/causal_dev/execution.json')
        summary = read(ROOT / 'results/causal_dev/summary.json')
        check(summary['selected_internal_layer'] == LAYER, 'DEV selected layer fixed before replay')
        check(execution['split'] == 'dev' and not execution['test_inference'], 'DEV source only')
        pairs = read(ROOT / 'results/causal_dev/pairs.jsonl', True)[:16]
        metadata = read(ROOT / 'results/causal_dev/raw/batch_00000.json')
        rawpath = source(ROOT / 'results/causal_dev/raw/batch_00000.npz')
        check(digest(rawpath) == metadata['sha256'], 'original fixed raw file digest')
        with np.load(rawpath, allow_pickle=False) as f:
            raw = {k: f[k].copy() for k in f.files}
        check(raw['pair_indices'].tolist() == list(range(16)), 'fixed first batch all16, no success filtering')
        check(metadata['ids'] == [p['id'] for p in pairs], 'fixed pair IDs exact')
        data_path = source(ROOT / 'data/encoded_dev.npz')
        with np.load(data_path, allow_pickle=False) as f:
            ids = f['input_ids'].copy()
            mask = f['input_mask'].copy()
        cp = execution['checkpoint']
        source(cp['path'])
        check(digest(cp['path']) == cp['sha256'], 'original checkpoint actual bytes')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available()
        model = IndependentSpanNetwork(protocol['models']['pretrained_path'])
        model.load_state_dict(load_file(cp['path']), strict=True)
        model = model.to('cuda').eval()
        before = state_digest(model)
        check(before == cp['state_hash'], 'independent model exact checkpoint state')
        ra, rb = ([p[key] for p in pairs] for key in ('row_a', 'row_b'))
        ia, ib = torch.tensor(ids[ra], device='cuda', dtype=torch.long), torch.tensor(ids[rb], device='cuda', dtype=torch.long)
        ma, mb = torch.tensor(mask[ra], device='cuda', dtype=torch.long), torch.tensor(mask[rb], device='cuda', dtype=torch.long)
        target = model.encoder.transformer.layer[LAYER]
        role_mask = torch.zeros((16, 512), device='cuda', dtype=torch.bool)
        for i, p in enumerate(pairs):
            role_mask[i, p['role_positions']] = True
        caches, outputs, role_states = {}, {}, {}
        def run_with_input_hook(input_ids, attention_mask, replacement=None):
            captured = {}
            def hook(module, args, kwargs):
                incoming = kwargs['x'] if 'x' in kwargs else args[0]
                captured['incoming'] = incoming.detach().clone()
                patched = incoming.clone()
                if replacement is not None:
                    for i, p in enumerate(pairs):
                        patched[i, p['role_positions']] = replacement[i]
                captured['actual'] = patched.detach().clone()
                if 'x' in kwargs:
                    newkwargs = dict(kwargs)
                    newkwargs['x'] = patched
                    return args, newkwargs
                return (patched,) + args[1:], kwargs
            handle = target.register_forward_pre_hook(hook, with_kwargs=True)
            try:
                logits, hidden = model(input_ids, attention_mask)
            finally:
                handle.remove()
            return logits, hidden, captured
        with torch.inference_mode():
            for name, ii, mm in [('natural_a', ia, ma), ('natural_b', ib, mb)]:
                z, hidden, captured = run_with_input_hook(ii, mm)
                caches[name] = captured['incoming']
                close(captured['incoming'].cpu().numpy(), hidden[LAYER].cpu().numpy(), name + '/next-block input equals after-layer2 hidden', 0.)
                close(captured['actual'].cpu().numpy(), captured['incoming'].cpu().numpy(), name + '/identity prehook exact', 0.)
                outputs[name] = z.cpu().numpy()
                close(outputs[name], raw['logits'][LAYER, execution['conditions'].index(name)], name + '/all saved logits')
            ha, hb = caches['natural_a'], caches['natural_b']
            deltas = [hb[i, p['role_positions']] - ha[i, p['role_positions']] for i, p in enumerate(pairs)]
            target_norms = np.array([float(torch.linalg.vector_norm(delta)) for delta in deltas], dtype=np.float32)
            close(target_norms, raw['query_delta_norms'][LAYER], 'independent actual query hidden delta vs recorded norm', 2e-5, 2e-5)
            for name in CONDITIONS[2:]:
                replacement = []
                for i, p in enumerate(pairs):
                    current = ha[i, p['role_positions']]
                    if name == 'query':
                        value = hb[i, p['role_positions']]
                    elif name == 'self':
                        value = current
                    else:
                        random_seed = int(name.split('_')[1])
                        text = f'{p["id"]}|{LAYER}|{random_seed}'.encode()
                        numeric_seed = int.from_bytes(hashlib.sha256(text).digest()[:8], 'little')
                        noise_array = np.random.default_rng(numeric_seed).standard_normal(tuple(current.shape)).astype(np.float32)
                        noise = torch.as_tensor(noise_array, device='cuda')
                        scaled = noise * (float(target_norms[i]) / torch.linalg.vector_norm(noise).clamp_min(1e-30))
                        value = current + scaled
                    replacement.append(value)
                z, hidden, captured = run_with_input_hook(ia, ma, replacement)
                outputs[name] = z.cpu().numpy()
                close(outputs[name], raw['logits'][LAYER, execution['conditions'].index(name)], name + '/all saved logits')
                close(captured['incoming'].cpu().numpy(), ha.cpu().numpy(), name + '/incoming unmodified recipient state', 0.)
                close(captured['actual'][~role_mask].cpu().numpy(), ha[~role_mask].cpu().numpy(), name + '/all outside-role hidden states unchanged', 0.)
                padded = np.zeros((16, 8, 768), dtype=np.float32)
                tok_norms = np.zeros((16, 8), dtype=np.float32)
                whole = []
                for i, p in enumerate(pairs):
                    rp = p['role_positions']
                    actual = captured['actual'][i, rp]
                    close(actual.cpu().numpy(), replacement[i].cpu().numpy(), name + f'/pair{i}/actual replacement vector', 0.)
                    delta = actual - ha[i, rp]
                    whole.append(float(torch.linalg.vector_norm(delta)))
                    tok_norms[i, :len(rp)] = torch.linalg.vector_norm(delta, dim=-1).cpu().numpy()
                    padded[i, :len(rp)] = actual.cpu().numpy()
                role_states[name] = padded
                whole = np.asarray(whole, dtype=np.float32)
                ci = execution['conditions'].index(name)
                close(whole, raw['delta_norms'][LAYER, ci], name + '/actual whole hidden delta norm vs recorded', 2e-5, 2e-5)
                close(tok_norms, raw['per_token_norms'][LAYER, ci], name + '/actual token delta norms vs recorded', 2e-5, 2e-5)
                if name.startswith('random_'):
                    close(whole, target_norms, name + '/actual equal-norm random intervention', 2e-5, 2e-5)
                norm_records[name] = dict(per_pair_delta_norm=whole.tolist(), target_query_delta_norm=target_norms.tolist())
            restored, _ = model(ia, ma)
            close(restored.cpu().numpy(), outputs['natural_a'], 'post-hook removal natural output restored', 0.)
        check(state_digest(model) == before, 'all parameter bytes unchanged after replay')
        for name in ('natural_a', 'natural_b'):
            padded = np.zeros((16, 8, 768), dtype=np.float32)
            for i, p in enumerate(pairs):
                padded[i, :len(p['role_positions'])] = caches[name][i, p['role_positions']].cpu().numpy()
            role_states[name] = padded
        evidence = OUT / 'hidden_and_logits.npz'
        np.savez_compressed(evidence, conditions=np.asarray(CONDITIONS), logits=np.stack([outputs[n] for n in CONDITIONS]),
            role_hidden_states=np.stack([role_states[n] for n in CONDITIONS]), query_delta_norm=target_norms,
            pair_indices=np.arange(16), role_lengths=np.asarray([len(p['role_positions']) for p in pairs]))
        evidence_sha = digest(evidence)
        device = torch.cuda.get_device_name(0)
        del model
        torch.cuda.empty_cache()
    except Exception as exc:
        failures.append(dict(check='replay exception', detail=dict(error=str(exc), traceback=traceback.format_exc())))
        evidence_sha, device = None, None
    for path, value in hashes.items():
        check(digest(path) == value, 'source unchanged during replay/' + path)
    result = dict(status='FAIL' if failures else 'PASS', checks=checks, failures=failures,
        started_epoch=started, completed_epoch=time.time(), timestamp_utc=datetime.now(timezone.utc).isoformat(),
        fixed_population='First16 DEV pair records, exactly original batch_00000; no correctness or effect filtering.',
        layer=LAYER, conditions=list(CONDITIONS), input_sha256=hashes, numerical_max_abs=errors,
        observed_delta_norms=norm_records, evidence_sha256=evidence_sha,
        independence='No production causal/model/training functions imported. A separately defined native DistilBERT+Linear model loads the exact original checkpoint. NEXT-block forward_pre_hook patches block3 input, instead of production block2 output hook. Independent native forward, random vectors, measured actual hidden-state replacement and full-logit comparison.',
        runtime=dict(device=device, GPU_used=True, split='DEV', TEST_forward=False, inference_precision='FP32'),
        limitations=['Fixed16-example implementation replay, not a new population-level scientific test.',
            'Reuses the same installed transformers/PyTorch native backbone and prepared inputs, intentionally holding architecture and weights constant.',
            'Does not establish an abstract semantic role variable or unique circuit.'])
    (OUT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=result['status'], checks=checks, failures=failures[:3], elapsed_seconds=result['completed_epoch']-started,
        max_saved_logit_error=max((v for k,v in errors.items() if k.endswith('/all saved logits')), default=None), output=str(OUT/'summary.json')), ensure_ascii=False))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
