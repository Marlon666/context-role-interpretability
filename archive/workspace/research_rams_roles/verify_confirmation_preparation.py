"""Independent CPU-only review of pre-neural TEST pair/overlap artifacts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib, json, re, traceback
from pathlib import Path
import numpy as np
from verify_causal import Audit, endpoints

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/causal_confirmation'


def main():
    a = Audit()
    try:
        a.file(__file__)
        prep = a.read(OUT / 'preparation.json')
        for path, digest in prep['sources'].items():
            a.file(ROOT / path, digest)
        for name, key in [('pairs.jsonl', 'pairs_sha256'), ('excluded_pairs.jsonl', 'excluded_sha256'), ('overlap_sensitivity.json', 'overlap_sha256')]:
            a.file(OUT / name, prep[key])
        a.equal(prep['test_model_forward'], False, 'preparation uses no neural outputs')
        base = a.read(ROOT / 'data/prepared_manifest.json')
        manifest = a.read(ROOT / 'data/confirmation_test/prepared_manifest.json')
        for path, digest in manifest['outputs'].items():
            a.file(path, digest)
        arr = a.npz(ROOT / 'data/confirmation_test/encoded_test.npz')
        qs = a.read(ROOT / 'data/confirmation_test/queries_test.jsonl', True)
        rs = a.read(ROOT / 'data/confirmation_test/rows_test.jsonl', True)
        events = a.read(ROOT / 'data/confirmation_test/events_test.jsonl', True)
        emap = {e['doc_key']: e for e in events}
        train = a.read(ROOT / 'data/events_train.jsonl', True)
        pairs = a.read(OUT / 'pairs.jsonl', True)
        excluded = a.read(OUT / 'excluded_pairs.jsonl', True)
        rolefield = base['configuration']['query_field_positions']['role']
        grouped = defaultdict(list)
        for qi, q in enumerate(qs):
            if len(q['gold_spans']) == 1:
                grouped[q['doc_key']].append(qi)
        expected, reject, candidates = {}, {}, 0
        for doc, items in grouped.items():
            for ai in items:
                for bi in items:
                    if ai == bi:
                        continue
                    qa, qb = qs[ai], qs[bi]
                    ga, gb = qa['gold_spans'][0], qb['gold_spans'][0]
                    if max(ga[0], gb[0]) <= min(ga[1], gb[1]):
                        continue
                    candidates += 1
                    key = (qa['id'], qb['id'])
                    if qa['capacity'] != qb['capacity']:
                        reject[key] = 'different_capacity'
                        continue
                    wa = {rs[r]['window_index']: r for r in qa['window_rows']}
                    wb = {rs[r]['window_index']: r for r in qb['window_rows']}
                    chosen = None
                    for wi in sorted(wa.keys() & wb.keys()):
                        ta, tb = endpoints(arr, wa[wi], ga), endpoints(arr, wa[wi], gb)
                        if ta is not None and tb is not None:
                            chosen = wi, wa[wi], wb[wi], ta, tb
                            break
                    if chosen is None:
                        reject[key] = 'no_common_full_gold_window'
                        continue
                    wi, ra, rb, ta, tb = chosen
                    if not np.array_equal(arr['input_mask'][ra], arr['input_mask'][rb]):
                        reject[key] = 'different_role_length_or_mask'
                        continue
                    rp = [p for p in rolefield if arr['input_mask'][ra, p]]
                    forbidden = set(range(ta[0], ta[1] + 1)) | set(range(tb[0], tb[1] + 1))
                    for word in range(emap[doc]['trigger'][0], emap[doc]['trigger'][1] + 1):
                        tokens = endpoints(arr, ra, [word, word])
                        if tokens is not None:
                            forbidden.update(range(tokens[0], tokens[1] + 1))
                    available = [p for p in range(64, 512) if arr['word_sentence'][ra, p] >= 0 and p not in forbidden]
                    def rank(p):
                        value = '|'.join(map(str, [doc, wi, min(ai, bi), max(ai, bi), 'control', p]))
                        return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], 'little'), p
                    if len(available) < len(rp):
                        reject[key] = 'insufficient_control_tokens'
                        continue
                    controls = sorted(sorted(available, key=rank)[:len(rp)])
                    expected[key] = dict(id=f'{qa["id"]}=>{qb["role"]}::window={wi}', doc_key=doc,
                        source_url=qa['source_url'], event_type=qa['event_type'], query_a=ai, query_b=bi,
                        row_a=ra, row_b=rb, role_a=qa['role'], role_b=qb['role'], capacity=qa['capacity'],
                        window_index=wi, gold_a=ga, gold_b=gb, tokens_a=list(ta), tokens_b=list(tb),
                        role_positions=rp, control_positions=controls)
        actual = {(qs[p['query_a']]['id'], qs[p['query_b']]['id']): p for p in pairs}
        a.equal(len(actual), len(pairs), 'unique pair query identities')
        a.equal(set(actual), set(expected), 'entire eligible pair identity set')
        for key, p in actual.items():
            a.equal(p, expected.get(key), 'all pair metadata and deterministic controls exact')
            ra, rb = p['row_a'], p['row_b']
            outside = np.ones(512, bool)
            outside[p['role_positions']] = False
            a.array(arr['input_ids'][ra][outside], arr['input_ids'][rb][outside], 'outside-role input exact', 0, 0)
            a.check(np.any(arr['input_ids'][ra, p['role_positions']] != arr['input_ids'][rb, p['role_positions']]), 'role inputs differ')
            for name in ('input_mask', 'start_word', 'end_word', 'word_sentence', 'start_valid', 'end_valid'):
                a.array(arr[name][ra], arr[name][rb], 'same context alignment and masks/' + name, 0, 0)
            a.equal(p['control_positions'], expected[(key[1], key[0])]['control_positions'], 'reverse directions same sites')
        actual_reject = {(x['query_a'], x['query_b']): x['reason'] for x in excluded}
        a.equal(len(actual_reject), len(excluded), 'excluded identities unique')
        a.equal(actual_reject, reject, 'entire exclusion set and reasons')
        coverage = dict(original_directed_nonoverlap_single_gold_pairs=candidates,
            eligible_directed_pairs=len(expected), eligible_events=len({p['doc_key'] for p in expected.values()}),
            eligible_urls=len({p['source_url'] for p in expected.values()}), excluded=dict(Counter(reject.values())),
            eligibility_uses_predictions=False)
        a.equal(prep['coverage'], coverage, 'coverage independent reconstruction')
        # A tuple-set implementation, independently equivalent to the producer's
        # substitution/string-set implementation; no text content is reported here.
        def shingles(e):
            tokens = re.findall(r'\w+', ' '.join(w for s in e['sentences'] for w in s).casefold())
            return [tuple(tokens[i:i+25]) for i in range(len(tokens)-24)]
        bank = {s for e in train for s in shingles(e)}
        overlap = []
        for e in events:
            hit = next((s for s in shingles(e) if s in bank), None)
            if hit is not None:
                overlap.append(dict(doc_key=e['doc_key'], source_url=e['source_url'], first_shared_25_words=' '.join(hit)))
        saved = a.read(OUT / 'overlap_sensitivity.json')
        a.equal(saved['records'], overlap, 'all overlap IDs and first matching sequences independently exact')
        a.equal(saved['train_shingles'], len(bank), 'all unique TRAIN shingles')
        a.equal(saved['test_events'], len(events), 'full TEST event count')
        a.equal(saved['flagged_events'], len(overlap), 'flagged event count')
        a.equal(saved['selected_without_model_outputs'], True, 'overlap chosen without neural output')
        flags = {e['doc_key'] for e in overlap}
        clean = [p for p in pairs if p['doc_key'] not in flags]
        a.derived = dict(coverage=coverage, overlap_events=len(overlap), train_shingles=len(bank),
            overlap_excluded_pairs=len(clean), overlap_excluded_events=len({p['doc_key'] for p in clean}),
            overlap_excluded_urls=len({p['source_url'] for p in clean}),
            actual_capacities=sorted({p['capacity'] for p in pairs}))
    except Exception as exc:
        a.check(False, 'audit exception', dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
    for path, digest in list(a.hashes.items()):
        a.file(path, digest)
    result = dict(status='FAIL' if a.failed else 'PASS', checks=a.checks, failed_checks=a.failed,
        failures=a.failures, derived=a.derived, input_sha256=a.hashes,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent annotation-only TEST pair and overlap population audit; all exclusions, first common windows, complete active role masks, deterministic context positions and normalized 25-word overlap reconstructed.',
        runtime=dict(device='CPU', production_modules_imported=False, transformer_forward=False, GPU_used=False),
        limitations=['Does not verify TEST neural outputs, checkpoint selection or final study claim gates.',
            'Overlap is an exact normalized source-text flag, not proof of label leakage.'])
    path = OUT / 'independent_preparation_verification.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks', 'failed_checks', 'failures', 'derived')}, ensure_ascii=False, default=str))
    return 1 if a.failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
