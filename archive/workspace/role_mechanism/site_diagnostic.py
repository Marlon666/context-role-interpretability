"""DEV-only site coverage diagnostic. New isolated outputs; original model/files unchanged."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback
import numpy as np
import torch
import dataset_roles as data
import engine as em
import run_roles as rr

ROLE_ROOT = Path(__file__).resolve().parent
SITE_ROOT = ROLE_ROOT / 'site_diagnostic_run'
OUT = SITE_ROOT / 'results'
PROTOCOL = ROLE_ROOT / 'site_protocol.json'
P = json.loads(PROTOCOL.read_text(encoding='utf-8'))
SITES = tuple(P['sites'])
LAYERS = sorted({v for values in P['fixed_layers'].values() for v in values})
SOURCES = ['protocol.json', 'dataset_roles.py', 'engine.py', 'run_roles.py',
           'site_protocol.json', 'site_diagnostic.py']
# WORK is deliberately left at the original workspace/model directory.
em.ROOT = SITE_ROOT


def map_row(row, site):
    assert site in SITES
    r = dict(row)
    r['original_id'] = row['id']
    r['original_context_id'] = row['context_id']
    r['site'] = site
    r['id'] = row['id'] + '|' + site
    r['context_id'] = f"{row['context_id']}|{site}|{row['role']}"
    if 'donor_context_id' in row:
        r['original_donor_context_id'] = row['donor_context_id']
        r['donor_context_id'] = f"{row['donor_context_id']}|{site}|{row['role']}"
    if site == 'question_end':
        end = row['question_start'] + len(row['question'])
        assert row['user'][end-1] == '?'
        assert row['user'][end:end+5] == '\n\nA. '
        r['context_end'] = end
        r['question_start'] = end + 2
    assert r['user'] == row['user']
    return r


def normalize(results, mapped, method=None):
    index = {r['id']: r for r in mapped}
    out = []
    for result in results:
        r = index[result['id']]
        s = dict(result, id=r['original_id'], context_id=r['original_context_id'], site=r['site'])
        if 'donor_context_id' in result:
            s['donor_context_id'] = r['original_donor_context_id']
        if method is not None:
            s['diagnostic_method'] = method
        out.append(s)
    return out


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def clean_baseline(predictions):
    return [{k: v for k, v in r.items() if k != 'site'} for r in predictions]


def preflight():
    """Tokenizer-only checks and frozen manifest; never constructs a GPU model."""
    from transformers import AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    contexts = data.build_contexts(split='dev')
    rows = data.build_rows('dev')
    assert len(contexts) == 216 and len(rows) == 432
    assert len({r['block_id'] for r in rows}) == 24
    assert len({r['family'] for r in rows}) == 2
    assert {r['split'] for r in rows} == {'dev'}
    tok = AutoTokenizer.from_pretrained(em.WORK/P['model'], local_files_only=True, padding_side='left')
    audit = []; prefixes = {}; lengths = {}
    for row in rows:
        text = tok.apply_chat_template([{'role': 'user', 'content': row['user']}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        start = text.index(row['user'])
        assert len(enc['input_ids']) <= P['evaluation']['max_tokens']
        for site in SITES:
            r = map_row(row, site)
            point = start + r['context_end'] - 1
            hits = [i for i, (a,b) in enumerate(enc['offset_mapping']) if a <= point < b]
            assert len(hits) == 1
            pos = hits[0]; a,b = enc['offset_mapping'][pos]
            assert b <= start + r['question_start'], (row['id'], site, a, b)
            prefix = enc['input_ids'][:pos+1]
            assert r['context_id'] not in prefixes
            prefixes[r['context_id']] = prefix
            lengths[r['context_id']] = len(prefix)
            audit.append({'id': row['id'], 'context_id': row['context_id'], 'site': site,
                          'role': row['role'], 'cache_key': r['context_id'], 'point_char': r['context_end']-1,
                          'user_relative_token_span': [a-start,b-start], 'token_index_unpadded': pos,
                          'token_id': enc['input_ids'][pos], 'token_text': text[a:b],
                          'boundary_char': r['question_start'], 'prefix_length': len(prefix),
                          'prefix_sha256': canonical_hash(prefix), 'question': row['question']})
    for c in contexts:
        assert prefixes[f"{c['id']}|context_end|owner"] == prefixes[f"{c['id']}|context_end|reporter"]
    pairs = {}; counts = {}
    ci = {c['id']: c for c in contexts}
    for role in rr.ROLES:
        pr = rr.pair_rows(contexts, role, [0]); assert len(pr) == 864
        pairs[role] = pr
        assert len({r['pair_id'] for r in pr}) == 432
        for r in pr:
            original = ci[r['context_id']]; donor = ci[r['donor_context_id']]
            other = 'owner' if role == 'reporter' else 'reporter'
            assert original[other+'_slot'] == donor[other+'_slot']
            assert original[role+'_slot'] != donor[role+'_slot']
            expected = donor[r['role']+'_slot'] if r['role'] == role else original[r['role']+'_slot']
            assert r['correct_letter'] == 'ABC'[r['option_slots'].index(expected)]
            for site in SITES:
                flags = [lengths[f"{original['id']}|{site}|{q}"] == lengths[f"{donor['id']}|{site}|{q}"] for q in rr.ROLES]
                assert flags[0] == flags[1], 'pair_records single length flag must cover both questions'
        counts[role] = {site: dict(Counter(str(lengths[f"{r['context_id']}|{site}|{r['role']}"] == lengths[f"{r['donor_context_id']}|{site}|{r['role']}"]) for r in pr)) for site in SITES}
    em.dump_rows(SITE_ROOT/'data/dev_contexts.jsonl', contexts)
    em.dump_rows(SITE_ROOT/'data/dev_rows.jsonl', rows)
    for role, pr in pairs.items(): em.dump_rows(SITE_ROOT/f'data/dev_{role}_pair_rows.jsonl', pr)
    em.dump_rows(SITE_ROOT/'data/site_token_audit.jsonl', audit)
    em.save(SITE_ROOT/'data/prefix_lengths.json', lengths)
    sources = {name: em.digest(ROLE_ROOT/name) for name in SOURCES}
    data_hashes = {p.name: em.digest(p) for p in sorted((SITE_ROOT/'data').glob('*')) if p.is_file()}
    stamp = {'sources': sources, 'data': data_hashes,
             'selection_basis': 'Fixed owner [9,20], reporter [11,22], two sites and methods specified before this diagnostic GPU outputs; posthoc exploratory DEV reuse.',
             'main_evidence_read': {name: em.digest(ROLE_ROOT/'results'/name) for name in
                                   ('causal_selection.json', 'probe_selection.json', 'summary.json') if (ROLE_ROOT/'results'/name).exists()}}
    prereg = OUT/'preregistration.json'
    if prereg.exists():
        old = json.loads(prereg.read_text(encoding='utf-8'))
        assert old['sources'] == sources and old['data'] == data_hashes, 'Frozen diagnostic source/data changed'
    else:
        stamp['frozen_at_utc'] = datetime.now(timezone.utc).isoformat()
        stamp['diagnostic_gpu_outputs_exist'] = False
        em.save(prereg, stamp)
    report = {'status': 'PASS', 'model_loaded': False, 'contexts': len(contexts), 'rows': len(rows),
              'site_rows': len(audit), 'layers': LAYERS, 'paired_rows_per_role': 864,
              'pair_gold_checked': True, 'unchanged_native_text': True, 'no_option_characters_in_site_token': True,
              'unique_cache_keys': len(prefixes), 'length_matched_row_counts': counts,
              'sources': sources, 'data': data_hashes}
    em.save(OUT/'preflight.json', report)
    return contexts, rows, pairs, lengths


@torch.inference_mode()
def extract_two_sites(engine, rows):
    for st in range(0, len(rows), engine.batch):
        batch = rows[st:st+engine.batch]
        mapped = {s: [map_row(r,s) for r in batch] for s in SITES}
        inputs, pc, _ = engine.encode(mapped['context_end'])
        other_inputs, pq, _ = engine.encode(mapped['question_end'])
        assert all(torch.equal(inputs[k],other_inputs[k]) for k in inputs)
        del other_inputs
        ii = torch.arange(len(batch), device='cuda'); captured = {}; handles = []
        for layer in LAYERS:
            def capture(module, args, out, layer=layer):
                value = out[0] if isinstance(out,tuple) else out
                captured[layer] = {'context_end': value[ii,pc].float().cpu(),
                                   'question_end': value[ii,pq].float().cpu()}
            handles.append(engine.layers[layer-1].register_forward_hook(capture))
        try: engine.model.model(**inputs, use_cache=False)
        finally:
            for h in handles: h.remove()
        for site in SITES:
            for j,r in enumerate(mapped[site]):
                engine.cache[r['context_id']] = {layer: captured[layer][site][j].clone() for layer in LAYERS}
        if st == 0 or (st//engine.batch+1)%10 == 0:
            em.log('site_extract', done=min(st+engine.batch,len(rows)), total=len(rows))
    torch.save({'cache': engine.cache, 'layers': LAYERS}, OUT/'dev_site_activations.pt')


def row_stats(result):
    return {'rows':len(result), 'strict_accuracy':float(np.mean([r['correct'] for r in result])),
            'invalid_rate':float(np.mean([r['invalid'] for r in result])),
            'tie_rate':float(np.mean([r['tie'] for r in result])),
            'mean_candidate_mass':float(np.mean([r['candidate_mass'] for r in result])),
            'max_cache_discrepancy_norm':max((r.get('cache_discrepancy_norm',0) for r in result),default=0),
            'mean_actual_delta_norm':float(np.mean([r.get('actual_delta_norm',0) for r in result]))}


def pair_contrast(left, right):
    ri = {r['pair_id']:r for r in right}
    assert {r['pair_id'] for r in left} == set(ri)
    out = {}
    for name in ('target_correct','untouched_correct','joint_correct','untouched_harm'):
        merged = [dict(r, difference=float(r[name])-float(ri[r['pair_id']][name])) for r in left]
        metric = rr.boot_counts(merged,lambda r:r['difference'],
                               (lambda r:r['untouched_baseline_correct']) if name=='untouched_harm' else None)
        metric['by_family'] = {str(f):float(np.mean([r['difference'] for r in merged if r['family']==f])) for f in sorted({r['family'] for r in merged})}
        metric['matched_length'] = rr.boot_counts([r for r in merged if r['token_length_matched']],lambda r:r['difference'],
                               (lambda r:r['untouched_baseline_correct']) if name=='untouched_harm' else None)
        out[name] = metric
    return out


def main(preflight_only=False):
    contexts, rows, pair_rows, lengths = preflight()
    if preflight_only:
        print(json.dumps({'status':'CPU_PREFLIGHT_PASS','output':str(OUT)},ensure_ascii=True)); return
    assert json.loads((ROLE_ROOT/'results/status.json').read_text())['event']=='complete', 'Main GPU task must finish first'
    if (OUT/'original_model_hash.json').exists(): raise RuntimeError('Existing diagnostic GPU run; refusing overwrite')
    frozen = json.loads((OUT/'preregistration.json').read_text(encoding='utf-8'))
    em.log('site_start', protocol=em.digest(PROTOCOL), dev_only=True)
    engine = em.Engine(P); before = engine.weight_hash()
    em.save(OUT/'original_model_hash.json', {'before':before})
    extract_two_sites(engine, rows)
    assert len(engine.cache)==864
    for key in lengths: assert len(engine.context_tokens[key]) == lengths[key]
    baseline_by_site = {}
    for site in SITES:
        mapped = [map_row(r,site) for r in rows]
        result = normalize(engine.score(mapped), mapped)
        baseline_by_site[site] = result
        em.dump_rows(OUT/f'dev_baseline_{site}.jsonl', result)
    assert clean_baseline(baseline_by_site['context_end']) == clean_baseline(baseline_by_site['question_end'])
    baseline = {r['id']:r for r in baseline_by_site['context_end']}
    old_path = ROLE_ROOT/'results/dev_baseline.jsonl'
    main_baseline_comparison = {'available':old_path.exists()}
    if old_path.exists():
        old = [json.loads(line) for line in old_path.read_text(encoding='utf-8').splitlines() if line]
        current = clean_baseline(baseline_by_site['context_end'])
        assert [r['id'] for r in old] == [r['id'] for r in current]
        main_baseline_comparison.update(exact=old==current,
             changed_predictions=sum(a['pred']!=b['pred'] for a,b in zip(old,current)),
             changed_correctness=sum(a['correct']!=b['correct'] for a,b in zip(old,current)),
             max_logit_difference=max(abs(x-y) for a,b in zip(old,current) for x,y in zip(a['logits'],b['logits'])))
    hidden = next(iter(engine.cache.values()))[LAYERS[0]].numel()
    random = torch.randn(hidden,1,generator=torch.Generator().manual_seed(101))
    random /= random.norm()
    reference = torch.eye(hidden)
    torch.save({'random101':random,'seed':101,'same_direction_all_sites_layers':True},OUT/'random_direction.pt')
    summaries = {}; pair_sets = {}; comparisons = {}
    for role in rr.ROLES:
        native_pairs = pair_rows[role]
        rr.TOKEN_LENGTHS = {c['id']:lengths[f"{c['id']}|context_end|owner"] for c in contexts}
        base_cf = rr.baseline_counterfactual(native_pairs, baseline)
        no_pairs = rr.pair_records(base_cf,native_pairs,baseline,contexts)
        em.dump_rows(OUT/f'dev_{role}_no_intervention_pairs.jsonl',no_pairs)
        summaries[role+'_no_intervention'] = rr.summarize_pairs(no_pairs)
        for layer in P['fixed_layers'][role]:
            for site in SITES:
                rr.TOKEN_LENGTHS = {c['id']:lengths[f"{c['id']}|{site}|owner"] for c in contexts}
                mapped = [map_row(r,site) for r in native_pairs]
                for method in P['methods']:
                    spec = {'method':'full_vector','layer':layer} if method=='full_vector' else {
                        'method':'random_rank_matched_101','layer':layer,'basis':random,'reference_basis':reference}
                    runid = f'{role}_l{layer}_{site}_{method}'
                    result = normalize(engine.score(mapped,spec),mapped,method)
                    em.dump_rows(OUT/f'dev_{runid}.jsonl',result)
                    pp = rr.pair_records(result,native_pairs,baseline,contexts)
                    pair_sets[runid] = pp
                    em.dump_rows(OUT/f'dev_{runid}_pairs.jsonl',pp)
                    summaries[runid] = rr.summarize_pairs(pp)
                    summaries[runid]['row_diagnostics'] = row_stats(result)
                    em.save(OUT/'runs_partial.json',summaries)
                    em.log('site_method_complete', run_id=runid,
                           joint=summaries[runid]['all']['joint_correct']['estimate'])
            for method in P['methods']:
                left = f'{role}_l{layer}_question_end_{method}'
                right = f'{role}_l{layer}_context_end_{method}'
                comparisons[f'{role}_l{layer}_{method}'] = {'left':left,'right':right,
                    'question_end_minus_context_end':pair_contrast(pair_sets[left],pair_sets[right])}
            for site in SITES:
                left=f'{role}_l{layer}_{site}_full_vector'; right=f'{role}_l{layer}_{site}_same_norm_random101'
                comparisons[f'{role}_l{layer}_{site}_full_minus_random'] = {'left':left,'right':right,
                    'full_vector_minus_same_norm_random101':pair_contrast(pair_sets[left],pair_sets[right])}
    self_checks = {}
    for site in SITES:
        for layer in LAYERS:
            mapped = [map_row(dict(r,donor_context_id=r['context_id']),site) for r in rows]
            result = normalize(engine.score(mapped,{'method':'full_vector','layer':layer}),mapped,'self_cache')
            em.dump_rows(OUT/f'dev_self_cache_{site}_l{layer}.jsonl',result)
            base = baseline_by_site[site]
            self_checks[f'{site}_l{layer}'] = dict(row_stats(result),
                changed_predictions=sum(a['pred']!=b['pred'] for a,b in zip(result,base)),
                changed_correctness=sum(a['correct']!=b['correct'] for a,b in zip(result,base)),
                max_logit_difference=max(abs(x-y) for a,b in zip(result,base) for x,y in zip(a['logits'],b['logits'])))
    replay = {}
    for site in SITES:
        mapped=[map_row(r,site) for r in rows]
        result=normalize(engine.score(mapped),mapped)
        em.dump_rows(OUT/f'dev_replay_{site}.jsonl',result)
        assert result==baseline_by_site[site], 'No-op replay changed'
        replay[site]={'exact':True,'rows':len(result)}
    after=engine.weight_hash(); assert after==before
    assert all(not l._forward_hooks for l in engine.layers)
    assert all(em.digest(ROLE_ROOT/name)==sha for name,sha in frozen['sources'].items())
    integrity={'parameter_bytes_unchanged':True,'before':before,'after':after,
               'sites_baseline_identical':True,'replay':replay,'main_baseline_comparison':main_baseline_comparison,
               'self_cache':self_checks,'all_hooks_removed':True,'sources_unchanged':True,
               'cached_site_question_contexts':len(engine.cache)}
    em.save(OUT/'integrity.json',integrity)
    em.save(OUT/'summary.json',{'scope':'Exploratory DEV only; no heldout confirmation or new test selection.',
        'n_dev_bases':24,'n_dev_families':2,'n_dev_contexts':216,'n_baseline_rows':432,
        'fixed_layers':P['fixed_layers'],'runs':summaries,'contrasts':comparisons,
        'baseline':{s:row_stats(v) for s,v in baseline_by_site.items()},
        'interpretation':P['interpretation'],'self_cache':self_checks})
    em.log('complete',dev_only=True,run_count=16,unchanged_model=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    try: main(args.preflight_only)
    except Exception:
        em.log('failed',traceback=traceback.format_exc());raise
