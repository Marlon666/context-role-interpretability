"""Predeclared readout -> dev selection -> heldout causal confirmation."""
import json
from pathlib import Path
import traceback
from collections import defaultdict
import numpy as np
import torch
import dataset_roles as data
from engine import Engine, ROOT, save, log, dump_rows, digest, ridge_candidates, basis_for

OUT=ROOT/'results'
ROLES=('owner','reporter')
TOKEN_LENGTHS={}

def pair_rows(contexts, variable, orders, same_role=False):
    ci={c['id']:c for c in contexts}
    grid={(c['block_id'],c['owner_slot'],c['reporter_slot']):c for c in contexts}
    rows=[]
    for p in data.build_pairs(contexts,variable):
        recipient=ci[p['target_context_id']]; donor=ci[p['source_context_id']]
        before=recipient[variable+'_slot']; after=donor[variable+'_slot']
        if same_role:
            other='reporter' if variable=='owner' else 'owner'
            slots={r:recipient[r+'_slot'] for r in ROLES}
            slots[other]=(slots[other]+after-before)%3
            donor=grid[(recipient['block_id'],slots['owner'],slots['reporter'])]
        for order in orders:
            for role in ROLES:
                r=data.make_question(recipient,role,order)
                original=r['correct_letter']
                expected=donor[role+'_slot'] if role==variable and not same_role else recipient[role+'_slot']
                r.update(id=p['id']+f'_a{order}_{role}',pair_id=p['id']+f'_a{order}',
                         donor_context_id=donor['id'],target_role=variable,
                         correct_letter='ABC'[r['option_slots'].index(expected)],
                         original_letter=original,target_before=before,target_after=after)
                rows.append(r)
    return rows

def boot_counts(records, numerator, denominator=None):
    """Hierarchical ratio bootstrap. Every scenario is kept intact."""
    bybase={}; family={}
    for r in records:
        b=r['block_id']; family[b]=r['family']
        if b not in bybase: bybase[b]=[0.,0.]
        bybase[b][0]+=float(numerator(r))
        bybase[b][1]+=float(denominator(r) if denominator else 1.)
    families=sorted(set(family.values()))
    groups=[np.array([bybase[b] for b in sorted(bybase) if family[b]==f]) for f in families]
    totals=np.array(list(bybase.values())).sum(0) if bybase else np.zeros(2)
    if not len(groups) or totals[1]==0:
        return {'estimate':None,'ci95':[None,None],'numerator':float(totals[0]),'denominator':float(totals[1]),'bases':len(bybase)}
    rng=np.random.default_rng(20261031); values=[]
    for _ in range(5000):
        total=np.zeros(2)
        for fi in rng.integers(len(groups),size=len(groups)):
            g=groups[fi]; total+=g[rng.integers(len(g),size=len(g))].sum(0)
        if total[1]: values.append(total[0]/total[1])
    return {'estimate':float(totals[0]/totals[1]),'ci95':np.quantile(values,[.025,.975]).tolist(),
            'numerator':float(totals[0]),'denominator':float(totals[1]),'bases':len(bybase),'families':len(families)}

def pair_records(results, rows, baseline, contexts):
    rr={r['id']:r for r in rows}; ci={c['id']:c for c in contexts}; grouped=defaultdict(dict)
    for s in results: grouped[s['pair_id']][s['question_role']]=s
    pairs=[]
    for pid, both in grouped.items():
        a=next(iter(both.values())); role=a['target_role']; other='reporter' if role=='owner' else 'owner'
        original=ci[a['context_id']]; donor=ci[a['donor_context_id']]; order=a['order']
        source_baseline={r:baseline[data.make_question(original,r,order)['id']] for r in ROLES}
        donor_baseline={r:baseline[data.make_question(donor,r,order)['id']] for r in ROLES}
        item={'pair_id':pid,'block_id':a['block_id'],'family':original['family'],'order':order,
              'target_role':role,'target_before':a['target_before'],'target_after':a['target_after'],
              'condition':original['condition'],'recipient_both_correct':all(s['correct'] for s in source_baseline.values()),
              'token_length_matched':TOKEN_LENGTHS[original['id']]==TOKEN_LENGTHS[donor['id']],
              'eligible':all(s['correct'] for s in list(source_baseline.values())+list(donor_baseline.values())),
              'target_correct':both[role]['correct'],'untouched_correct':both[other]['correct'],
              'joint_correct':both[role]['correct'] and both[other]['correct'],
              'untouched_baseline_correct':source_baseline[other]['correct'],
              'untouched_harm':source_baseline[other]['correct'] and not both[other]['correct'],
              'recipient_joint_harm':all(s['correct'] for s in source_baseline.values()) and not all(s['correct'] for s in both.values()),
              'invalid':any(s['invalid'] for s in both.values()),
              'target_prediction':both[role]['pred'],'untouched_prediction':both[other]['pred'],
              'delta_norm':float(np.mean([s.get('delta_norm',0) for s in both.values()])),
              'actual_delta_norm':float(np.mean([s.get('actual_delta_norm',0) for s in both.values()]))}
        pairs.append(item)
    return pairs

def summarize_pairs(pairs):
    out={}
    for group, pp in [('all',pairs),('baseline_four_answers_correct',[p for p in pairs if p['eligible']])]:
        out[group]={metric:boot_counts(pp,lambda r,m=metric:r[m]) for metric in
                    ('target_correct','untouched_correct','joint_correct','invalid')}
        out[group]['untouched_harm']=boot_counts(pp,lambda r:r['untouched_harm'],lambda r:r['untouched_baseline_correct'])
        out[group]['mean_delta_norm']=float(np.mean([p['delta_norm'] for p in pp])) if pp else None
    for field in ('family','order','condition','token_length_matched'):
        out['by_'+field]={str(v):{'n':len(pp),'joint':float(np.mean([r['joint_correct'] for r in pp])),
                                'target':float(np.mean([r['target_correct'] for r in pp])),
                                'untouched':float(np.mean([r['untouched_correct'] for r in pp]))}
                         for v in sorted(set(p[field] for p in pairs))
                         for pp in [[p for p in pairs if p[field]==v]]}
    out['directions']={f'{a}to{b}':float(np.mean([p['joint_correct'] for p in pairs if p['target_before']==a and p['target_after']==b]))
                       for a in range(3) for b in range(3) if a!=b}
    return out

def baseline_counterfactual(rows, baseline):
    results=[]
    for r in rows:
        original_id=f"{r['context_id']}_{r['role']}_a{r['order']}"
        s=dict(baseline[original_id])
        s.update({k:r[k] for k in ('id','pair_id','donor_context_id','target_role','target_before','target_after')})
        s['expected_letter']=r['correct_letter']; s['correct']=s['pred']==r['correct_letter'] and not s['tie']
        results.append(s)
    return results

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'preregistration.json').exists():
        raise RuntimeError('Existing run detected; do not overwrite a frozen study')
    protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    check=data.self_check(); save(OUT/'dataset_check.json',check)
    contexts={sp:data.build_contexts(split=sp) for sp in data.SPLITS}
    for sp,cc in contexts.items(): dump_rows(ROOT/'data'/f'{sp}_contexts.jsonl',cc)
    sources=['protocol.json','dataset_roles.py','engine.py','run_roles.py']
    save(OUT/'preregistration.json',{'sources':{s:digest(ROOT/s) for s in sources},
         'data':{sp:digest(ROOT/'data'/f'{sp}_contexts.jsonl') for sp in contexts},
         'model_outputs_exist':False,'primary_role':'owner','secondary_role':'reporter'})
    log('frozen',sources=sources)
    engine=Engine(protocol); initial_hash=engine.weight_hash()
    save(OUT/'original_model_hash.json',{'before':initial_hash})
    features={}
    for sp in ('train','dev'):
        features[sp]=engine.extract(contexts[sp],data.make_question,sp)
        TOKEN_LENGTHS.update({c['id']:len(engine.context_tokens[c['id']]) for c in contexts[sp]})
    probes={}; curves={}; shuffled={}; mean_probes={}; bands={}; headline={}
    for role in ROLES:
        ty=np.array([c[role+'_slot'] for c in contexts['train']]); dy=np.array([c[role+'_slot'] for c in contexts['dev']])
        sy=ty.copy(); rng=np.random.default_rng(913)
        for start in range(0,len(sy),9): sy[start:start+9]=rng.permutation(sy[start:start+9])
        probes[role]={}; shuffled[role]={}; curves[role]={}
        for layer in range(37):
            best,curve=ridge_candidates(features['train']['h'][:,layer],features['dev']['h'][:,layer],ty,dy,protocol['readout']['regularization'])
            probes[role][layer]=best; curves[role][layer]=curve
            if layer%6==0: log('probe_fit',role=role,layer=layer,dev_accuracy=best['dev_accuracy'])
        headline[role]=max(range(1,37),key=lambda l:(probes[role][l]['dev_accuracy'],-l))
        bands[role]=[max(range(a,b),key=lambda l:(probes[role][l]['dev_accuracy'],-l)) for a,b in ((1,13),(13,25),(25,37))]
        for layer in sorted(set(bands[role]+[headline[role]])):
            best,_=ridge_candidates(features['train']['h'][:,layer],features['dev']['h'][:,layer],sy,dy,protocol['readout']['regularization'])
            shuffled[role][layer]=best
        mean_probes[role],_=ridge_candidates(features['train']['mean'],features['dev']['mean'],ty,dy,protocol['readout']['regularization'])
    torch.save({'probes':probes,'shuffled':shuffled,'mean_probes':mean_probes},OUT/'probes.pt')
    save(OUT/'probe_dev_curves.json',curves)
    save(OUT/'probe_selection.json',{'headline':headline,'band_candidates':bands})
    baseline_dev=engine.score(data.build_rows('dev')); dump_rows(OUT/'dev_baseline.jsonl',baseline_dev)
    baseline_dev={r['id']:r for r in baseline_dev}
    selected={}; dev_details={}
    for role in ROLES:
        rows=pair_rows(contexts['dev'],role,[0]); dev_details[role]={}
        for layer in bands[role]:
            basis=basis_for(probes[role][layer]['w'])
            spec={'method':'probe_subspace','layer':layer,'basis':basis,'probe_w':probes[role][layer]['w']}
            result=engine.score(rows,spec); dump_rows(OUT/f'dev_{role}_l{layer}.jsonl',result)
            pairs=pair_records(result,rows,baseline_dev,contexts['dev'])
            dev_details[role][layer]=float(np.mean([p['joint_correct'] for p in pairs]))
        selected[role]=max(bands[role],key=lambda l:(dev_details[role][l],-l))
        # Position-coverage diagnostic only; it does not change the selection rule.
        full=engine.score(rows,{'method':'full_vector','layer':selected[role]})
        dump_rows(OUT/f'dev_{role}_full_vector.jsonl',full)
    save(OUT/'causal_selection.json',{'layers':selected,'dev_joint_accuracy':dev_details,
         'test_outputs_exist':False,'selection_rule':protocol['intervention']['dev_selection']})
    log('selection_locked',probe_headline=headline,causal_layers=selected,dev_joint=dev_details)
    features['test']=engine.extract(contexts['test'],data.make_question,'test')
    TOKEN_LENGTHS.update({c['id']:len(engine.context_tokens[c['id']]) for c in contexts['test']})
    save(OUT/'context_token_lengths.json',TOKEN_LENGTHS)
    baseline_test_rows=data.build_rows('test'); baseline_test=engine.score(baseline_test_rows)
    dump_rows(OUT/'test_baseline.jsonl',baseline_test)
    baseline_index={r['id']:r for r in baseline_test}; context_index={c['id']:c for c in contexts['test']}
    readout_results=[]; readout_summary={}
    for role in ROLES:
        layer=headline[role]
        candidates={'probe':(probes[role][layer],features['test']['h'][:,layer]),
                    'shuffled':(shuffled[role][layer],features['test']['h'][:,layer]),
                    'input_mean':(mean_probes[role],features['test']['mean'])}
        preds={name:(x@p['w']+p['b']).argmax(-1).tolist() for name,(p,x) in candidates.items()}
        records=[]
        for i,c in enumerate(contexts['test']):
            bcorrect=[baseline_index[data.make_question(c,role,o)['id']]['correct'] for o in range(3)]
            rec={'context_id':c['id'],'block_id':c['block_id'],'family':c['family'],'role':role,'layer':layer,
                 'gold':c[role+'_slot'],'condition':c['condition'],'model_correct_orders':sum(bcorrect),
                 **{name:pred[i]==c[role+'_slot'] for name,pred in preds.items()},
                 'predictions':{name:pred[i] for name,pred in preds.items()}}
            records.append(rec)
        readout_results.extend(records)
        summary={name:boot_counts(records,lambda r,n=name:r[n]) for name in candidates}
        summary['contrasts']={name:boot_counts(records,lambda r,n=name:float(r['probe'])-(1/3 if n=='chance' else float(r[n])))
                              for name in ('chance','shuffled','input_mean')}
        summary['by_model_accuracy']={str(k):{name:boot_counts([r for r in records if r['model_correct_orders']==k],lambda r,n=name:r[n]) for name in candidates} for k in range(4)}
        # Same word-bag role-swap pairs: distinct people exchange owner/reporter roles.
        ri={r['context_id']:r for r in records}; wordbag=[]
        grid={(c['block_id'],c['owner_slot'],c['reporter_slot']):c for c in contexts['test']}
        for c in contexts['test']:
            if c['owner_slot']>=c['reporter_slot']: continue
            swapped=grid[(c['block_id'],c['reporter_slot'],c['owner_slot'])]
            a,b=ri[c['id']],ri[swapped['id']]
            wordbag.append({'block_id':c['block_id'],'family':c['family'],**{n:a[n] and b[n] for n in candidates}})
        summary['same_word_bag_pair_both_correct']={n:boot_counts(wordbag,lambda r,n=n:r[n]) for n in candidates}
        summary['screening_pass']=all(v['ci95'][0]>0 for v in summary['contrasts'].values()) and min(summary['contrasts'][n]['estimate'] for n in ('shuffled','input_mean'))>=.05
        readout_summary[role]=summary
    dump_rows(OUT/'test_readout.jsonl',readout_results); save(OUT/'readout_summary.json',readout_summary)
    all_summaries={}; all_pair_sets={}
    for role in ROLES:
        layer=selected[role]; basis=basis_for(probes[role][layer]['w']); rank=basis.shape[1]
        sb=basis_for(shuffled[role][layer]['w']); assert sb.shape[1]==rank
        bases={'probe_subspace':basis,'same_role_donor':basis,'shuffled_probe_rank_matched':sb}
        for seed in (101,202):
            g=torch.Generator().manual_seed(seed)
            bases[f'random_rank_matched_{seed}']=torch.linalg.qr(torch.randn(basis.shape[0],rank,generator=g)).Q
        torch.save({'layer':layer,'bases':bases},OUT/f'{role}_intervention_bases.pt')
        rows=pair_rows(contexts['test'],role,[0,1,2]); summaries={}; pairs_by_method={}
        base_cf=baseline_counterfactual(rows,baseline_index)
        pairs_by_method['no_intervention']=pair_records(base_cf,rows,baseline_index,contexts['test'])
        for method in protocol['intervention']['methods']:
            run_rows=pair_rows(contexts['test'],role,[0,1,2],True) if method=='same_role_donor' else rows
            spec={'method':method,'layer':layer,'basis':bases.get(method),'reference_basis':basis,'probe_w':probes[role][layer]['w']}
            result=engine.score(run_rows,spec); dump_rows(OUT/f'test_{role}_{method}.jsonl',result)
            pp=pair_records(result,run_rows,baseline_index,contexts['test'])
            pairs_by_method[method]=pp
            dump_rows(OUT/f'test_{role}_{method}_pairs.jsonl',pp)
            summaries[method]=summarize_pairs(pp)
            save(OUT/f'causal_{role}_summary.json',summaries)
            log('test_method_complete',role=role,method=method,joint=summaries[method]['all']['joint_correct']['estimate'],
                untouched=summaries[method]['all']['untouched_correct']['estimate'])
        summaries['no_intervention']=summarize_pairs(pairs_by_method['no_intervention'])
        contrasts={}
        reference=pairs_by_method['probe_subspace']
        for name in ('random_rank_matched_101','random_rank_matched_202','shuffled_probe_rank_matched','no_intervention','full_vector'):
            other={r['pair_id']:r for r in pairs_by_method[name]}
            merged=[dict(r,difference=float(r['joint_correct'])-float(other[r['pair_id']]['joint_correct'])) for r in reference]
            contrasts[name]=boot_counts(merged,lambda r:r['difference'])
        same=pairs_by_method['same_role_donor']
        same_harm=boot_counts(same,lambda r:r['recipient_joint_harm'],lambda r:r['recipient_both_correct'])
        practical=all(contrasts[n]['estimate']>=.10 and contrasts[n]['ci95'][0]>0 for n in
                      ('random_rank_matched_101','random_rank_matched_202','shuffled_probe_rank_matched'))
        harm=summaries['probe_subspace']['all']['untouched_harm']['ci95'][1]
        practical=bool(practical and harm is not None and harm<=.05 and same_harm['ci95'][1] is not None and same_harm['ci95'][1]<=.05)
        summaries['comparisons']={'joint_contrasts':contrasts,'same_role_recipient_joint_harm':same_harm,'screening_pass':practical}
        all_summaries[role]=summaries; all_pair_sets[role]=pairs_by_method
        save(OUT/f'causal_{role}_summary.json',summaries)
    replay=engine.score(baseline_test_rows)
    assert replay==baseline_test, 'No-op replay changed after hooks removed'
    cache_checks={}
    for layer in sorted(set(selected.values())):
        self_rows=[dict(r,donor_context_id=r['context_id']) for r in baseline_test_rows]
        own=engine.score(self_rows,{'method':'full_vector','layer':layer})
        dump_rows(OUT/f'test_self_cache_l{layer}.jsonl',own)
        cache_checks[str(layer)]={'changed_predictions':sum(a['pred']!=b['pred'] for a,b in zip(own,baseline_test)),
            'changed_correctness':sum(a['correct']!=b['correct'] for a,b in zip(own,baseline_test)),
            'max_cache_discrepancy_norm':max(s['cache_discrepancy_norm'] for s in own),
            'rows':len(own)}
    final_hash=engine.weight_hash(); assert final_hash==initial_hash
    save(OUT/'integrity.json',{'model_before':initial_hash,'model_after':final_hash,'parameter_bytes_unchanged':True,
          'baseline_replay_identical':True,'replayed_rows':len(replay),'prefix_token_identity_checked':True,
          'contexts_cached':len(engine.cache),'all_hooks_removed':all(not l._forward_hooks for l in engine.layers),
          'self_cache_checks':cache_checks,
          'source_hashes_unchanged':all(digest(ROOT/s)==json.loads((OUT/'preregistration.json').read_text())['sources'][s] for s in sources)})
    save(OUT/'summary.json',{'probe_layers':headline,'causal_layers':selected,'readout':readout_summary,'causal':all_summaries,
                           'baseline':{r:float(np.mean([s['correct'] for s in baseline_test if s['question_role']==r])) for r in ROLES},
                           'n_test_bases':40,'n_test_contexts':360,'n_baseline_questions':len(baseline_test)})
    log('complete',readout_pass={r:readout_summary[r]['screening_pass'] for r in ROLES},
        causal_pass={r:all_summaries[r]['comparisons']['screening_pass'] for r in ROLES})

if __name__=='__main__':
    try: main()
    except Exception:
        log('failed',traceback=traceback.format_exc()); raise
