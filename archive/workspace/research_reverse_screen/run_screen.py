"""Run the separately frozen exploratory screen; no training or main outputs."""
from __future__ import annotations
from collections import defaultdict
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time
import traceback
import numpy as np

from prepare_screen import ROOT,MAIN,OUT,TASKS,read,read_rows,save,rows_save,sha

WEIGHTS = {}


def ratio(rows,values,denominators=None):
    if denominators is None:denominators=np.ones(len(rows))
    cells={};families={}
    for row,value,den in zip(rows,values,denominators):
        block=row['block_id'];families[block]=str(row['family'])
        if block not in cells:cells[block]=np.zeros(2)
        cells[block]+=[float(value),float(den)]
    signature=tuple(sorted(families.items()));counts=np.asarray([cells[b] for b,_ in signature])
    total=counts.sum(0);result={'estimate':float(total[0]/total[1]) if total[1] else None,
        'numerator':float(total[0]),'denominator':float(total[1]),'bases':len(signature),'families':len(set(families.values()))}
    if not total[1]:return dict(result,ci95=[None,None],valid_draws=0)
    if signature not in WEIGHTS:
        fs=sorted(set(families.values()));groups=[np.array([i for i,(_,f) in enumerate(signature) if f==family]) for family in fs]
        rng=np.random.default_rng(20261103);family_draws=rng.integers(len(groups),size=(5000,len(groups)))
        weights=np.zeros((5000,len(signature)))
        for fi,group in enumerate(groups):
            draws,_=np.nonzero(family_draws==fi);selected=group[rng.integers(len(group),size=(len(draws),len(group)))]
            np.add.at(weights,(np.repeat(draws,len(group)),selected.ravel()),1.)
        WEIGHTS[signature]=weights
    sampled=WEIGHTS[signature]@counts;valid=sampled[:,1]>0;rates=sampled[valid,0]/sampled[valid,1]
    return dict(result,ci95=np.quantile(rates,[.025,.975]).tolist(),valid_draws=int(valid.sum()))


def summarize(rows,pred,base=None):
    pi={r['id']:r for r in pred};bi={r['id']:r for r in base} if base is not None else None
    result={}
    for task in TASKS:
        for condition in ('all','cross','self'):
            subset=[r for r in rows if r['task']==task and (condition=='all' or r['condition']==condition)]
            pp=[pi[r['id']] for r in subset];correct=[r['strict_correct'] for r in pp]
            item={'accuracy':ratio(subset,correct),'invalid':ratio(subset,[r['invalid'] for r in pp]),
                  'tie':ratio(subset,[r['tie'] for r in pp]),'mass':ratio(subset,[r['mass'] for r in pp]),
                  'n_rows':len(subset),'by_order':{},'by_family':{}}
            for order in (0,1,2):
                ss=[r for r in subset if r['order']==order]
                item['by_order'][str(order)]=sum(pi[r['id']]['strict_correct'] for r in ss)/len(ss)
            for family in sorted({r['family'] for r in subset}):
                ss=[r for r in subset if r['family']==family]
                item['by_family'][str(family)]=sum(pi[r['id']]['strict_correct'] for r in ss)/len(ss)
            if bi is not None:
                bb=[bi[r['id']]['strict_correct'] for r in subset]
                item['gain_vs_base']=ratio(subset,[int(v)-int(b) for v,b in zip(correct,bb)])
                item['harm_among_base_correct']=ratio(subset,[b and not v for v,b in zip(correct,bb)],bb)
                item['repair_among_base_wrong']=ratio(subset,[not b and v for v,b in zip(correct,bb)],[not b for b in bb])
            result[task+'__'+condition]=item
    return result


def decision(summaries):
    base=summaries['base']['event_to_reporter__all']['accuracy']['estimate'];baseline_ok=base>=.80-1e-12
    seeds={}
    for seed in (17,29):
        s=summaries[f'main_only_s{seed}'];inverse=s['event_to_reporter__all']['gain_vs_base'];forward=s['person_to_report__all']['gain_vs_base']
        kept=inverse['estimate']>=-.05-1e-12;damaged=forward['estimate']<=-.15+1e-12
        seeds[str(seed)]={'inverse_source_gain':inverse,'forward_source_gain':forward,
            'inverse_source_loss_at_most5pp':kept,'forward_source_loss_at_least15pp':damaged,
            'point_criteria_pass':bool(baseline_ok and kept and damaged),
            'confidence_diagnostic_only':{'inverse_gain_CI_lower_at_least_minus5pp':inverse['ci95'][0]>=-.05,
                                          'forward_gain_CI_upper_at_most_minus15pp':forward['ci95'][1]<=-.15}}
    passed=baseline_ok and all(v['point_criteria_pass'] for v in seeds.values())
    return {'baseline_inverse_source_accuracy':base,'baseline_inverse_source_at_least80pct':baseline_ok,
        'seeds':seeds,'both_seeds_pass':passed,'candidate_status':'screen_pass_requires_new_heldout_causal_test' if passed else 'reject_directional_preservation_candidate_on_this_screen',
        'scope':'Exploratory reused-DEV screening only; neither a mechanism result nor a change to the primary study.'}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=read(ROOT/'screen_manifest.json');frozen=manifest['frozen'];p=read(ROOT/'protocol.json')
    for name,value in frozen['sources'].items():assert sha(ROOT/name)==value,('Frozen screen source changed',name)
    for name,value in frozen['data'].items():assert sha(ROOT/name)==value,('Frozen screen data changed',name)
    for label,record in frozen['inputs'].items():assert sha(record['path'])==record['sha256'],('Input changed',label)
    for record in frozen['models'].values():
        if record['checkpoint']:assert sha(record['checkpoint'])==record['checkpoint_sha256']
    rows=read_rows(ROOT/'data/rows.jsonl');tokens={r['id']:r for r in read_rows(ROOT/'data/tokens.jsonl')}
    assert len(rows)==3888 and max(r['tokens'] for r in tokens.values())<=512
    assert set(frozen['models'])==set(p['models'])
    import torch
    free,total=torch.cuda.mem_get_info()
    assert free>=12*1024**3,f'Need >=12GiB free before loading screen model, found {free/1024**3:.2f}GiB'
    module_spec=importlib.util.spec_from_file_location('reverse_screen_frozen_engine',MAIN/'engine.py')
    em=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(em)
    em.OUT=OUT  # Only this module instance; main process and its status are untouched.
    config=copy.deepcopy(read(MAIN/'protocol.json'));config['evaluation']['batch']=4;config['evaluation']['max_tokens']=512
    started=time.time();em.log('reverse_screen_start',rows=len(rows),free_gib=free/1024**3,scope=p['scope'])
    engine=em.Engine(config);before=engine.weight_hash();torch.cuda.reset_peak_memory_stats()
    allpred={};summaries={};output_hashes={}
    for key in p['models']:
        record=frozen['models'][key]
        if record['checkpoint']:engine.load(record['checkpoint'])
        em.log('reverse_screen_model_start',model=key)
        raw=engine.score(rows,em.SPECS['base'] if key=='base' else em.SPECS['full'])
        prediction=[]
        for row,value in zip(rows,raw):
            assert row['id']==value['id']
            value=dict(value);choice=value.pop('pred_event_index')
            value.update(pred_choice_index=choice,choice_kind=row['choice_kind'])
            assert value['strict_correct']==(value['pred']==row['correct_letter'] and not value['tie'])
            prediction.append(value)
            enc=engine.tokenize(row);assert enc['tokens']==tokens[row['id']]['tokens'] and enc['prefix_length']==tokens[row['id']]['prefix_length']
        allpred[key]=prediction;summaries[key]=summarize(rows,prediction,None if key=='base' else allpred['base'])
        path=OUT/f'{key}.predictions.jsonl';rows_save(path,prediction);output_hashes[str(path.relative_to(ROOT))]=sha(path)
        path=OUT/f'{key}.summary.json';save(path,summaries[key]);output_hashes[str(path.relative_to(ROOT))]=sha(path)
        em.log('reverse_screen_model_complete',model=key,seconds=time.time()-started)
    raw=engine.score(rows,em.SPECS['base']);replay=[]
    for row,value in zip(rows,raw):
        value=dict(value);value['pred_choice_index']=value.pop('pred_event_index');value['choice_kind']=row['choice_kind'];replay.append(value)
    rows_save(OUT/'base_replay.jsonl',replay);assert replay==allpred['base']
    after=engine.weight_hash();assert before==after
    for name,value in frozen['sources'].items():assert sha(ROOT/name)==value
    for name,value in frozen['data'].items():assert sha(ROOT/name)==value
    output_hashes['results/base_replay.jsonl']=sha(OUT/'base_replay.jsonl')
    gates=decision(summaries)
    save(OUT/'summary.json',{'complete':True,'scope':p['scope'],'screen_manifest_sha256':sha(ROOT/'screen_manifest.json'),
        'methods':summaries,'decision':gates,'input_sha256':{record['path']:record['sha256'] for record in frozen['inputs'].values()},
        'output_sha256':output_hashes,'model_parameter_hash_before':before,'model_parameter_hash_after':after,
        'base_replay_exact':True,'no_training_or_fp32_controls':True,'rows_per_model':len(rows),
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'seconds':time.time()-started})
    em.log('reverse_screen_complete',decision=gates,seconds=time.time()-started)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'failure.json',{'traceback':traceback.format_exc(),'time':time.time()})
        raise
