"""Paired, base-clustered statistics for the new three-event role study.

No model calls or decision thresholds. Repeated contexts, answer orders and
question variants stay in one base scenario; training seeds are never pooled.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import math
import numpy as np

VERSION='role-rehearsal-metrics-v1'
BOOTSTRAP_DRAWS=5000
BOOTSTRAP_SEED=20261101
TASKS=('support','factual','source','order','generic')


def _index(predictions):
    if isinstance(predictions,dict):
        assert all(k==v['id'] for k,v in predictions.items())
        return predictions
    result={p['id']:p for p in predictions}
    assert len(result)==len(predictions),'Duplicate prediction IDs'
    return result


def _records(rows,predictions):
    pi=_index(predictions);out=[];seen=set()
    for r in rows:
        assert r['id'] not in seen,'Duplicate input row IDs';seen.add(r['id'])
        p=pi[r['id']];pred=p['pred'];tie=bool(p['tie']);invalid=bool(p['invalid'])
        assert pred in ('A','B','C','other')
        assert invalid==(pred=='other'),(r['id'],'invalid inconsistency')
        logits=p.get('logitsABC',p.get('logits'))
        if logits is not None:
            assert len(logits)==3 and all(math.isfinite(float(x)) for x in logits)
            assert tie==(sum(float(x)==max(logits) for x in logits)>1),(r['id'],'tie inconsistency')
        event=r['option_event_indices']['ABC'.index(pred)] if pred in 'ABC' and pred!='other' else None
        if 'pred_event_index' in p:assert p['pred_event_index']==event,(r['id'],'event mapping mismatch')
        correct=pred==r['correct_letter'] and not tie
        if 'strict_correct' in p:assert bool(p['strict_correct'])==correct,(r['id'],'correctness inconsistency')
        mass=float(p.get('mass',p.get('candidate_mass',0)))
        assert math.isfinite(mass) and 0<=mass<=1.00001
        nll=None
        if logits is not None and mass>0:
            peak=max(logits)
            log_label_sum=peak+math.log(sum(math.exp(float(x)-peak) for x in logits))
            nll=log_label_sum-float(logits['ABC'.index(r['correct_letter'])])-math.log(min(mass,1.))
        gold=r.get('gold_events',{})
        condition=('self' if gold['source']==gold['support'] else 'cross') if r['task']!='generic' else 'generic'
        # The full-permutation challenge can preserve this target's event while
        # changing other people's role bindings. Do not use global equality.
        d=dict(r,_correct=correct,_invalid=invalid,_tie=tie,_mass=mass,_nll=nll,
               _event=event,_pred=pred,_valid=not invalid and not tie,
               condition=condition,target_alignment=condition,
               global_permutation_condition=r['condition'],original_family=r['family'])
        if r['task']=='generic':
            # Only three actual shared generic templates exist across splits.
            d['family']=r['family_name']
        conflict=r['task']=='source' and gold.get('source')!=gold.get('support')
        d['_source_conflict']=conflict
        d['_owner_intrusion']=bool(conflict and d['_valid'] and event==gold['support'])
        d['_other_distractor']=bool(conflict and d['_valid'] and event not in (gold['source'],gold['support']))
        out.append(d)
    return out


@lru_cache(maxsize=128)
def _draw_weights(signature):
    """One common hierarchical draw matrix per exact base/family population."""
    families=sorted({f for _,f in signature});index={b:i for i,(b,_) in enumerate(signature)}
    groups=[np.array([index[b] for b,f in signature if f==fam],dtype=np.int32) for fam in families]
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    draw_families=rng.integers(len(groups),size=(BOOTSTRAP_DRAWS,len(groups)))
    weights=np.zeros((BOOTSTRAP_DRAWS,len(signature)),dtype=np.float64)
    for f,group in enumerate(groups):
        draw_indices,_=np.nonzero(draw_families==f)
        selected=group[rng.integers(len(group),size=(len(draw_indices),len(group)))]
        np.add.at(weights,(np.repeat(draw_indices,len(group)),selected.ravel()),1.)
    weights.setflags(write=False)
    return weights


def _aggregate(records,numerators,denominators):
    family={}
    for r in records:
        b=r['block_id'];f=str(r['family'])
        assert b not in family or family[b]==f,'A base cannot span grammar families'
        family[b]=f
    signature=tuple(sorted(family.items()));index={b:i for i,(b,_) in enumerate(signature)}
    indices=np.array([index[r['block_id']] for r in records],dtype=np.int32)
    num=np.bincount(indices,weights=np.asarray(numerators,dtype=float),minlength=len(signature))
    den=np.bincount(indices,weights=np.asarray(denominators,dtype=float),minlength=len(signature))
    return signature,num,den


def _ratio(records,numerators,denominators=None):
    if denominators is None:denominators=np.ones(len(records))
    if not records:
        return {'estimate':None,'ci95':[None,None],'upper95':None,'numerator':0.,'denominator':0.,'n_bases':0,'n_families':0,'valid_bootstrap_draws':0}
    signature,num,den=_aggregate(records,numerators,denominators)
    total_num=float(num.sum());total_den=float(den.sum())
    result={'estimate':total_num/total_den if total_den else None,'numerator':total_num,'denominator':total_den,
            'n_bases':len(signature),'n_families':len({f for _,f in signature})}
    if not total_den:return dict(result,ci95=[None,None],upper95=None,valid_bootstrap_draws=0)
    weights=_draw_weights(signature);draw_den=weights@den;valid=draw_den>0
    values=(weights@num)[valid]/draw_den[valid]
    return dict(result,ci95=np.quantile(values,[.025,.975]).tolist(),upper95=float(np.quantile(values,.95)),valid_bootstrap_draws=int(valid.sum()))


def _flatten(result,name,metric):
    result[name]=metric['estimate']
    for key in ('ci95','upper95','numerator','denominator','valid_bootstrap_draws'):
        result[name+'_'+key]=metric[key]


def _wilson_upper(k,n):
    if n==0:return None
    z=1.6448536269514722;p=k/n;z2=z*z
    return float((p+z2/(2*n)+z*math.sqrt(p*(1-p)/n+z2/(4*n*n)))/(1+z2/n))


def _basic(records,baseline=None):
    result={'n_rows':len(records),'n_blocks':len({r['block_id'] for r in records}),
            'n_families':len({r['family'] for r in records})}
    for name,field in (('accuracy','_correct'),('invalid','_invalid'),('tie','_tie'),('mass','_mass')):
        _flatten(result,name,_ratio(records,[r[field] for r in records]))
    if any(r.get('_nll') is not None for r in records):
        _flatten(result,'gold_token_nll',_ratio(records,[r.get('_nll') or 0. for r in records],[r.get('_nll') is not None for r in records]))
        result['gold_token_nll_coverage']=sum(r.get('_nll') is not None for r in records)/len(records)
    if baseline is not None:
        br=[baseline[r['id']] for r in records]
        harms=[b['_correct'] and not r['_correct'] for r,b in zip(records,br)]
        repairs=[not b['_correct'] and r['_correct'] for r,b in zip(records,br)]
        _flatten(result,'gain',_ratio(records,[float(r['_correct'])-float(b['_correct']) for r,b in zip(records,br)]))
        _flatten(result,'harm_rate',_ratio(records,harms,[b['_correct'] for b in br]))
        _flatten(result,'repair_rate',_ratio(records,repairs,[not b['_correct'] for b in br]))
        eligible=set();harmed=set()
        for r,b,harm in zip(records,br,harms):
            if b['_correct']:eligible.add(r['block_id'])
            if harm:harmed.add(r['block_id'])
        result.update(base_any_harm_count=len(harmed),base_harm_eligible_bases=len(eligible),
            base_any_harm_rate=len(harmed)/len(eligible) if eligible else None,
            base_any_harm_wilson_upper95=_wilson_upper(len(harmed),len(eligible)))
    return result


def _intrusion(records):
    cross=[r for r in records if r['_source_conflict']]
    return {'n_cross_rows':len(cross),'n_wrong_cross_rows':sum(not r['_correct'] for r in cross),
      'definition':'Source gold differs from experience gold; invalid/tied outputs are wrong but not assigned to an intrusion category.',
      'all_cross_rate':_ratio(cross,[r['_owner_intrusion'] for r in cross]),
      'given_wrong_cross_rate':_ratio(cross,[r['_owner_intrusion'] for r in cross],[not r['_correct'] for r in cross]),
      'other_distractor_all_cross_rate':_ratio(cross,[r['_other_distractor'] for r in cross]),
      'other_distractor_given_wrong_cross_rate':_ratio(cross,[r['_other_distractor'] for r in cross],[not r['_correct'] for r in cross]),
      'invalid_or_tie_all_cross_rate':_ratio(cross,[not r['_valid'] for r in cross]),
      'by_family':{str(f):{'n_rows':len(pp),'wrong':sum(not r['_correct'] for r in pp),
                           'owner_intrusions':sum(r['_owner_intrusion'] for r in pp),
                           'other_distractors':sum(r['_other_distractor'] for r in pp)}
                   for f in sorted({r['family'] for r in cross}) for pp in [[r for r in cross if r['family']==f]]}}


def _invariance(records):
    result={}
    for task in ('support','factual','source','order'):
        tt=[r for r in records if r['task']==task];groups=defaultdict(list)
        for r in tt:
            preserve=tuple(r['reporter_slots']) if task=='source' else tuple(r['owner_slots']) if task in ('support','factual') else ()
            key=(r['block_id'],preserve,r['order'],r['question_set'],r['prompt_variant'])
            groups[key].append(r)
        comparisons=[];incomplete=0
        for key,pp in groups.items():
            first=pp[0];full=first.get('permutation_mode')=='full'
            expected=(36 if full else 9) if task=='order' else (6 if full else 3)
            assert len({r['context_id'] for r in pp})==len(pp),'Duplicate rows in invariance cell'
            if len(pp)!=expected:incomplete+=1;continue
            assert len({r['correct_event_index'] for r in pp})==1,'Irrelevant role changes changed the gold'
            valid=all(r['_valid'] for r in pp);same=len({r['_event'] for r in pp})==1
            comparisons.append({'block_id':first['block_id'],'family':first['family'],
                'all_correct':all(r['_correct'] for r in pp),'same_valid_prediction':valid and same,
                'changed_valid_prediction':valid and not same,'any_invalid_or_tie':not valid})
        result[task]={'irrelevant_factor':'owner' if task=='source' else 'reporter' if task in ('support','factual') else 'owner_and_reporter',
          'groups':len(groups),'complete_groups':len(comparisons),'incomplete_groups':incomplete,
          **{m:_ratio(comparisons,[r[m] for r in comparisons]) for m in ('all_correct','same_valid_prediction','changed_valid_prediction','any_invalid_or_tie')}}
    return result


def _joint(records,baseline=None):
    grid=defaultdict(dict)
    for r in records:
        if r['task']=='generic':continue
        key=(r['context_id'],r['order'],r['question_set'],r['prompt_variant'])
        assert r['task'] not in grid[key],'Duplicate joint task row'
        grid[key][r['task']]=r
    result={}
    for name,tasks in (('support_source',('support','source')),('factual_source',('factual','source')),
                       ('support_factual_source',('support','factual','source'))):
        pairs=[];base_pairs={};missing=0
        for key,cell in grid.items():
            if not all(t in cell for t in tasks):missing+=1;continue
            rr=[cell[t] for t in tasks];first=rr[0];pid='|'.join(map(str,key))+'|'+name
            p={'id':pid,'block_id':first['block_id'],'family':first['family'],
               '_correct':all(r['_correct'] for r in rr),'_invalid':any(r['_invalid'] for r in rr),
               '_tie':any(r['_tie'] for r in rr),'_mass':float(np.mean([r['_mass'] for r in rr]))}
            pairs.append(p)
            if baseline is not None:
                bb=[baseline[r['id']] for r in rr]
                base_pairs[pid]=dict(p,_correct=all(r['_correct'] for r in bb))
        result[name]=dict(_basic(pairs,base_pairs if baseline is not None else None),missing_context_question_groups=missing,
                         definition='All listed tasks correct on the same context, answer order, question set and wording variant.')
    return result


def summarize(rows,predictions,baseline=None):
    records=_records(rows,predictions)
    br={r['id']:r for r in _records(rows,baseline)} if baseline is not None else None
    groups={}
    for task in TASKS:
        tt=[r for r in records if r['task']==task]
        if not tt:continue
        subsets=[(task,tt)]+[(task+'__'+str(c),[r for r in tt if r['condition']==c]) for c in sorted({r['condition'] for r in tt})]
        for name,pp in subsets:
            group=_basic(pp,br)
            group['per_family']={str(f):_basic([r for r in pp if r['family']==f],br) for f in sorted({r['family'] for r in pp})}
            groups[name]=group
    alignment={}
    for task in ('support','factual','source'):
        tt=[r for r in records if r['task']==task]
        if tt:
            alignment[task]={label:_basic([r for r in tt if (r['gold_events']['source']==r['gold_events']['support'])==equal],br)
                             for label,equal in (('same_target_event',True),('different_target_events',False))}
    return {'metrics_version':VERSION,'n_rows':len(rows),'baseline_compared':baseline is not None,
      'groups':groups,'target_alignment':alignment,'source_intrusion':_intrusion(records),
      'invariance':_invariance(records),'joint':_joint(records,br),
      'bootstrap':{'draws':BOOTSTRAP_DRAWS,'seed':BOOTSTRAP_SEED,'unit':'base scenario; family then base resampling',
                   'paired_draws_shared':True,'training_seeds_pooled':False},
      'limitations':['Rows, contexts, answer orders and question variants are not independent scenarios.',
                     'Few grammar families limit generalization of bootstrap confidence intervals.',
                     'Zero observed/bootstrap harm is supplemented by a one-sided 95% Wilson bound over eligible bases; this assumes conditionally independent bases and is not a family-level guarantee.',
                     'All self/cross groups use target experience/source gold equality; dataset condition is retained internally only as global_permutation_condition.',
                     'Source intrusion uses target experience/source gold inequality, independent of the context-wide condition label.',
                     'Generic bootstrap families are the three shared object_storage templates; generic novelty is objects/locations, not unseen grammar.']}


def contrast(rows,leftpred,rightpred,task,metric='correct',subset_ids=None):
    """Paired left-minus-right estimate/CI on aligned IDs, with common draws.

    Supported metrics: correct/accuracy, invalid, tie, mass, owner_intrusion,
    owner_intrusion_given_wrong. Source intrusion denominators exclude aligned
    source/experience gold. ``subset_ids`` is a set/list of original row IDs.
    """
    wanted=set(subset_ids) if subset_ids is not None else None
    selected=[r for r in rows if (task is None or r['task']==task) and (wanted is None or r['id'] in wanted)]
    if metric.startswith('owner_intrusion'):
        selected=[r for r in selected if r['task']=='source' and r['gold_events']['source']!=r['gold_events']['support']]
    left=_records(selected,leftpred);right=_records(selected,rightpred)
    aliases={'correct':'_correct','accuracy':'_correct','invalid':'_invalid','tie':'_tie','mass':'_mass',
             'owner_intrusion':'_owner_intrusion','owner_intrusion_given_wrong':'_owner_intrusion'}
    if metric not in aliases:raise ValueError(metric)
    field=aliases[metric];conditional=metric=='owner_intrusion_given_wrong'
    ln=[r[field] for r in left];rn=[r[field] for r in right]
    ld=[not r['_correct'] for r in left] if conditional else np.ones(len(left))
    rd=[not r['_correct'] for r in right] if conditional else np.ones(len(right))
    lrate=_ratio(left,ln,ld);rrate=_ratio(right,rn,rd)
    base={'task':task,'metric':metric,'direction':'left_minus_right','n_rows':len(selected),'left':lrate,'right':rrate}
    if not selected or not lrate['denominator'] or not rrate['denominator']:
        return dict(base,estimate=None,ci95=[None,None],upper95=None,valid_bootstrap_draws=0)
    signature,an,ad=_aggregate(left,ln,ld);other,bn,bd=_aggregate(right,rn,rd);assert signature==other
    weights=_draw_weights(signature);ads=weights@ad;bds=weights@bd;valid=(ads>0)&(bds>0)
    values=(weights@an)[valid]/ads[valid]-(weights@bn)[valid]/bds[valid]
    return dict(base,estimate=lrate['estimate']-rrate['estimate'],ci95=np.quantile(values,[.025,.975]).tolist(),
                upper95=float(np.quantile(values,.95)),valid_bootstrap_draws=int(valid.sum()),
                n_bases=len(signature),n_families=len({f for _,f in signature}))


def self_check():
    import dataset as data
    rows=data.build_rows('dev');perfect=[];intrusions=[]
    for r in rows:
        p={'id':r['id'],'pred':r['correct_letter'],'strict_correct':True,'invalid':False,'tie':False,
           'logitsABC':[10. if c==r['correct_letter'] else 0. for c in 'ABC'],
           'mass':.99,'top_token_id':0,'pred_event_index':r['correct_event_index']}
        perfect.append(p);q=dict(p)
        if r['task']=='source' and r['gold_events']['support']!=r['gold_events']['source']:
            event=r['gold_events']['support'];letter='ABC'[r['option_event_indices'].index(event)]
            q.update(pred=letter,strict_correct=False,pred_event_index=event,logitsABC=[10. if c==letter else 0. for c in 'ABC'])
        intrusions.append(q)
    summary=summarize(rows,intrusions,perfect)
    assert summary['groups']['source']['accuracy']==1/3
    assert summary['groups']['source']['harm_rate']==2/3
    assert summary['groups']['support']['accuracy']==1
    assert summary['source_intrusion']['all_cross_rate']['estimate']==1
    assert summary['source_intrusion']['given_wrong_cross_rate']['estimate']==1
    assert summary['invariance']['source']['all_correct']['estimate']==0
    assert summary['invariance']['source']['same_valid_prediction']['estimate']==0
    assert summary['joint']['support_source']['accuracy']==1/3
    diff=contrast(rows,intrusions,perfect,'source')
    assert abs(diff['estimate']+2/3)<1e-12 and all(abs(x+2/3)<1e-12 for x in diff['ci95'])
    assert 0<summary['groups']['support']['base_any_harm_wilson_upper95']<.1
    # An unchanged, valid but always-wrong source answer cannot pass all-correct invariance.
    assert summary['invariance']['source']['complete_groups']==108
    return {'status':'PASS','rows':len(rows),'source_accuracy':1/3,'source_intrusion_cross':1.,
            'paired_source_gain':diff['estimate'],'known_answer_checks':11,'bootstrap_seed':BOOTSTRAP_SEED}


if __name__=='__main__':
    import json
    print(json.dumps(self_check(),ensure_ascii=False,indent=2,allow_nan=False))
