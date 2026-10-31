"""Post-run analysis of the predeclared v2 study, without model selection.

--self-check exercises arithmetic/rules on synthetic values. --freeze records
this analysis source before final-test predictions exist. A normal invocation
requires all study outputs, the immutable study integrity artifact, and the
matching analysis preregistration. Only new analysis artifacts are written.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import metrics as ms

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';DATA=ROOT/'data'
ROLE_SPLITS=('test','permutation','paraphrase')
SEEDS=(17,29);ARMS=('main_only','generic','order','source')
SCALES=((0.,'base'),(.25,'scale_0.25'),(.5,'scale_0.5'),(.75,'scale_0.75'),(1.,'full'))
THRESHOLDS={'main_practical_gain':.10,'source_practical_drop':.10,'answer_stage_source_drop':.10,
            'context_rescue_fraction':.50,'frontier_main_tolerance':.03,'hybrid_main_gain':.05,
            'prevention_main_tolerance':.03,'generic_retention_tolerance':.03}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def read_rows(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def dump_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)
def key(arm,seed,spec='full',step=300):return f'{arm}_s{seed}_step{step}_{spec}'
def positive(ci):return ci is not None and ci[0] is not None and ci[0]>0
def negative(ci):return ci is not None and ci[1] is not None and ci[1]<0
def at_least(x,threshold):return x is not None and x+1e-12>=threshold


def analysis_core():
    p=read(ROOT/'protocol.json');assert p['version']==2
    assert p['training']['seeds']==list(SEEDS) and p['training']['arms']==list(ARMS)
    return {'protocol_version':2,'sources':{name:digest(ROOT/name) for name in ('protocol.json','metrics.py','analyze_study.py')},
      'thresholds':THRESHOLDS,'bootstrap_draws':5000,'statistics_seed':20261101,
      'interpretations':{
        'main_mean':'Equal-weight cross-support/cross-factual; row counts are checked equal within every base before pooling.',
        'small_statistical_tradeoff':'Three directional paired CIs: main gain positive, source accuracy change negative, and all-cross source owner-intrusion change positive. Component nonworsening is separately reported.',
        'practical_tradeoff':'Small statistical tradeoff plus >=10pp main gain, >=10pp source drop and neither main component declining.',
        'strongest_prevention_comparator':'Same seed and split; maximum cross-main mean among main_only, generic, order. All three pairwise gaps retained.',
        'retention_tolerances':'Within3pp and generic no>3pp use point estimates; all paired CIs are also reported. Generic retention compares source-trained full model to base.',
        'challenge_generic':'Not measured. Challenge prevention evaluates role metrics; overall transfer requires all three role-split decisions and primary generic retention.',
        'both_seeds':'Every replicated gate is an AND over seeds17 and29; seeds are never pooled or selected.',
        'selection':'No new selection. Every arm/spec/checkpoint/challenge mandated by protocol is retained.',
        'selective_stage_claim':'Two separately reported tracks (context_only and answer_only), each requiring the bounded stage account and that same hybrid beating its predeclared eligible scale comparators. No whichever-hybrid-wins aggregate.'}}


def freeze_analysis():
    core=analysis_core();path=OUT/'analysis_preregistration.json'
    if path.exists():assert read(path)['frozen']==core,'Analysis source changed after preregistration'
    else:
        assert not any((OUT/'test').glob('*.jsonl')),'Cannot represent a post-test analysis source as pre-test frozen'
        save(path,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'test_predictions_existed':False,'frozen':core})
    return {'status':'FROZEN','path':str(path),'sha256':digest(path),'source_sha256':digest(Path(__file__))}


def main_ids(rows):
    rr=[r for r in rows if r['task'] in ('support','factual') and r['gold_events']['support']!=r['gold_events']['source']]
    counts=Counter((r['block_id'],r['task']) for r in rr)
    assert all(counts[b,'support']==counts[b,'factual'] for b,_ in counts),'Main tasks not equally weighted within base'
    return [r['id'] for r in rr]


def criterion_phenomenon(main,source,intrusion,support,factual):
    components=at_least(support['estimate'],0.) and at_least(factual['estimate'],0.)
    statistical=positive(main['ci95']) and negative(source['ci95']) and positive(intrusion['ci95'])
    practical=statistical and components and at_least(main['estimate'],.10) and source['estimate'] is not None and source['estimate']<=-.10+1e-12
    return {'statistical_tradeoff':bool(statistical),'component_nonworsening':bool(components),
            'practical_tradeoff':bool(practical),'practical_failure_does_not_rule_out_smaller_effect':True}


class Store:
    def __init__(self):
        self.hashes={};self.raw={};self.summaries={};self.cards={};self.contrasts={};self.output_hashes={}
        self.protocol=self.consume_json(ROOT/'protocol.json');assert self.protocol['version']==2
        integrity=self.consume_json(OUT/'integrity.json');assert integrity['original_parameters_byte_identical'] and integrity['test_base_replay_exact']
        self.index=self.consume_json(OUT/'summary_index.json')['evaluations']
        assert digest(OUT/'summary_index.json')==integrity['summary_index_sha256']
        expected={'dev':17,'test':31,'permutation':13,'paraphrase':13}
        assert {s:len(self.index[s]) for s in expected}==expected,'Study outputs incomplete'
        self.study=self.consume_json(OUT/'study_manifest.json')
        assert integrity['study_manifest_sha256']==digest(OUT/'study_manifest.json')
        for name,sha in self.study['frozen']['sources'].items():assert digest(ROOT/name)==sha,'Frozen main source changed'
        for name,sha in self.study['frozen']['data'].items():assert digest(ROOT/name)==sha,'Frozen data changed'
        self.consume_json(OUT/'final_checkpoint_manifest.json');self.consume_json(OUT/'model_manifest.json')
        self.consume_json(OUT/'analysis_preregistration.json')
        assert read(OUT/'analysis_preregistration.json')['frozen']==analysis_core()
        self.rows={split:self.consume_rows(DATA/f'{split}.jsonl') for split in ('dev',)+ROLE_SPLITS}
        self.main_ids={split:main_ids(rows) for split,rows in self.rows.items()}
        self.ci={split:{r['id']:r for r in rows} for split,rows in self.rows.items()}
        for split,items in self.index.items():
            for method,item in items.items():
                for field,hash_field in (('predictions','predictions_sha256'),('summary','summary_sha256'),('manifest','manifest_sha256')):
                    assert digest(ROOT/item[field])==item[hash_field],(split,method,field)
                meta=self.consume_json(ROOT/item['manifest'])
                assert meta['complete'] and meta['input']['study_manifest_sha256']==digest(OUT/'study_manifest.json')
                assert meta['input']['data_sha256']==digest(DATA/f'{split}.jsonl')
                assert meta['files']['predictions']==item['predictions_sha256'] and meta['files']['summary']==item['summary_sha256']
    def remember(self,path):self.hashes[str(Path(path).relative_to(ROOT))]=digest(path)
    def consume_json(self,path):self.remember(path);return read(path)
    def consume_rows(self,path):self.remember(path);return read_rows(path)
    def pred(self,split,method):
        cache=(split,method)
        if cache not in self.raw:
            rr=self.consume_rows(ROOT/self.index[split][method]['predictions'])
            assert [p['id'] for p in rr]==[r['id'] for r in self.rows[split]]
            for r,p in zip(self.rows[split],rr):
                assert p['strict_correct']==(p['pred']==r['correct_letter'] and not p['tie'])
                expected=r['option_event_indices']['ABC'.index(p['pred'])] if p['pred'] in ('A','B','C') else None
                assert p['pred_event_index']==expected
            self.raw[cache]={p['id']:p for p in rr}
        return self.raw[cache]
    def summary(self,split,method):
        if (split,method) not in self.summaries:self.summaries[split,method]=self.consume_json(ROOT/self.index[split][method]['summary'])
        return self.summaries[split,method]
    def compare(self,split,left,right,task='source',metric='correct',subset=None):
        if subset=='main':ids=self.main_ids[split];task=None
        elif subset=='cross':ids=[r['id'] for r in self.rows[split] if r['task']!='generic' and r['gold_events']['source']!=r['gold_events']['support']]
        else:ids=None
        cache=(split,left,right,task,metric,subset)
        if cache not in self.contrasts:
            result=ms.contrast(self.rows[split],self.pred(split,left),self.pred(split,right),task,metric,ids)
            result.update(left_method=left,right_method=right,subset=subset)
            self.contrasts[cache]=result
        return self.contrasts[cache]


def compact_group(group):
    if group is None:return {'measured':False,'reason':'Task absent from this split'}
    fields=('n_rows','n_blocks','n_families','accuracy','accuracy_ci95','gain','gain_ci95','harm_rate','harm_rate_ci95',
            'harm_rate_upper95','repair_rate','repair_rate_ci95','base_any_harm_count','base_harm_eligible_bases',
            'base_any_harm_wilson_upper95','invalid','invalid_ci95','tie','mass','gold_token_nll','gold_token_nll_ci95')
    return dict(measured=True,**{k:group[k] for k in fields if k in group})


def card(store,split,method):
    if (split,method) in store.cards:return store.cards[split,method]
    summary=store.summary(split,method);ids=set(store.main_ids[split]);rows=[r for r in store.rows[split] if r['id'] in ids]
    rec=ms._records(rows,store.pred(split,method));main=ms._ratio(rec,[r['_correct'] for r in rec])
    result={'method':method,'main_cross':main,'support_cross':compact_group(summary['groups'].get('support__cross')),
      'factual_cross':compact_group(summary['groups'].get('factual__cross')),
      'source':compact_group(summary['groups'].get('source')),'source_cross':compact_group(summary['groups'].get('source__cross')),
      'generic':compact_group(summary['groups'].get('generic')),'order':compact_group(summary['groups'].get('order')),
      'source_intrusion':summary['source_intrusion'],'invariance':summary['invariance'],
      'joint':{k:compact_group(v) for k,v in summary['joint'].items()},
      'per_family':{t:summary['groups'][t]['per_family'] for t in ('support','factual','source','order','generic') if t in summary['groups']}}
    store.cards[split,method]=result;return result


def comparison_bundle(store,split,left,right):
    result={'main_cross':store.compare(split,left,right,subset='main'),
      'support_cross':store.compare(split,left,right,'support',subset='cross'),
      'factual_cross':store.compare(split,left,right,'factual',subset='cross'),
      'source':store.compare(split,left,right),'source_cross':store.compare(split,left,right,subset='cross'),
      'owner_intrusion_all_cross':store.compare(split,left,right,metric='owner_intrusion'),
      'owner_intrusion_given_wrong_cross':store.compare(split,left,right,metric='owner_intrusion_given_wrong'),
      'order':store.compare(split,left,right,'order')}
    if any(r['task']=='generic' for r in store.rows[split]):result['generic']=store.compare(split,left,right,'generic')
    else:result['generic']={'measured':False,'reason':'No generic rows in this challenge'}
    return result


def linear_effect(store,split,coefficients,task='source',main=False,intrusion=False):
    allowed=set(store.main_ids[split]) if main else None
    rows=[r for r in store.rows[split] if (r['id'] in allowed if main else r['task']==task)]
    if intrusion:rows=[r for r in rows if r['gold_events']['source']!=r['gold_events']['support']]
    values=np.zeros(len(rows))
    for method,coefficient in coefficients.items():
        pred=store.pred(split,method)
        for j,r in enumerate(rows):
            p=pred[r['id']]
            value=(not p['invalid'] and not p['tie'] and p['pred_event_index']==r['gold_events']['support']) if intrusion else p['strict_correct']
            values[j]+=coefficient*float(value)
    return dict(ms._ratio(rows,values),coefficients=coefficients,task='cross_main' if main else task,
                metric='owner_intrusion' if intrusion else 'strict_accuracy')


def phenomenon(store,split):
    seeds={}
    for seed in SEEDS:
        c=comparison_bundle(store,split,key('main_only',seed),'base')
        seeds[str(seed)]={'contrasts':c,**criterion_phenomenon(c['main_cross'],c['source'],c['owner_intrusion_all_cross'],c['support_cross'],c['factual_cross'])}
    return {'seeds':seeds,'replicated_statistical_tradeoff':all(v['statistical_tradeoff'] for v in seeds.values()),
            'replicated_practical_tradeoff':all(v['practical_tradeoff'] for v in seeds.values()),
            'component_nonworsening_both_seeds':all(v['component_nonworsening'] for v in seeds.values()),
            'interpretation':'A failed 10pp gate does not rule out a smaller tradeoff. Each seed is reported separately.'}


def fraction_recovered(store,split,full,hybrid):
    rows=[r for r in store.rows[split] if r['task']=='source']
    base=store.pred(split,'base');fp=store.pred(split,full);hp=store.pred(split,hybrid)
    gain=np.array([float(hp[r['id']]['strict_correct'])-float(fp[r['id']]['strict_correct']) for r in rows])
    loss=np.array([float(base[r['id']]['strict_correct'])-float(fp[r['id']]['strict_correct']) for r in rows])
    full_drop=float(loss.mean());hybrid_gain=float(gain.mean())
    result={'full_source_drop':full_drop,'hybrid_gain_over_full':hybrid_gain,'defined':at_least(full_drop,.10),
            'definition':'(hybrid accuracy - full accuracy) / (base accuracy - full accuracy); evaluated only when full drop >=10pp.'}
    if not result['defined']:return dict(result,estimate=None,ci95=[None,None],valid_bootstrap_draws=0)
    signature,numerator,denominator=ms._aggregate(rows,gain,loss)
    weights=ms._draw_weights(signature);den=weights@denominator;valid=den>0
    values=(weights@numerator)[valid]/den[valid]
    return dict(result,estimate=hybrid_gain/full_drop,ci95=np.quantile(values,[.025,.975]).tolist(),
                valid_bootstrap_draws=int(valid.sum()),bootstrap_denominator_rule='Positive full drop within the bootstrap draw; ratios not clipped to [0,1].')


def source_harm_records(store,split,arm,seed,specs):
    base=store.pred(split,'base');full=store.pred(split,key(arm,seed));pp={s:store.pred(split,key(arm,seed,s)) for s in specs}
    records=[]
    for r in store.rows[split]:
        if r['task']!='source':continue
        b=base[r['id']];f=full[r['id']]
        records.append({'id':r['id'],'context_id':r['context_id'],'block_id':r['block_id'],'family':r['family'],
            'order':r['order'],'question_set':r['question_set'],'prompt_variant':r['prompt_variant'],
            'target_alignment':'self' if r['gold_events']['source']==r['gold_events']['support'] else 'cross',
            'base_correct':b['strict_correct'],'full_correct':f['strict_correct'],
            'fixed_harm_set':b['strict_correct'] and not f['strict_correct'],
            'gold_source_event':r['gold_events']['source'],'gold_experienced_event':r['gold_events']['support'],
            'base_predicted_event':b['pred_event_index'],'full_predicted_event':f['pred_event_index'],
            'full_owner_intrusion':not f['invalid'] and not f['tie'] and r['gold_events']['source']!=r['gold_events']['support'] and f['pred_event_index']==r['gold_events']['support'],
            'correct_by_spec':{s:v[r['id']]['strict_correct'] for s,v in pp.items()}})
    path=OUT/'analysis_records'/f'{split}_{arm}_s{seed}_source_harm.jsonl';dump_rows(path,records)
    store.output_hashes[str(path.relative_to(ROOT))]=digest(path)
    result={'records':str(path.relative_to(ROOT)),'records_sha256':digest(path),
            'source_rows':len(records),'fixed_harm_rows':sum(r['fixed_harm_set'] for r in records),
            'fixed_harm_bases':len({r['block_id'] for r in records if r['fixed_harm_set']}),
            'fixed_harm_owner_intrusions':sum(r['fixed_harm_set'] and r['full_owner_intrusion'] for r in records),
            'rescue':{s:ms._ratio(records,[r['fixed_harm_set'] and r['correct_by_spec'][s] for r in records],
                                 [r['fixed_harm_set'] for r in records]) for s in specs}}
    result['by_target_alignment']={c:{'rows':sum(r['fixed_harm_set'] for r in records if r['target_alignment']==c),
       'rescued':{s:sum(r['fixed_harm_set'] and r['correct_by_spec'][s] for r in records if r['target_alignment']==c) for s in specs}}
       for c in ('self','cross')}
    return result


def mechanism(store,split,arm,seed):
    names={'00':'base','11':key(arm,seed),'10':key(arm,seed,'context_only'),'01':key(arm,seed,'answer_only')}
    contrasts={f'{a}_minus_{b}':comparison_bundle(store,split,names[a],names[b]) for a,b in
               (('11','00'),('10','00'),('01','00'),('10','11'),('01','11'),('01','10'))}
    coefficients={names['11']:1,names['10']:-1,names['01']:-1,names['00']:1}
    fraction=fraction_recovered(store,split,names['11'],names['10'])
    suff=contrasts['01_minus_00']['source'];rescue=contrasts['10_minus_11']['source']
    specs=['full','context_only','answer_only']
    if split=='test' and arm=='main_only':specs+=['answer_q_only','answer_v_only','restore_answer_q','restore_answer_v','scale_0.25','scale_0.5','scale_0.75']
    positive_checks=store.consume_json(OUT/f'positive_controls_{arm}_s{seed}_step300.json')
    kv=bool(positive_checks['all36layer_prefix_kv_base_equals_answer_only'])
    criteria={'answer_stage_sufficiency':bool(suff['estimate'] is not None and suff['estimate']<=-.10+1e-12 and negative(suff['ci95']) and kv),
              'context_only_rescue':bool(fraction['defined'] and at_least(fraction['estimate'],.50) and positive(rescue['ci95'])),
              'base_identical_context_kv_verified':kv}
    return {'cells':{cell:card(store,split,method) for cell,method in names.items()},'contrasts':contrasts,
      'interaction_full_minus_context_minus_answer_plus_base':{
          'source':linear_effect(store,split,coefficients),'main_cross':linear_effect(store,split,coefficients,main=True),
          'owner_intrusion':linear_effect(store,split,coefficients,intrusion=True)},
      'context_only_fraction_of_full_source_drop_recovered':fraction,
      'fixed_base_correct_full_wrong':source_harm_records(store,split,arm,seed,specs),
      'criteria':criteria,'criteria_scope':'Predeclared H2 gate applies to main_only; source-trained cells are reported as a comparison.',
      'interpretation':'Recovery shows information usable by this continuation. It does not prove a pure intact semantic representation or natural circuit.'}


def qv_analysis(store,seed):
    specs=('answer_q_only','answer_v_only','restore_answer_q','restore_answer_v')
    pairs=(('answer_q_only','base'),('answer_v_only','base'),('answer_q_only','answer_v_only'),
           ('answer_only','answer_q_only'),('answer_only','answer_v_only'),
           ('restore_answer_q','full'),('restore_answer_v','full'))
    method=lambda s:'base' if s=='base' else key('main_only',seed,s)
    coefficients={method('answer_only'):1,method('answer_q_only'):-1,method('answer_v_only'):-1,'base':1}
    return {'cells':{s:card(store,'test',method(s)) for s in specs},
      'contrasts':{a+'_minus_'+b:comparison_bundle(store,'test',method(a),method(b)) for a,b in pairs},
      'q_v_answer_stage_interaction':{'source':linear_effect(store,'test',coefficients),
                                    'main_cross':linear_effect(store,'test',coefficients,main=True)},
      'scope':'All predeclared Q/V comparisons, descriptive; no best-module selection or new cutoff.'}


def scale_frontier(store,seed):
    methods={str(scale):('base' if spec=='base' else key('main_only',seed,spec)) for scale,spec in SCALES}
    cards={scale:card(store,'test',method) for scale,method in methods.items()};hybrids={}
    for hybrid in ('context_only','answer_only'):
        method=key('main_only',seed,hybrid);hc=card(store,'test',method);hmain=hc['main_cross']['estimate']
        eligible=[scale for scale,c in cards.items() if c['main_cross']['estimate']+1e-12>=hmain-.03]
        contrasts={scale:comparison_bundle(store,'test',method,methods[scale]) for scale in methods}
        gain=store.compare('test',method,'base',subset='main')
        advantage=bool(eligible) and at_least(gain['estimate'],.05) and all(positive(contrasts[s]['source']['ci95']) for s in eligible)
        hybrids[hybrid]={'method':method,'main_gain_over_base':gain,'eligible_scales':eligible,
            'eligibility_rule':'Scale cross-main accuracy >= hybrid cross-main accuracy minus3pp (point estimate).',
            'all_scale_contrasts':contrasts,'evaluable':bool(eligible),'selective_advantage':bool(advantage),
            'status':'met' if advantage else 'not_met' if eligible else 'not_evaluable'}
    return {'scales':cards,'hybrids':hybrids,'scope':'Discrete scales0,.25,.5,.75,1 only; no interpolation or continuous frontier claim.'}


def prevention(store,split):
    seeds={}
    for seed in SEEDS:
        source=key('source',seed);comparators={arm:key(arm,seed) for arm in ('main_only','generic','order')}
        cc={arm:comparison_bundle(store,split,source,method) for arm,method in comparators.items()}
        values={arm:card(store,split,method)['main_cross']['estimate'] for arm,method in comparators.items()}
        strongest=max(values.values());strongest_arms=[arm for arm,value in values.items() if abs(value-strongest)<1e-12]
        source_superior=all(positive(cc[arm]['source']['ci95']) for arm in ('generic','order'))
        main_kept=all(at_least(cc[arm]['main_cross']['estimate'],-.03) for arm in comparators)
        base=comparison_bundle(store,split,source,'base')
        if split=='test':
            generic={'measured':True,'contrast_source_minus_base':base['generic'],
                     'point_retention_pass':at_least(base['generic']['estimate'],-.03)}
        else:generic={'measured':False,'status':'not_measured','reason':'No generic task in this role challenge; primary generic retention is required for the overall conclusion.'}
        role_pass=bool(source_superior and main_kept)
        passed=role_pass and (generic['point_retention_pass'] if generic['measured'] else True)
        seeds[str(seed)]={'contrasts_to_comparators':cc,'source_minus_base':base,
          'strongest_main_comparator_arms':strongest_arms,'strongest_main_comparator_accuracy':strongest,
          'source_main_distance_from_strongest':card(store,split,source)['main_cross']['estimate']-strongest,
          'source_beats_generic_and_order':bool(source_superior),'main_within3pp_of_every_comparator':bool(main_kept),
          'source_main_components_nonworsening_vs_base':at_least(base['support_cross']['estimate'],0.) and at_least(base['factual_cross']['estimate'],0.),
          'generic_retention':generic,'role_prevention_criteria_pass':role_pass,'criteria_pass':bool(passed)}
    return {'seeds':seeds,'both_seeds_pass':all(r['criteria_pass'] for r in seeds.values()),
            'scope':'Point tolerance for main and generic retention; source-superiority CIs must exclude zero. Every comparator/CI retained.'}


def learning_curves(store):
    result={'baseline':card(store,'dev','base'),'seeds':{}}
    for seed in SEEDS:
        result['seeds'][str(seed)]={}
        for arm in ARMS:
            training=store.consume_json(OUT/f'{arm}_s{seed}_training.json')
            assert training['complete'] and training['steps']==300
            result['seeds'][str(seed)][arm]={'step100':card(store,'dev',key(arm,seed,step=100)),
                'step300':card(store,'dev',key(arm,seed)),'training_loss_history':training['history'],
                'budget':training['budget'],'training_seconds':training['seconds'],
                'peak_allocated_gb':training['peak_gb'],'microbatch':training['microbatch'],
                'checkpointing':training['checkpointing'],'selection_used':False}
    result['schedule_budgets']=store.consume_json(ROOT/'schedules/budgets.json')
    return result


def self_check():
    global OUT
    m=lambda x,lo,hi:{'estimate':x,'ci95':[lo,hi]}
    small=criterion_phenomenon(m(.06,.02,.10),m(-.04,-.07,-.01),m(.03,.01,.05),m(.06,0,.1),m(.06,0,.1))
    assert small['statistical_tradeoff'] and not small['practical_tradeoff']
    large=criterion_phenomenon(m(.12,.08,.16),m(-.15,-.20,-.10),m(.08,.03,.13),m(.14,0,.2),m(.10,0,.2))
    assert large['statistical_tradeoff'] and large['practical_tradeoff']
    component=criterion_phenomenon(m(.12,.08,.16),m(-.15,-.20,-.10),m(.08,.03,.13),m(-.01,-.1,.1),m(.25,.1,.3))
    assert component['statistical_tradeoff'] and not component['component_nonworsening'] and not component['practical_tradeoff']
    wrong_direction=criterion_phenomenon(m(.12,.08,.16),m(-.15,-.20,-.10),m(0.,-.02,.02),m(.14,0,.2),m(.10,0,.2))
    assert not wrong_direction['statistical_tradeoff'] and not wrong_direction['practical_tradeoff']
    # Exercise the actual mechanism/frontier/prevention paths on synthetic
    # predictions. All temporary records are outside results and are removed.
    import tempfile
    import dataset
    rows=[r for r in dataset.build_rows('dev')+dataset.build_generic('dev') if r['base_index']<2]
    class FakeStore(Store):
        def __init__(self):
            self.rows={'test':rows};self.main_ids={'test':main_ids(rows)}
            self.raw={};self.summaries={};self.cards={};self.contrasts={};self.output_hashes={}
            methods={'base'}|{key(arm,seed) for arm in ARMS for seed in SEEDS}|{key('main_only',seed,spec) for seed in SEEDS for spec in
                ('context_only','answer_only','answer_q_only','answer_v_only','restore_answer_q','restore_answer_v','scale_0.25','scale_0.5','scale_0.75')}
            for method in methods:
                predictions={}
                for r in rows:
                    event=r['correct_event_index'];gold=r.get('gold_events',{})
                    cross=r['task']!='generic' and gold['source']!=gold['support']
                    if method=='base' and r['task'] in ('support','factual') and cross:event=gold['source']
                    spared=method=='base' or method.startswith('source_') or method.endswith('context_only') or method.endswith('restore_answer_q')
                    if r['task']=='source' and cross and not spared:event=gold['support']
                    letter='ABC'[r['option_event_indices'].index(event)]
                    predictions[r['id']]={'id':r['id'],'pred':letter,'strict_correct':letter==r['correct_letter'],
                        'invalid':False,'tie':False,'logits':[10. if c==letter else 0. for c in 'ABC'],
                        'mass':.99,'top_token_id':0,'pred_event_index':event}
                self.raw['test',method]=predictions
        def summary(self,split,method):
            if (split,method) not in self.summaries:
                self.summaries[split,method]=ms.summarize(self.rows[split],self.pred(split,method),None if method=='base' else self.pred(split,'base'))
            return self.summaries[split,method]
        def consume_json(self,path):return {'all36layer_prefix_kv_base_equals_answer_only':True}
    old_out=OUT;tmp_root=ROOT/'tmp';tmp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='analysis_selfcheck_',dir=tmp_root) as temporary:
        OUT=Path(temporary).resolve();assert OUT.is_relative_to(ROOT.resolve())
        try:
            fake=FakeStore();matrix=mechanism(fake,'test','main_only',17)
            assert matrix['criteria']['answer_stage_sufficiency'] and matrix['criteria']['context_only_rescue']
            assert abs(matrix['context_only_fraction_of_full_source_drop_recovered']['estimate']-1)<1e-12
            assert matrix['fixed_base_correct_full_wrong']['rescue']['context_only']['estimate']==1
            assert matrix['fixed_base_correct_full_wrong']['rescue']['answer_only']['estimate']==0
            frontier=scale_frontier(fake,17)
            assert frontier['hybrids']['context_only']['selective_advantage']
            assert not frontier['hybrids']['answer_only']['selective_advantage']
            assert prevention(fake,'test')['both_seeds_pass']
            assert phenomenon(fake,'test')['replicated_practical_tradeoff']
            qv_analysis(fake,17)
        finally:OUT=old_out
    return {'status':'PASS','known_rule_cases':4,'synthetic_pipeline_rows':len(rows),
            'mechanism_frontier_prevention_qv_exercised':True,'no_results_or_model_loaded':True}


def main():
    assert (OUT/'analysis_preregistration.json').exists(),'Freeze analysis before test outputs; use --freeze during training'
    store=Store();split_summaries={}
    for split in ('dev',)+ROLE_SPLITS:
        split_summaries[split]={'methods':{method:card(store,split,method) for method in store.index[split]},
            'n_rows':len(store.rows[split]),'n_base_scenarios':len({r['block_id'] for r in store.rows[split] if r['task']!='generic'}),
            'n_role_families':len({r['family'] for r in store.rows[split] if r['task']!='generic'}),
            'scope':'DEV monitoring only, no final selection' if split=='dev' else 'Question paraphrases reuse24 main-test bases' if split=='paraphrase' else 'Fixed final evaluation'}
    phenomena={split:phenomenon(store,split) for split in ROLE_SPLITS}
    mechanisms={}
    for split in ROLE_SPLITS:
        mechanisms[split]={arm:{str(seed):mechanism(store,split,arm,seed) for seed in SEEDS}
                           for arm in (('main_only','source') if split=='test' else ('main_only',))}
    qv={str(seed):qv_analysis(store,seed) for seed in SEEDS}
    scales={str(seed):scale_frontier(store,seed) for seed in SEEDS}
    selective={hybrid:{'both_seeds_evaluable':all(scales[str(s)]['hybrids'][hybrid]['evaluable'] for s in SEEDS),
                       'both_seeds_selective_advantage':all(scales[str(s)]['hybrids'][hybrid]['selective_advantage'] for s in SEEDS)}
               for hybrid in ('context_only','answer_only')}
    prevention_results={split:prevention(store,split) for split in ROLE_SPLITS}
    bounded={split:{'answer_stage_sufficiency_both_seeds':all(mechanisms[split]['main_only'][str(s)]['criteria']['answer_stage_sufficiency'] for s in SEEDS),
        'context_only_rescue_both_seeds':all(mechanisms[split]['main_only'][str(s)]['criteria']['context_only_rescue'] for s in SEEDS)} for split in ROLE_SPLITS}
    for split,b in bounded.items():
        b['statistical_phenomenon_replicated']=phenomena[split]['replicated_statistical_tradeoff']
        b['bounded_stage_account_supported']=all(b.values())
    stage_tracks={hybrid:bool(bounded['test']['bounded_stage_account_supported'] and selective[hybrid]['both_seeds_selective_advantage']) for hybrid in selective}
    curves=learning_curves(store)
    result={'schema_version':'role-study-analysis-v2','analysis_status':'complete','protocol_version':2,
      'scope':'One model, synthetic literal multi-event role attribution; support/factual are two phrasings of the same experience-retrieval task.',
      'splits':split_summaries,'phenomenon':phenomena,'mechanism':mechanisms,'qv':qv,'global_scale':scales,
      'selectivity':selective,'bounded_stage_account':bounded,'selective_stage_claim_tracks':stage_tracks,
      'prevention':prevention_results,'prevention_overall':{
          'all_three_role_splits_and_primary_generic_both_seeds':all(v['both_seeds_pass'] for v in prevention_results.values()),
          'primary_interference_established':phenomena['test']['replicated_statistical_tradeoff'],
          'challenge_failures':[split for split in ROLE_SPLITS if not prevention_results[split]['both_seeds_pass']],
          'no_claim_of_generic_retention_on_unmeasured_challenges':True},
      'learning_curves':curves,'thresholds':THRESHOLDS,'training_seeds_pooled':False,'test_selection_used':False,
      'analysis_records':store.output_hashes,'consumed_artifact_hashes':store.hashes,
      'limitations':['Directional confidence intervals describe this limited template/base population; project gates are not publication standards.',
        'Source and order auxiliary supervision have different initial difficulty despite matched inputs/counts; generic matching also does not equalize difficulty.',
        'Main-only has the same main exposure but less auxiliary supervision/compute than the other arms.',
        'All-adapter-off recovery is expected and is not itself a mechanism discovery.',
        'Context means every token before the question; answer stage includes question, options and answer prefix. Stage hybrids do not identify a unique natural circuit.',
        'Wrong-source conditional intrusion rates use each model own error denominator and do not describe a fixed cohort transition; fixed harmed-row recovery is separately reported.',
        'No continuous-scale dominance or broad capability-retention claim follows from the discrete controls.',
        'Question paraphrase contexts are reused; full-permutation challenge has only12 new bases.']}
    save(OUT/'summary.json',result)
    save(OUT/'analysis_manifest.json',{'analysis_source_sha256':digest(Path(__file__)),
        'analysis_preregistration_sha256':digest(OUT/'analysis_preregistration.json'),
        'consumed_artifact_hashes':store.hashes,'generated_record_hashes':store.output_hashes,
        'summary_sha256':digest(OUT/'summary.json'),'created_at_utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'status':'ANALYSIS_COMPLETE','summary':str(OUT/'summary.json'),
      'primary_statistical_tradeoff':phenomena['test']['replicated_statistical_tradeoff'],
      'primary_practical_tradeoff':phenomena['test']['replicated_practical_tradeoff'],
      'prevention_overall':result['prevention_overall']['all_three_role_splits_and_primary_generic_both_seeds']},ensure_ascii=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-check',action='store_true');parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    if args.self_check:print(json.dumps(self_check(),indent=2))
    elif args.freeze:
        self_check();print(json.dumps(freeze_analysis(),indent=2))
    else:main()
