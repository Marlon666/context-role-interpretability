"""Independent raw-array recomputation of the frozen context-study analysis."""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from verify_context_training import metrics, cross_entropy, auc, compare, sha, METHODS

ROOT = Path(__file__).resolve().parent
SEEDS = (17,29,43)
ARMS = ('initial','main_only','true_correspondence','shuffled_correspondence')
POLICIES = ('random','hard')
COMPARISONS = (('true_correspondence','main_only'),('true_correspondence','shuffled_correspondence'),
               ('true_correspondence','initial'),('main_only','initial'),('shuffled_correspondence','initial'))


class E:
    def __init__(self, value, draws): self.value=float(value); self.draws=np.asarray(draws,dtype=np.float64)
    def __sub__(self, other): return E(self.value-other.value,self.draws-other.draws)
    def __neg__(self): return E(-self.value,-self.draws)
    def json(self): return {'estimate':self.value,'ci95':np.quantile(self.draws,[.025,.975]).tolist()}


def avg(xs):
    xs=list(xs); return E(np.mean([x.value for x in xs]),np.mean([x.draws for x in xs],axis=0))


class Bank:
    def __init__(self, units):
        self.units=list(map(str,units)); self.unique=sorted(set(self.units))
        index={s:i for i,s in enumerate(self.unique)}; n=len(index)
        counts=np.random.default_rng(20261105).multinomial(n,np.ones(n)/n,size=5000)
        self.weights=counts[:,[index[u] for u in self.units]].astype(np.float64)
        self.denom=self.weights.sum(1)
    def mean(self,x):
        x=np.asarray(x,dtype=np.float64); return E(x.mean(),self.weights@x/self.denom)
    def metadata(self):
        return {'n_rows':len(self.units),'n_units':len(self.unique),'draws':5000,'seed':20261105,
                'method':'NumPy default_rng.multinomial(n_units, uniform, size=draws); expand counts to all rows; preserve paired models',
                'unit_order':self.unique,'row_unit_order':self.units}


class Natural:
    def __init__(self, rows, logits, bank):
        self.rows=rows; self.bank=bank; self.logits=np.asarray(logits,dtype=np.float64)
        self.y=np.array([r['label'] for r in rows]); margin=self.logits[:,1]-self.logits[:,0]
        self.pred=margin>0; self.correct=self.pred==self.y
        self.ce=cross_entropy(self.y,self.logits)
        counts=np.stack([(self.y==y)&(self.pred==p) for y,p in ((0,0),(0,1),(1,0),(1,1))],axis=1).astype(float)
        boot=bank.weights@counts
        tn,fp,fn,tp=boot.T; d0=2*tn+fp+fn; d1=2*tp+fp+fn
        f0=np.divide(2*tn,d0,out=np.zeros_like(tn),where=d0>0)
        f1=np.divide(2*tp,d1,out=np.zeros_like(tp),where=d1>0)
        self.point=metrics(self.y,self.logits)
        self.stats={'macro_f1':E(self.point['macro_f1'],(f0+f1)/2),'accuracy':bank.mean(self.correct),
                    'cross_entropy':bank.mean(self.ce),'gold_logit_margin':bank.mean(margin*(2*self.y-1))}
    def json(self):
        return {'n':len(self.rows),'n_source_groups':len(self.bank.unique),**{k:v.json() for k,v in self.stats.items()},
                'auc':self.point['auc'],'per_class_f1':self.point['per_class_f1'],
                'ties':int((self.logits[:,0]==self.logits[:,1]).sum()),'predicted_positive_rate':float(self.pred.mean())}


class Quartet:
    def __init__(self, quartets, scores, banks):
        self.q=quartets; self.scores=np.asarray(scores,dtype=np.float64).reshape(-1,4); self.stats={}; self.I={}
        for p in POLICIES:
            x=self.scores[[i for i,q in enumerate(quartets) if q['policy']==p]]
            inter=x[:,0]+x[:,3]-x[:,1]-x[:,2]; self.I[p]=inter
            self.stats[p]={'quartet_accuracy':banks[p].mean((inter>0)+.5*(inter==0)),
                           'mean_interaction':banks[p].mean(inter),'tie_rate':banks[p].mean(inter==0)}
    def json(self,head='membership'):
        out={}
        for p in POLICIES:
            values=self.scores[[i for i,q in enumerate(self.q) if q['policy']==p]]
            out[p]={'n_quartets':len(values),'n_rows':4*len(values),**{k:e.json() for k,e in self.stats[p].items()},
                    'row_auc':auc(np.tile([1,0,0,1],len(values)),values.ravel()),'ties':int((self.I[p]==0).sum()),
                    'interpretation':'Observed-dialogue provenance, not semantic fit or empathy' if head=='membership' else 'Descriptive original-pair preference and nonadditivity of empathy output; NOT empathy correctness'}
        return out


def natural_diff(left,right):
    harm=right.correct&~left.correct; rescue=~right.correct&left.correct
    return {'direction':'left minus right; harm is right-correct to left-wrong',
            'metrics':{k:(left.stats[k]-right.stats[k]).json() for k in left.stats},
            'harm':{**left.bank.mean(harm).json(),'count':int(harm.sum())},
            'rescue':{**left.bank.mean(rescue).json(),'count':int(rescue.sum())}}


def natural_contrast(left,right):
    return {'seeds':{str(s):natural_diff(left[s],right[s]) for s in SEEDS},
            'fixed_seed_mean':{k:avg(left[s].stats[k]-right[s].stats[k] for s in SEEDS).json() for k in left[17].stats},
            'fixed_seed_harm':avg(left[s].bank.mean(right[s].correct&~left[s].correct) for s in SEEDS).json(),
            'fixed_seed_rescue':avg(left[s].bank.mean(~right[s].correct&left[s].correct) for s in SEEDS).json(),
            'scope':'Mean of three fixed fitted runs; bootstrap data groups, not the population of training seeds'}


def qcontrast(left,right):
    return {p:{'seeds':{str(s):(left[s].stats[p]['quartet_accuracy']-right[s].stats[p]['quartet_accuracy']).json() for s in SEEDS},
               'fixed_seed_mean':avg(left[s].stats[p]['quartet_accuracy']-right[s].stats[p]['quartet_accuracy'] for s in SEEDS).json(),
               'direction':'left minus right quartet assignment accuracy, within this policy only'} for p in POLICIES}


def effects(clean,altered):
    harm=clean.correct&~altered.correct; rescue=~clean.correct&altered.correct
    return {'ce_cost':(altered.stats['cross_entropy']-clean.stats['cross_entropy']).json(),
            'macro_f1_loss':(clean.stats['macro_f1']-altered.stats['macro_f1']).json(),
            'accuracy_loss':(clean.stats['accuracy']-altered.stats['accuracy']).json(),
            'gold_margin_decrease':(clean.stats['gold_logit_margin']-altered.stats['gold_logit_margin']).json(),
            'correct_to_wrong':{'count':int(harm.sum()),**clean.bank.mean(harm).json()},
            'wrong_to_correct':{'count':int(rescue.sum()),**clean.bank.mean(rescue).json()}}


def verify_analysis(a,protocol,causal,data,raw,mechanism):
    saved=a.read(ROOT/'results/analysis_summary.json'); freeze=a.read(ROOT/'analysis_freeze.json')
    for name,expected in freeze['sources'].items(): a.file(ROOT/name,expected,'analysis frozen source/'+name)
    start=a.read(ROOT/'results/evaluation_start.json')
    a.check(datetime.fromisoformat(freeze['frozen_utc']).timestamp()<start['epoch'],'analysis frozen before new final evaluation')
    a.equal(saved['analysis_source_sha256'],freeze['sources']['analyze_results.py'],'analysis source digest')
    for path,expected in saved['consumed_hashes'].items(): a.file(path,expected,'analysis consumed/'+path)
    a.equal(freeze['bootstrap_draws'],5000,'analysis 5000 draws'); a.equal(freeze['bootstrap_seed'],20261105,'analysis seed')
    banks={s:Bank([r['group'] for r in data[s]['natural']]) for s in ('val','test')}
    qbanks={s:{p:Bank([q['id'] for q in data[s]['quartets'] if q['policy']==p]) for p in POLICIES} for s in ('val','test')}
    for s in banks:
        compare(a,saved['statistics']['natural'][s],banks[s].metadata(),'bootstrap/natural/'+s)
        for p in POLICIES: compare(a,saved['statistics']['quartets'][s][p],qbanks[s][p].metadata(),'bootstrap/quartets/'+s+'/'+p)
    natural={}; quartet={}
    for split in ('val','test'):
        natural[split]={};quartet[split]={}
        for arm in ARMS:
            for seed in SEEDS:
                tag=f'{arm}_s{seed}'
                n=Natural(data[split]['natural'],raw[tag][split]['natural']['empathy'],banks[split]);natural[split][tag]=n
                compare(a,saved['natural'][split][tag],n.json(),'natural/'+split+'/'+tag)
                quartet[split][tag]={}
                for h in ('empathy','membership'):
                    logits=raw[tag][split]['correspondence'][h]
                    q=Quartet(data[split]['quartets'],logits[:,1]-logits[:,0],qbanks[split]);quartet[split][tag][h]=q
                    compare(a,saved['correspondence'][split][tag][h],q.json(h),'correspondence/'+split+'/'+tag+'/'+h)
            expected={k:avg(natural[split][f'{arm}_s{s}'].stats[k] for s in SEEDS).json() for k in natural[split][f'{arm}_s17'].stats}
            compare(a,saved['natural_fixed_seed_mean'][split][arm],expected,'natural fixed mean/'+split+'/'+arm)
            expected={h:{p:{k:avg(quartet[split][f'{arm}_s{s}'][h].stats[p][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for p in POLICIES} for h in ('empathy','membership')}
            compare(a,saved['correspondence_fixed_seed_mean'][split][arm],expected,'correspondence fixed mean/'+split+'/'+arm)
    ro={}
    for seed in SEEDS:
        path=Path(protocol['old_root'])/'results'/f'predictions_response_only_{seed}.csv'
        a.hashes[str(path.resolve())]=sha(path)
        with path.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
        lookup={r['pair']:r for r in rows};a.equal(len(lookup),452,'response-only IDs')
        values=[]
        for row in data['test']['natural']:
            prev=lookup[row['pair']];a.equal(int(prev['label']),row['label'],'response-only original label')
            a.equal(int(prev['group']),row['group'],'response-only group');values.append(float(prev['margin']))
        ro[seed]=Natural(data['test']['natural'],np.column_stack([np.zeros(452),values]),banks['test'])
        compare(a,saved['response_only_original_test'][str(seed)],ro[seed].json(),'response-only/'+str(seed))
    compare(a,saved['response_only_fixed_seed_mean'],{k:avg(ro[s].stats[k] for s in SEEDS).json() for k in ro[17].stats},'response-only fixed mean')
    lexical=a.read(ROOT/'data/lexical_predictions.jsonl',True); lex={r['quartet_id']:r for r in lexical}
    lexmeta=a.read(ROOT/'lexical_baselines.json')
    compare(a,saved['lexical_selection'],{k:lexmeta[k] for k in ('selected_C','lexical_C_grid','vocabulary_size')},'lexical selection transcription')
    baseline={s:{} for s in ('val','test')}
    for split in baseline:
        for name,key in (('tfidf_cosine','cosine_scores'),('lexical_interaction','lexical_scores')):
            values=[]
            for q in data[split]['quartets']:
                rec=lex[q['id']];a.equal(rec['row_ids'],[r['id'] for r in q['rows']],'lexical aligned cells')
                scores=rec[key];values.extend(scores)
                a.near(rec['cosine_interaction' if key=='cosine_scores' else 'lexical_interaction'],scores[0]+scores[3]-scores[1]-scores[2],'lexical interaction from raw')
            baseline[split][name]=Quartet(data[split]['quartets'],values,qbanks[split])
    for seed in SEEDS:
        probe=a.read(ROOT/'results'/f'frozen_probe_s{seed}.json')
        compare(a,saved['frozen_probe_selection'][str(seed)],{'selected_C':probe['selected_C'],'candidates':probe['candidates'],
                'scope':'Train-fit StandardScaler plus L2 LogisticRegression; C selected only on mean DEV policy quartet accuracy'},'frozen probe selection/'+str(seed))
        for split in baseline: baseline[split][f'frozen_probe_s{seed}']=Quartet(data[split]['quartets'],probe['predictions'][split]['margins'],qbanks[split])
    for split in baseline:
        for name,obj in baseline[split].items():compare(a,saved['correspondence_baselines'][split][name],obj.json(),'baseline correspondence/'+split+'/'+name)
        for p in POLICIES:
            compare(a,saved['correspondence_baselines'][split]['additive_zero'][p],{'quartet_accuracy':.5,'tie_rate':1.,'meaning':'Algebraic null u(C)+v(R); does not exclude nonlinear lexical interactions'},'algebraic baseline/'+split+'/'+p)
    natural_contrasts={};qcontrasts={}
    for split in ('val','test'):
        natural_contrasts[split]={};qcontrasts[split]={}
        for left,right in COMPARISONS:
            name=left+'_minus_'+right
            result=natural_contrast({s:natural[split][f'{left}_s{s}'] for s in SEEDS},{s:natural[split][f'{right}_s{s}'] for s in SEEDS})
            natural_contrasts[split][name]=result
            compare(a,saved['natural_contrasts'][split][name],result,'natural contrasts/'+split+'/'+name)
            result={h:qcontrast({s:quartet[split][f'{left}_s{s}'][h] for s in SEEDS},{s:quartet[split][f'{right}_s{s}'][h] for s in SEEDS}) for h in ('membership','empathy')}
            qcontrasts[split][name]=result;compare(a,saved['correspondence_contrasts'][split][name],result,'correspondence contrasts/'+split+'/'+name)
        for name in ('tfidf_cosine','lexical_interaction','frozen_probe'):
            rhs={s:baseline[split][f'frozen_probe_s{s}' if name=='frozen_probe' else name] for s in SEEDS}
            result={'membership':qcontrast({s:quartet[split][f'true_correspondence_s{s}']['membership'] for s in SEEDS},rhs)}
            key='true_correspondence_minus_'+name;qcontrasts[split][key]=result
            compare(a,saved['correspondence_contrasts'][split][key],result,'correspondence baselines contrast/'+split+'/'+name)
    for arm in ('true_correspondence','main_only','initial'):
        result=natural_contrast({s:natural['test'][f'{arm}_s{s}'] for s in SEEDS},ro)
        compare(a,saved['natural_contrasts']['test'][arm+'_minus_original_response_only'],result,'main vs response-only/'+arm)
    for arm in ARMS[1:]:
        for seed in SEEDS:
            tag=f'{arm}_s{seed}';log=a.read(ROOT/'results/training'/f'{tag}.json'); table=saved['training'][tag]
            for k in ('main_exposures','aux_exposures','parameter_changes_l2','starting_state_hash','final_state_hash','checkpoint_sha256','seconds'):
                compare(a,table[k],log[k],'training transcription/'+tag+'/'+k)
            compare(a,table['dev_learning_curve'],log['dev'],'DEV learning curve/'+tag)
            windows=[]
            for end in (100,200,300,400):
                window=log['training'][end-100:end]
                windows.append({'first_step':end-99,'last_step':end,**{k:float(np.mean([r[k] for r in window])) for k in ('main_loss','aux_loss','combined_loss','gradient_norm_before_clip')}})
            compare(a,table['loss_windows'],windows,'training windows/'+tag)
            gradient=[{'step':r['step'],'parameters':{n:{**x,'weighted_aux_norm_lambda0_5':.5*x['aux_norm']} for n,x in r['gradient_diagnostic'].items()}} for r in log['training'] if r['gradient_diagnostic'] is not None]
            compare(a,table['gradient_diagnostics'],gradient,'gradient transcription/'+tag)
    costs={};specs={};mechs={}
    for arm in ARMS:
        for seed in SEEDS:
            tag=f'{arm}_s{seed}';arrays=mechanism[tag]['arrays'];meta=mechanism[tag]['metadata'];tab=saved['mechanisms'][tag]
            compare(a,tab['engineering_checks'],meta['checks'],'mechanism engineering/'+tag)
            compare(a,tab['settings'],meta['settings'],'mechanism settings/'+tag)
            mechs[tag]={c:Natural(data['test']['natural'],arrays[c+'__empathy_logits'],banks['test']) for c in METHODS}
            base=mechs[tag]['baseline'];ordinary=natural['test'][tag]
            compare(a,tab['ordinary_batch_vs_mechanism_baseline'],{'max_abs_logit_difference':float(np.max(np.abs(base.logits-ordinary.logits))),
                    'prediction_disagreements':int((base.pred!=ordinary.pred).sum()),'note':'Different batch sizes may produce small floating-point differences; intervention contrasts use their own baseline'},'batch comparison/'+tag)
            auxbase=arrays['baseline__membership_logits'].astype(np.float64)
            for c in METHODS:
                aux=arrays[c+'__membership_logits'].astype(np.float64)
                change=(aux[:,1]-aux[:,0])-(auxbase[:,1]-auxbase[:,0])
                compare(a,tab['conditions'][c],{'natural_empathy_head':mechs[tag][c].json(),'effect_vs_baseline':effects(base,mechs[tag][c]),
                        'membership_head_score_change':banks['test'].mean(change).json(),'membership_interpretation':'Raw correspondence-logit change on original pairs, not human-label utility'},'intervention/'+tag+'/'+c)
            costs[tag]={c:mechs[tag][c].stats['cross_entropy']-base.stats['cross_entropy'] for c in METHODS}
            specs[tag]={'versus_random_mean':costs[tag]['remove_context']-avg(costs[tag][c] for c in ('random_norm_101','random_norm_202')),
                        'versus_response_norm':costs[tag]['remove_context']-costs[tag]['remove_response_normmatched']}
            compare(a,tab['specificity_ce_cost'],{k:e.json() for k,e in specs[tag].items()},'specificity/'+tag)
    diffs={}
    for left,right in COMPARISONS:
        key=left+'_minus_'+right
        result={'context_ce_cost_difference':{'seeds':{str(s):(costs[f'{left}_s{s}']['remove_context']-costs[f'{right}_s{s}']['remove_context']).json() for s in SEEDS},
                                             'fixed_seed_mean':avg(costs[f'{left}_s{s}']['remove_context']-costs[f'{right}_s{s}']['remove_context'] for s in SEEDS).json()},
                'specificity_DID':{k:{'seeds':{str(s):(specs[f'{left}_s{s}'][k]-specs[f'{right}_s{s}'][k]).json() for s in SEEDS},
                                     'fixed_seed_mean':avg(specs[f'{left}_s{s}'][k]-specs[f'{right}_s{s}'][k] for s in SEEDS).json()} for k in ('versus_random_mean','versus_response_norm')}}
        diffs[key]=result;compare(a,saved['mechanism_training_contrasts'][key],result,'mechanism training comparison/'+key)
    context_mean=avg(costs[f'true_correspondence_s{s}']['remove_context'] for s in SEEDS).json()
    compare(a,saved['true_context_ce_cost_fixed_seed_mean'],context_mean,'true context usefulness')
    c1=natural_contrasts['test']['true_correspondence_minus_main_only'];c2=natural_contrasts['test']['true_correspondence_minus_shuffled_correspondence']
    use={'mean_true_minus_main_macro_f1_at_least_0_02':c1['fixed_seed_mean']['macro_f1']['estimate']>=.02,
         'true_minus_main_ci_lower_positive':c1['fixed_seed_mean']['macro_f1']['ci95'][0]>0,
         'no_seed_true_minus_main_below_minus_0_01':all(c1['seeds'][str(s)]['metrics']['macro_f1']['estimate']>=-.01 for s in SEEDS),
         'mean_true_minus_shuffle_macro_f1_positive':c2['fixed_seed_mean']['macro_f1']['estimate']>0,
         'true_minus_shuffle_ci_lower_positive':c2['fixed_seed_mean']['macro_f1']['ci95'][0]>0}
    dd=diffs['true_correspondence_minus_main_only']['specificity_DID']
    mech={'useful_improvement':all(use.values()),'true_context_removal_ce_cost_ci_lower_positive':context_mean['ci95'][0]>0,
          'specificity_increment_vs_random_ci_lower_positive':dd['versus_random_mean']['fixed_seed_mean']['ci95'][0]>0,
          'specificity_increment_vs_response_ci_lower_positive':dd['versus_response_norm']['fixed_seed_mean']['ci95'][0]>0}
    compare(a,saved['decisions']['useful_improvement'],{'pass':all(use.values()),'conditions':use},'useful improvement gate')
    compare(a,saved['decisions']['mechanistic_improvement_support'],{'pass':all(mech.values()),'conditions':mech},'mechanistic improvement gate')
    compare(a,saved['decisions']['informative_failure_route'],{'pass':None,'status':'DESCRIPTIVE_EVIDENCE_ONLY_NO_NUMERIC_PASS_RULE_PREDECLARED'},'no invented failure-route gate')
    failures={};cols=defaultdict(list)
    for s in SEEDS:
        tag=f'true_correspondence_s{s}';mm=mechs[tag];clean=mm['baseline'];cut=mm['remove_context']
        ef={'context_removal_macro_f1_rescue':cut.stats['macro_f1']-clean.stats['macro_f1'],
            'context_removal_accuracy_rescue':cut.stats['accuracy']-clean.stats['accuracy'],
            'context_removal_ce_improvement':-costs[tag]['remove_context'],
            'f1_rescue_over_random_mean':cut.stats['macro_f1']-avg(mm[c].stats['macro_f1'] for c in ('random_norm_101','random_norm_202')),
            'f1_rescue_over_response_norm':cut.stats['macro_f1']-mm['remove_response_normmatched'].stats['macro_f1'],
            'ce_rescue_over_random_mean':-specs[tag]['versus_random_mean'],'ce_rescue_over_response_norm':-specs[tag]['versus_response_norm']}
        failures[str(s)]={k:v.json() for k,v in ef.items()}
        for k,v in ef.items():cols[k].append(v)
    f=saved['informative_failure_evidence'];compare(a,f['seeds'],failures,'failure descriptive each seed')
    compare(a,f['fixed_seed_mean'],{k:avg(v).json() for k,v in cols.items()},'failure descriptive means')
    compare(a,f['main_task_harm'],c1,'failure-route main comparison')
    compare(a,f['auxiliary_learning'],{k:qcontrasts['test'][k]['membership'] for k in ('true_correspondence_minus_main_only','true_correspondence_minus_shuffled_correspondence','true_correspondence_minus_frozen_probe','true_correspondence_minus_tfidf_cosine')},'failure-route auxiliary comparisons')
    a.derived['decisions']={'useful_improvement':all(use.values()),'mechanistic_improvement_support':all(mech.values()),
                            'true_minus_main_macro_f1':c1['fixed_seed_mean']['macro_f1'],
                            'true_minus_shuffled_macro_f1':c2['fixed_seed_mean']['macro_f1'],
                            'true_context_ce_cost':context_mean,'specificity_DID':dd,'informative_failure_route':None}
    a.derived['statistics']='Independently recomputed all natural/quartet metrics, group bootstraps, fixed-seed effects, interventions and declared gates.'
    return saved
