"""Independent raw-array inference for transfer. Never imports its analyzer."""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'research_context_fusion'))
from verify_fusion import compare,auc
from verify_fusion_analysis import Natural,E,avg,contrast,qcontrast,effect
SEEDS=(17,29,43)
EMPATHY=('response_only','transfer_main','transfer_retain')
ARMS=EMPATHY+('pairing_control',)
POLICIES=('random','hard')
CONDS=('baseline','gate0','random_norm_101','random_norm_202','blind_context_mean','initial_h','restore_original','baseline_replay')
QCONDS=('baseline','gate0','blind_context_mean','initial_h')


class Bank:
    def __init__(self,units):
        self.units=list(map(str,units));self.unique=sorted(set(self.units));lookup={u:i for i,u in enumerate(self.unique)};n=len(lookup)
        draws=np.random.default_rng(20261110).multinomial(n,np.full(n,1/n),size=5000)
        self.w=draws[:,[lookup[u] for u in self.units]].astype(float);self.den=self.w.sum(1)
    def mean(self,x):
        x=np.asarray(x,dtype=float);return E(x.mean(),self.w@x/self.den)
    def metadata(self):
        return dict(n_rows=len(self.units),n_units=len(self.unique),draws=5000,seed=20261110,
                    method='NumPy default_rng.multinomial(n_units, uniform, size=draws); expand counts to all rows; preserve paired models',unit_order=self.unique,row_unit_order=self.units)


class Quartet:
    def __init__(self,rows,logits,banks):
        z=np.asarray(logits,dtype=float);s=(z[:,1]-z[:,0]).reshape(-1,4);self.stats={};self.scores={};self.I={}
        for p in POLICIES:
            x=s[[i for i,q in enumerate(rows) if q['policy']==p]];I=(x[:,0]-x[:,2])-(x[:,1]-x[:,3]);self.scores[p]=x;self.I[p]=I
            self.stats[p]=dict(quartet_accuracy=banks[p].mean((I>0)+.5*(I==0)),mean_interaction=banks[p].mean(I),tie_rate=banks[p].mean(I==0))
    def json(self,role='provenance'):
        out={}
        for p in POLICIES:
            x=self.scores[p];s=x.ravel();y=np.tile([1,0,0,1],len(x))
            v=dict(n_quartets=len(x),n_rows=4*len(x),**{k:e.json() for k,e in self.stats[p].items()},row_auc=auc(y,s),ties=int(np.sum(self.I[p]==0)),
                   interpretation='Observed-dialogue provenance, not semantic fit or empathy' if role=='provenance' else 'Descriptive original-pair preference and nonadditivity of empathy output; NOT empathy correctness',role=role)
            if role=='provenance':v.update(row_accuracy=float(np.mean((s>0)==y)),row_cross_entropy=float(np.logaddexp(0,-(2*y-1)*s).mean()))
            out[p]=v
        return out


def check_decisions(a,saved,nmean,contrasts,sources,qs,qmean,mmean,exact):
    ability={}
    for name in ('source','retained_pair','control_main'):
        checks={}
        for split in ('val','test'):
            for p in POLICIES:
                items=[sources[split][s].stats[p]['quartet_accuracy'] for s in SEEDS] if name=='source' else [qs[split][f'{"transfer_retain" if name=="retained_pair" else "pairing_control"}_s{s}']['baseline']['pair' if name=='retained_pair' else 'main'].stats[p]['quartet_accuracy'] for s in SEEDS]
                e=avg(items).json()
                checks[f'{split}_{p}_mean_at_least_75']=e['estimate']>=.75
                checks[f'{split}_{p}_CI_above_chance']=e['ci95'][0]>.5
                checks[f'{split}_{p}_every_seed_above_chance']=all(v.value>.5 for v in items)
        ability[name]=dict(passed=all(checks.values()),conditions=checks)
    ctrl={}
    for split in ('val','test'):
        for p in POLICIES:
            e=avg(qs[split][f'pairing_control_s{s}']['baseline']['main'].stats[p]['quartet_accuracy']-qs[split][f'pairing_control_s{s}']['gate0']['main'].stats[p]['quartet_accuracy'] for s in SEEDS).json()
            ctrl[f'{split}_{p}_gain_at_least_20pp']=e['estimate']>=.2;ctrl[f'{split}_{p}_gain_CI_positive']=e['ci95'][0]>0
    ctrl['gate0_exact']=exact;ctrl['learned_both_splits']=ability['control_main']['passed'];ability['control_routing']=dict(passed=all(ctrl.values()),conditions=ctrl)
    hist=contrasts['test']['response_only_minus_historical_response_only']['fixed_seed_mean']['macro_f1'];out=dict(ability=ability)
    for arm in ('transfer_retain','transfer_main'):
        c=contrasts['test'][arm+'_minus_response_only'];e=c['fixed_seed_mean']['macro_f1']
        check=dict(at_least_2pp=e['estimate']>=.02,CI_lower_positive=e['ci95'][0]>0,no_seed_reversal_over_1pp=all(c['seeds'][str(s)]['metrics']['macro_f1']['estimate']>=-.01 for s in SEEDS),
                   actual_context_CE_benefit_vs_blind=mmean[arm]['blind_context_mean']['ce_cost']['ci95'][0]>0,
                   same_main_head_positive_control=ability['control_routing']['passed'],source_pair_ability=ability['source']['passed'],
                   response_only_at_least_70=nmean['test']['response_only']['macro_f1']['estimate']>=.70,historical_RO_F1_noninferiority=hist['ci95'][0]>=-.02)
        out[arm+'_positive_use']=dict(passed=all(check.values()),conditions=check,priority='primary' if arm=='transfer_retain' else 'secondary')
    eq=lambda e:e['ci95'][0]>=-.02 and e['ci95'][1]<=.02
    d=dict(source_pairing=ability['source']['passed'],retained_pairing=ability['retained_pair']['passed'],same_main_head_positive_control=ability['control_routing']['passed'],
           response_only_at_least_70=nmean['test']['response_only']['macro_f1']['estimate']>=.70,historical_RO_F1_noninferiority=hist['ci95'][0]>=-.02,
           full_vs_gate0_equivalent=eq(mmean['transfer_retain']['gate0']['macro_f1_loss']),full_vs_blind_equivalent=eq(mmean['transfer_retain']['blind_context_mean']['macro_f1_loss']),
           full_vs_independent_RO_equivalent=eq(contrasts['test']['transfer_retain_minus_response_only']['fixed_seed_mean']['macro_f1']))
    out['bounded_dissociation_primary']=dict(passed=all(d.values()),conditions=d)
    out['historical_baseline_status']='NONINFERIOR_ESTABLISHED' if hist['ci95'][0]>=-.02 else 'DEFICIT_OVER_2PP_SUPPORTED' if hist['ci95'][1]<-.02 else 'NONINFERIORITY_NOT_ESTABLISHED'
    out['scope']='Exploratory local project-planning criteria, not official CS230 numeric thresholds. Fixed-run data CIs do not guarantee population-of-seeds generalization.'
    compare(a,saved,out,'independently reconstructed all scientific gates')
    return out


def verify_analysis(a,protocol,data,raw,mechanism,source_raw):
    a.file(__file__)
    a.file(ROOT.parent/'research_context_fusion/verify_fusion_analysis.py')
    freeze=a.read(ROOT/'analysis_freeze.json');saved=a.read(ROOT/'results/analysis_summary.json');execution=a.read(ROOT/'results/execution_manifest.json')
    for name,digest in freeze['sources'].items():a.file(name,digest,'analysis sourcefreeze/'+name)
    for name,digest in saved['consumed_hashes'].items():a.file(name,digest,'consumed/'+name)
    a.equal(saved['analysis_source_sha256'],a.hashes[str((ROOT/'analyze_results.py').resolve())],'analysis source exact')
    a.check(datetime.fromisoformat(freeze['frozen_utc']).timestamp()<execution['created_epoch'],'analysis frozen before transfer training')
    a.equal(freeze['draws'],5000,'analysis draws');a.equal(freeze['seed'],20261110,'analysis seed')
    bank={s:Bank([r['group'] for r in data[s]['natural']]) for s in ('val','test')}
    qb={s:{p:Bank([q['id'] for q in data[s]['quartets'] if q['policy']==p]) for p in POLICIES} for s in ('val','test')}
    nat={};qs={};sources={};nmean={};qmean={};contrasts={};exact=True;blind=True
    for split in ('val','test'):
        compare(a,saved['bootstrap'][split],dict(natural=bank[split].metadata(),quartets={p:qb[split][p].metadata() for p in POLICIES}),'bootstrap/'+split)
        nat[split]={};qs[split]={};sources[split]={};nmean[split]={};qmean[split]={};contrasts[split]={}
        for seed in SEEDS:
            obj=Quartet(data[split]['quartets'],source_raw[split][seed],qb[split]);sources[split][seed]=obj
            compare(a,saved['source_pair'][split][str(seed)],obj.json(),'source/'+split+'/'+str(seed))
        compare(a,saved['source_pair_fixed_seed_mean'][split],{p:{k:avg(sources[split][s].stats[p][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for p in POLICIES},'source mean/'+split)
        for arm in ARMS:
            for seed in SEEDS:
                tag=f'{arm}_s{seed}'
                if arm in EMPATHY:
                    n=Natural(data[split]['natural'],raw[tag][split]['natural']['main'],bank[split]);nat[split][tag]=n
                    compare(a,saved['natural'][split][tag],n.json(),'natural/'+split+'/'+tag)
                else:a.check(tag not in saved['natural'][split],'no pairing_control human-label metric/'+split)
                qs[split][tag]={}
                for condition in (QCONDS if split=='test' else ('baseline','gate0')):
                    qs[split][tag][condition]={};pred=raw[tag][split]['conditions'][condition]
                    for head in ('main','pair'):
                        obj=Quartet(data[split]['quartets'],pred[head],qb[split]);qs[split][tag][condition][head]=obj
                        role='provenance' if head=='pair' or arm=='pairing_control' else 'empathy_nonadditivity_not_correctness'
                        compare(a,saved['quartets'][split][tag][condition][head],obj.json(role),'quartet/'+split+'/'+tag+'/'+condition+'/'+head)
                        if condition in ('gate0','blind_context_mean'):
                            z=pred[head].reshape(-1,4,2);same=bool(np.array_equal(z[:,0],z[:,2]) and np.array_equal(z[:,1],z[:,3]))
                            if condition=='gate0':exact&=same
                            else:blind&=same
            qmean[split][arm]={c:{h:{p:{k:avg(qs[split][f'{arm}_s{s}'][c][h].stats[p][k] for s in SEEDS).json() for k in ('quartet_accuracy','mean_interaction','tie_rate')} for p in POLICIES} for h in ('main','pair')} for c in (QCONDS if split=='test' else ('baseline','gate0'))}
            compare(a,saved['quartet_fixed_seed_mean'][split][arm],qmean[split][arm],'quartet mean/'+split+'/'+arm)
            if arm in EMPATHY:
                nmean[split][arm]={k:avg(nat[split][f'{arm}_s{s}'].stats[k] for s in SEEDS).json() for k in n.stats}
                compare(a,saved['natural_fixed_seed_mean'][split][arm],nmean[split][arm],'natural mean/'+split+'/'+arm)
        for left,right in (('transfer_main','response_only'),('transfer_retain','response_only'),('transfer_retain','transfer_main')):
            key=left+'_minus_'+right;contrasts[split][key]=contrast({s:nat[split][f'{left}_s{s}'] for s in SEEDS},{s:nat[split][f'{right}_s{s}'] for s in SEEDS})
            compare(a,saved['natural_contrasts'][split][key],contrasts[split][key],'natural contrast/'+split+'/'+key)
        for arm in ('transfer_main','transfer_retain'):
            out=qcontrast({s:qs[split][f'{arm}_s{s}']['baseline']['pair'] for s in SEEDS},sources[split])
            compare(a,saved['pairing_training_contrasts'][split][arm+'_minus_source'],out,'pair source contrast/'+split+'/'+arm)
        compare(a,saved['pairing_training_contrasts'][split]['retain_minus_main'],qcontrast({s:qs[split][f'transfer_retain_s{s}']['baseline']['pair'] for s in SEEDS},{s:qs[split][f'transfer_main_s{s}']['baseline']['pair'] for s in SEEDS}),'retain-main pair/'+split)
        compare(a,saved['quartet_control_gate0_effects'][split],qcontrast({s:qs[split][f'pairing_control_s{s}']['baseline']['main'] for s in SEEDS},{s:qs[split][f'pairing_control_s{s}']['gate0']['main'] for s in SEEDS}),'samehead control effect/'+split)
    for kind in ('historical','immediate'):
        refs={}
        for seed in SEEDS:
            if kind=='historical':
                path=Path(protocol['old_root'])/'results'/f'predictions_response_only_{seed}.csv';a.file(path)
                with path.open(encoding='utf-8',newline='') as f:records=list(csv.DictReader(f))
                lookup={r['pair']:r for r in records};a.equal(len(lookup),452,'historical complete source/'+str(seed));m=[]
                for row in data['test']['natural']:
                    rec=lookup[row['pair']];a.equal(int(rec['label']),row['label'],'historical gold');a.equal(int(rec['group']),row['group'],'historical group');m.append(float(rec['margin']))
                logits=np.column_stack([np.zeros(452),m]);jsonkey='historical_response_only';contrastkey='response_only_minus_historical_response_only'
            else:
                rec=a.read(Path(protocol['source_ro_root'])/'results/predictions'/f'response_only_s{seed}_test_natural.jsonl',True)
                a.equal([r['id'] for r in rec],[r['id'] for r in data['test']['natural']],'immediate source aligned')
                logits=np.asarray([r['empathy_logits'] for r in rec]);jsonkey='immediate_response_only_source';contrastkey='response_only_minus_immediate_response_only_source'
            refs[seed]=Natural(data['test']['natural'],logits,bank['test']);compare(a,saved[jsonkey][str(seed)],refs[seed].json(),kind+'/'+str(seed))
        contrasts['test'][contrastkey]=contrast({s:nat['test'][f'response_only_s{s}'] for s in SEEDS},refs)
        compare(a,saved['natural_contrasts']['test'][contrastkey],contrasts['test'][contrastkey],kind+' response baseline contrast')
    sigma={s:max(float(np.std(source_raw['train'][s].astype(float)[:,1]-source_raw['train'][s].astype(float)[:,0])),1e-6) for s in SEEDS}
    compare(a,saved['functional_drift_train_margin_population_std'],{str(s):v for s,v in sigma.items()},'teacher TRAIN population std')
    for split in ('train','val','test'):
        qq=data[split]['quartets']
        for arm in ('transfer_main','transfer_retain','pairing_control'):
            perseed={};est={p:[] for p in POLICIES}
            for seed in SEEDS:
                source=source_raw[split][seed].astype(float);now=raw[f'{arm}_s{seed}'][split]['conditions']['baseline']['pair'].astype(float)
                delta=((now[:,1]-now[:,0])-(source[:,1]-source[:,0]))/sigma[seed];quad=(delta**2).reshape(-1,4).mean(1);perseed[str(seed)]={}
                for p in POLICIES:
                    x=quad[[i for i,q in enumerate(qq) if q['policy']==p]]
                    if split=='train':perseed[str(seed)][p]=dict(estimate=float(x.mean()));est[p].append(float(x.mean()))
                    else:e=qb[split][p].mean(x);perseed[str(seed)][p]=e.json();est[p].append(e)
            expected=dict(normalized_margin_mse=perseed,fixed_seed_mean={p:dict(estimate=float(np.mean(v))) if split=='train' else avg(v).json() for p,v in est.items()},scope='Fixed old pair-head function drift; normalization fitted only to original source TRAIN margins; inactive response_only is excluded')
            compare(a,saved['functional_drift'][split][arm],expected,'functional drift/'+split+'/'+arm)
    mech={};mmean={}
    for arm in EMPATHY:
        for seed in SEEDS:
            tag=f'{arm}_s{seed}';mm={c:Natural(data['test']['natural'],mechanism[tag][c+'__main_logits'],bank['test']) for c in CONDS};mech[tag]=mm
            meta=a.read(ROOT/'results/mechanism'/f'{tag}.json');clean=mm['baseline']
            expected=dict(conditions={c:dict(natural=mm[c].json(),effect_vs_baseline=effect(clean,mm[c])) for c in CONDS},checks=meta['checks'],
                          ordinary_vs_mechanism=dict(max_logit_difference=float(np.max(np.abs(clean.z-nat['test'][tag].z))),prediction_disagreements=int(np.sum(clean.pred!=nat['test'][tag].pred))))
            compare(a,saved['mechanisms'][tag],expected,'mechanism/'+tag)
        mmean[arm]={};clean={s:mech[f'{arm}_s{s}']['baseline'] for s in SEEDS}
        for c in CONDS:
            alt={s:mech[f'{arm}_s{s}'][c] for s in SEEDS}
            out=dict(macro_f1_loss=avg(clean[s].stats['macro_f1']-alt[s].stats['macro_f1'] for s in SEEDS).json(),ce_cost=avg(alt[s].stats['cross_entropy']-clean[s].stats['cross_entropy'] for s in SEEDS).json(),
                     accuracy_loss=avg(clean[s].stats['accuracy']-alt[s].stats['accuracy'] for s in SEEDS).json(),
                     prediction_flip_rate=avg(bank['test'].mean(clean[s].pred!=alt[s].pred) for s in SEEDS).json(),
                     mean_absolute_margin_change=avg(bank['test'].mean(np.abs((clean[s].z[:,1]-clean[s].z[:,0])-(alt[s].z[:,1]-alt[s].z[:,0]))) for s in SEEDS).json(),
                     correct_to_wrong=avg(bank['test'].mean(clean[s].correct&~alt[s].correct) for s in SEEDS).json(),wrong_to_correct=avg(bank['test'].mean(~clean[s].correct&alt[s].correct) for s in SEEDS).json())
            mmean[arm][c]=out;compare(a,saved['mechanism_fixed_seed_mean'][arm][c],out,'mechanism mean/'+arm+'/'+c)
        out=dict(macro_f1_loss=avg(clean[s].stats['macro_f1']-mech[f'{arm}_s{s}'][c].stats['macro_f1'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json(),ce_cost=avg(mech[f'{arm}_s{s}'][c].stats['cross_entropy']-clean[s].stats['cross_entropy'] for s in SEEDS for c in ('random_norm_101','random_norm_202')).json())
        compare(a,saved['mechanism_fixed_seed_mean'][arm]['random_controls_mean'],out,'random controls mean/'+arm)
    for arm in ARMS:
        for c in QCONDS[1:]:
            for h in ('main','pair'):compare(a,saved['quartet_intervention_effects'][arm][c][h],qcontrast({s:qs['test'][f'{arm}_s{s}']['baseline'][h] for s in SEEDS},{s:qs['test'][f'{arm}_s{s}'][c][h] for s in SEEDS}),'quartet interventions/'+arm+'/'+c+'/'+h)
    compare(a,saved['engineering'],dict(gate0_all_quartet_logits_exact=exact,blind_all_quartet_logits_exact=blind),'actual exact invariance')
    a.derived['scientific_decisions']=check_decisions(a,saved['decisions'],nmean,contrasts,sources,qs,qmean,mmean,exact)
    a.derived['main_metrics']=nmean['test'];a.derived['main_contrasts']={k:v['fixed_seed_mean'] for k,v in contrasts['test'].items()}
    a.derived['retention_rank_one_limit']='Binary margin MSE constrains one projection (V1-V0)h, not preservation of the entire256D representation.'
