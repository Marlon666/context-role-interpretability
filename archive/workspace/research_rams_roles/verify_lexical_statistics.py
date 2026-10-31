"""Independent CPU statistics audit of N/P/R DEV diagnostic; no production math."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,traceback
import numpy as np
from verify_causal import Audit,compare,sha
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/lexical_control_dev'
MODES=('N','P','R')
CONDS=('natural_a','natural_b','same_role','cross_role','self','random_103','random_211','random_307','random_401')
NAMES=('same_A_rate','cross_B_rate','same_B_rate','random_B_rate','role_margin','specificity_margin',
       'B_minus_random','B_difference_from_N','A_difference_from_N','agreement_N_cross','agreement_natural_B')


def counter(pred):return Counter(map(tuple,pred))


def rebuild(a,pairs,records,original):
    mapped={};old={r['id']:r for r in original if r['layer']==2 and r['stratum']=='opposite_order'}
    a.equal(set(old),{p['id'] for p in pairs},'exact original1762 opposite-order IDs')
    for r in records:
        key=(r['pair_index'],r['mode']);a.check(key not in mapped,'unique case/mode record');mapped[key]=r
    a.equal(set(mapped),{(i,m) for i in range(len(pairs)) for m in MODES},'all three modes for every fixed case')
    derived={m:[] for m in MODES};original_both=[]
    for i,p in enumerate(pairs):
        previous=old[p['id']];base=mapped[(i,'N')];golda=counter([p['gold_a']]);goldb=counter([p['gold_b']])
        na=counter(previous['conditions']['natural_a']['prediction']);nb=counter(previous['conditions']['natural_b']['prediction'])
        a.equal(base['source_url'],p['canonical_source_url'],'canonical recipient source')
        both=na==golda and nb==goldb;wrong=nb!=goldb;nonempty=bool(nb);original_both.append(both)
        a.equal(previous['natural_both_correct'],both,'original fixed correct subset definition')
        n_cross=counter(base['conditions']['cross_role']['prediction']);n_same=counter(base['conditions']['same_role']['prediction'])
        for name in CONDS:
            c=base['conditions'][name];oldc=previous['conditions'][name]
            for field in ('score_a','score_b','margin'):a.near(c[field],oldc[field],'N matches original/'+field)
            for field in ('prediction','A_exact','B_exact'):a.equal(c[field],oldc[field],'N matches original/'+field)
        for mode in MODES:
            r=mapped[(i,mode)];a.equal(r['id'],p['id'],'mode ID');a.equal(r['source_url'],p['canonical_source_url'],'mode source')
            a.equal(set(r['conditions']),set(CONDS),'all nine conditions')
            a.equal(r['natural_both_correct'],both,'all modes use ORIGINAL natural-correct subset')
            a.equal(r['natural_B_correct'],not wrong,'naturalB correctness');a.equal(r['natural_B_nonempty'],nonempty,'naturalB nonempty')
            a.equal(counter(r['natural_B_prediction']),nb,'complete naturalB Counter')
            a.equal(r['N_cross_B'],n_cross==goldb,'matched N target reference');a.equal(r['N_same_A'],n_same==golda,'matched N retention reference')
            outcomes={}
            for name,c in r['conditions'].items():
                pred=counter(c['prediction']);is_a=pred==golda;is_b=pred==goldb
                a.equal(c['A_exact'],is_a,'A exact complete Counter');a.equal(c['B_exact'],is_b,'B exact complete Counter')
                a.near(c['margin'],c['score_b']-c['score_a'],'unnormalized B-minus-A margin')
                outcomes[name]=dict(A=is_a,B=is_b,pred=pred,margin=c['score_b']-c['score_a'])
            a.equal(outcomes['natural_a']['pred'],na,'recipient naturalA unchanged across modes')
            a.equal(outcomes['natural_b']['pred'],nb,'recipient naturalB unchanged across modes')
            a.equal(outcomes['self']['pred'],na,'self decoded Counter')
            cross=outcomes['cross_role'];same=outcomes['same_role'];random_b=sum(outcomes[n]['B'] for n in CONDS[5:])/4
            random_margin=sum(outcomes[n]['margin'] for n in CONDS[5:])/4
            agree_n=cross['pred']==n_cross;agree_b=cross['pred']==nb
            a.equal(r['agreement_N_cross'],agree_n,'full-Counter agreement N cross')
            a.equal(r['agreement_natural_B'],agree_b,'full-Counter agreement natural B')
            values=[same['A'],cross['B'],same['B'],random_b,cross['margin']-same['margin'],cross['margin']-random_margin,
                float(cross['B'])-random_b,float(cross['B'])-float(n_cross==goldb),float(same['A'])-float(n_same==golda),agree_n,agree_b]
            derived[mode].append(dict(id=p['id'],source_url=p['canonical_source_url'],values=values,both=both,wrong=wrong,nonempty=nonempty))
    count=sum(original_both);urls=len({p['canonical_source_url'] for p,b in zip(pairs,original_both) if b})
    a.equal(count,320,'original fixed320 both-correct directions');a.equal(urls,94,'original fixed94 both-correct URLs')
    return derived


def describe(a,rows,filename):
    if not rows:return dict(count=0,source_urls=0,metrics=None)
    values=np.asarray([r['values'] for r in rows],float);urls=sorted({r['source_url'] for r in rows});lookup={u:i for i,u in enumerate(urls)}
    group=np.asarray([lookup[r['source_url']] for r in rows]);draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)))
    multiplicity=np.zeros((2000,len(urls)),np.int32);np.add.at(multiplicity,(np.repeat(np.arange(2000),len(urls)),draws.ravel()),1)
    weights=multiplicity[:,group].astype(float);samples=(weights@values)/weights.sum(1)[:,None]
    saved=a.npz(OUT/f'bootstrap_{filename}.npz');a.equal(saved['metric_names'].tolist(),list(NAMES),'all bootstrap statistic names')
    a.array(saved['samples'],samples,'independent paired URL bootstrap samples/'+filename,1e-10,1e-8)
    return dict(count=len(rows),source_urls=len(urls),metrics=dict(zip(NAMES,values.mean(0).tolist())),
        ci95={name:np.quantile(samples[:,j],[.025,.975]).tolist() for j,name in enumerate(NAMES)},
        conditional_on_fixed_train_bank=True,bootstrap_replicates=2000)


def main():
    if not (OUT/'summary.json').exists() or not (OUT/'per_case_metrics.jsonl').exists():raise RuntimeError('Wait until production summary and per-case records are complete')
    a=Audit()
    try:
        a.file(__file__);a.file(ROOT/'verify_causal.py');prep=a.read(OUT/'preparation.json');protocol=a.read(ROOT/'lexical_control_protocol_draft.json')
        for name,h in prep['sources'].items():a.file(ROOT/name,h)
        a.file(OUT/'pairs.jsonl',prep['pairs_sha256']);a.file(OUT/'mask_checks.json',prep['mask_check_sha256'])
        exe=a.read(OUT/'execution.json');complete=a.read(OUT/'completion.json');saved=a.read(OUT/'summary.json')
        a.file(OUT/'preparation.json',exe['preparation_sha256'])
        a.equal(exe['modes'],list(MODES),'fixed N/P/R');a.equal(exe['conditions'],list(CONDS),'fixed9conditions')
        a.equal([exe['layer'],exe['seed'],exe['threshold'],exe['split'],exe['test_inference']],[2,17,0,'dev',False],'fixed inherited layer seed threshold and DEV')
        a.equal(complete['model_state_before'],exe['checkpoint']['state_hash'],'selected checkpoint identity');a.equal(complete['model_state_after'],complete['model_state_before'],'recorded parameter invariance')
        a.check(prep['created_epoch']<exe['started_epoch']<complete['completed_epoch'],'preparation before inference')
        pairs=a.read(OUT/'pairs.jsonl',True);oldpairs=a.read(ROOT/'results/cross_story_dev/pairs.jsonl',True)
        selected=[p for p in oldpairs if p['stratum']=='opposite_order']
        a.equal(len(pairs),1762,'fixed1762 directions');a.equal([p['id'] for p in pairs],[p['id'] for p in selected],'original opposite-order ordering')
        original=a.read(ROOT/'results/cross_story_dev/per_case_metrics.jsonl',True);records=a.read(OUT/'per_case_metrics.jsonl',True)
        derived=rebuild(a,pairs,records,original);summaries={};decisions={}
        for mode in MODES:
            rr=derived[mode];both=[r for r in rr if r['both']];wrong=[r for r in rr if r['wrong']]
            summaries[mode]=dict(all_eligible=describe(a,rr,mode+'_all'),fixed_both_correct=describe(a,both,mode+'_both'),
                natural_B_wrong=describe(a,wrong,mode+'_wrong'),natural_B_wrong_nonempty=describe(a,[r for r in wrong if r['nonempty']],mode+'_wrong_nonempty'),
                both_correct_fraction=len(both)/len(rr))
            compare(a,saved['summaries'][mode],summaries[mode],'all independent mode populations/'+mode)
        policy=protocol['statistics_and_decision']
        # The actual checks are audited independently by verify_lexical_raw.py.
        a.check(complete['all_modes_completed'],'all modes executed');a.check(complete['max_sanity_error']<=1e-5 and complete['max_N_reference_error']<=1e-5,'recorded numerical/reference checks passed')
        for mode in ('P','R'):
            full=summaries[mode]['all_eligible'];both=summaries[mode]['fixed_both_correct'];bm=both['metrics'];ci=both['ci95'];aci=full['ci95']
            gates=dict(support_directions=both['count']>=policy['minimum_fixed_both_correct_directions'],support_urls=both['source_urls']>=policy['minimum_fixed_both_correct_urls'],
                A_retention=bm is not None and bm['same_A_rate']>=policy['minimum_same_role_A_retention'],
                B_noninferiority=ci['B_difference_from_N'][0]>-policy['noninferiority_margin'],A_noninferiority=ci['A_difference_from_N'][0]>-policy['noninferiority_margin'],
                all_margin_specificity=aci['specificity_margin'][0]>0,both_B_specificity=ci['B_minus_random'][0]>0)
            decisions[mode]=dict(retained_control_effect=all(gates.values()),gates=gates)
        compare(a,saved['decisions'],decisions,'paired dual noninferiority and specificity/retention gates')
        a.equal(saved['seed'],17,'summary seed');a.equal(saved['layer'],2,'summary fixed layer');a.equal(saved['test_inference'],False,'DEV only');a.equal(saved['no_test_selection'],True,'no TEST selection')
        a.equal(saved['decoded_sanity_checks'],7*len(pairs),'all replay/restore/self decoded checks recorded')
        a.derived=dict(summaries=summaries,decisions=decisions,correct_subset=dict(directions=320,canonical_source_URLs=94),
            raw_audit_required_separately=True,interpretation='P/R retention concerns this fixed intervention procedure. No inference that natural donor facts are unused, recipient context is unnecessary, or an abstract role variable has been isolated.')
    except Exception as exc:a.check(False,'audit exception',dict(error=str(exc),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.equal(sha(path),h,'input unchanged/'+path)
    out=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,derived=a.derived,input_sha256=a.hashes,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),scope='Independent statistics reviewer, not diagnostic producer or raw-audit author. Rebuilds complete Counter indicators from saved predictions; verifies fixed N natural subset, every mode/population outcome, all 2000 paired canonical-URL bootstrap samples, dual noninferiority/specificity/retention gates and error-fidelity subgroups.',
        runtime=dict(device='CPU',GPU_used=False,model_forward=False,production_math_imported=False),
        limitations=['Raw logit decoding, donor masking, actual hidden vectors and norms are covered by the separate independently authored raw audit, not duplicated here.','DEV-only exploratory control on fixed source/donor assignment; passing does not establish semantic abstraction or ordinary task improvement.','Noninferiority permits up to5 percentage points of decline on the fixed natural-correct population, not unchanged individual predictions.'])
    (OUT/'independent_statistics_verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf-8')
    print(json.dumps(dict(status=out['status'],checks=a.checks,failed=a.failed,failures=a.failures[:3],decisions=a.derived.get('decisions')),ensure_ascii=False),flush=True)
    return 1 if a.failed else 0


if __name__=='__main__':raise SystemExit(main())
