"""Full official TEST metrics, source-group uncertainty and prespecified overlap sensitivity."""
from collections import Counter,defaultdict
import json
import numpy as np
from prepare_data import ROOT,read_json,read_lines,dump,sha

def run():
    directory=ROOT/'results/confirmation_test';summary=read_json(directory/'summary.json')
    events=read_lines(ROOT/'data/confirmation_test/events_test.jsonl');queries=read_lines(ROOT/'data/confirmation_test/queries_test.jsonl')
    flagged={r['doc_key'] for r in read_json(ROOT/'results/causal_confirmation/overlap_sensitivity.json')['records']}
    outputs={};counts={};errors={}
    for tag,result in summary['models'].items():
        pp=directory/'predictions'/f'{result["arm"]}_s{result["seed"]}_epoch{result["epoch"]}_test_official.jsonl'
        assert sha(pp)==result['prediction_sha256']
        predictions={}
        for row in read_lines(pp):
            links=Counter()
            for group in row['predictions']:
                trigger=tuple(group[0])
                for s,e,role,score in group[1:]:links[(trigger,(s,e),role)]+=1
            predictions[row['doc_key']]=links
        assert set(predictions)=={e['doc_key'] for e in events}
        byevent=[];gold_by_doc={}
        for e in events:
            g=Counter((tuple(e['trigger']),tuple(x['span']),x['role']) for x in e['gold_links']);p=predictions[e['doc_key']];gold_by_doc[e['doc_key']]=g
            byevent.append(dict(doc_key=e['doc_key'],source_url=e['source_url'],correct=sum((g&p).values()),predicted=sum(p.values()),gold=sum(g.values())))
        allcounts=np.asarray([[e['correct'],e['predicted'],e['gold']] for e in byevent]);tot=allcounts.sum(0)
        f1=2*tot[0]/(tot[1]+tot[2]);assert abs(f1-result['metrics']['primary']['f1'])<1e-12
        counts[tag]=byevent
        breakdown=Counter()
        for q in queries:
            g=Counter(map(tuple,q['gold_spans']));p=Counter()
            for (tr,span,role),n in predictions[q['doc_key']].items():
                if role==q['role']:p[span]+=n
            if not g:kind='null_correct' if not p else 'null_false_positive'
            elif g==p:kind='positive_exact_counter'
            elif not p:kind='positive_empty_miss'
            else:
                others={span for (tr,span,role),n in gold_by_doc[q['doc_key']].items() if role!=q['role']}
                exact=bool(g&p)
                overlap=any(max(a[0],b[0])<=min(a[1],b[1]) for a in g for b in p)
                if not exact and all(span in others for span in p):kind='positive_only_other_role_gold'
                elif not exact and overlap:kind='positive_partial_overlap'
                else:kind='positive_other'
            breakdown[kind]+=1
        errors[tag]=dict(counts=dict(breakdown),total_queries=len(queries),rule='Mutually exclusive in order: null correctness;positive exact Counter;empty miss;all predictions exact other-role gold with no target exact;no target exact but any partial overlap;other. Categories describe annotations and outputs,not internal causes.')
    populations={}
    for name,keep in [('all_official',lambda e:True),('overlap_excluded',lambda e:e['doc_key'] not in flagged)]:
        kept=[e for e in events if keep(e)];ids={e['doc_key'] for e in kept};urls=sorted({e['source_url'] for e in kept});uindex={u:i for i,u in enumerate(urls)}
        draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)));per_model={};boots={}
        for tag,rr in counts.items():
            gs=np.zeros((len(urls),3))
            for e in rr:
                if e['doc_key'] in ids:gs[uindex[e['source_url']]]+=[e['correct'],e['predicted'],e['gold']]
            totals=gs.sum(0);sample=gs[draws].sum(1);bf=2*sample[:,0]/(sample[:,1]+sample[:,2]);boots[tag]=bf
            per_model[tag]=dict(correct=int(totals[0]),predicted=int(totals[1]),gold=int(totals[2]),f1=float(2*totals[0]/(totals[1]+totals[2])),ci95=np.quantile(bf,[.025,.975]).tolist())
        contrasts={}
        for seed in (17,29,43):
            full=f'full_s{seed}';blind=f'roleblind_s{seed}';dif=boots[full]-boots[blind]
            contrasts[f'full_minus_roleblind_s{seed}']=dict(difference=per_model[full]['f1']-per_model[blind]['f1'],ci95=np.quantile(dif,[.025,.975]).tolist())
        averages={}
        for arm in ('full','roleblind','frozen_encoder'):
            tags=[f'{arm}_s{s}' for s in (17,29,43)];vals=[per_model[t]['f1'] for t in tags];bb=np.mean([boots[t] for t in tags],axis=0)
            averages[arm]=dict(mean_f1=float(np.mean(vals)),seed_range=[min(vals),max(vals)],example_bootstrap_ci95=np.quantile(bb,[.025,.975]).tolist())
        populations[name]=dict(events=len(kept),source_urls=len(urls),models=per_model,contrasts=contrasts,three_fixed_seed_means=averages)
    main=populations['all_official'];gates={str(seed):dict(full_f1_at_least_40=main['models'][f'full_s{seed}']['f1']>=.4,
        full_roleblind_gap_at_least_10=main['contrasts'][f'full_minus_roleblind_s{seed}']['difference']>=.1) for seed in (17,29,43)}
    dump(directory/'task_analysis.json',dict(status='COMPLETE_PENDING_INDEPENDENT_AUDIT',populations=populations,task_gates=gates,
        task_all_seeds_pass=all(all(g.values()) for g in gates.values()),error_breakdown=errors,overlap_flagged_events=len(flagged),
        bootstrap='2000 original source URL cluster samples,seed1729,same draws across models. CI conditional on these3 trained models,not training-seed population.',
        selection_on_test=False))
    print(json.dumps(dict(task_gates=gates,means=main['three_fixed_seed_means'])),flush=True)

if __name__=='__main__':run()
