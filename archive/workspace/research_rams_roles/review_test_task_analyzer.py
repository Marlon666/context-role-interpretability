"""Pre-TEST source review and synthetic-only executable analyzer checks.

Extracts the analyzer function via AST and supplies exclusively artificial
in-memory records. No production import, real TEST prediction read, or model.
"""
import ast
from collections import Counter,defaultdict
import contextlib
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    failures=[];checks=0
    def need(condition,name):
        nonlocal checks
        checks+=1
        if not condition:failures.append(name)
    source=ROOT/'analyze_test_task.py';before=digest(source)
    try:
        # Duplicate link, unequal source-cluster sizes, null query, wrong span,
        # partial duplicate recovery and distinct training-seed performances.
        gold=[[(0,0,'participant'),(0,0,'participant')],[(1,1,'giver')],[(0,1,'recipient')],[(1,1,'victim')],[]]
        urls=['u0','u0','u1','u2','u2'];events=[dict(doc_key=f'e{i}',source_url=urls[i],trigger=[2,2],gold_links=[dict(span=list(x[:2]),role=x[2]) for x in rr]) for i,rr in enumerate(gold)]
        queries=[dict(doc_key=e['doc_key'],role=role,gold_spans=[x['span'] for x in e['gold_links'] if x['role']==role]) for e in events for role in ('participant','giver','recipient','victim')]
        fixtures={};summary=dict(models={});event_counts={}
        for seed in (17,29,43):
            for arm in ('full','roleblind','frozen_encoder'):
                tag=f'{arm}_s{seed}'
                if arm=='frozen_encoder':pred=[[] for _ in gold]
                elif arm=='roleblind':pred=[[(0,0,'participant')],[(0,0,'giver')],[],[],[(0,0,'victim')]]
                elif seed==17:pred=[gold[0][:1],gold[1],gold[2],gold[3],[]]
                elif seed==29:pred=[x[:] for x in gold]
                else:pred=[gold[0],[(0,0,'giver')],gold[2],gold[3],[]]
                cc=[];records=[]
                for i,(g,p) in enumerate(zip(gold,pred)):
                    gc,pc=Counter(g),Counter(p);cc.append((sum((gc&pc).values()),len(p),len(g)))
                    records.append(dict(doc_key=f'e{i}',predictions=[[[2,2]]+[list(x)+[.8] for x in p]]))
                event_counts[tag]=cc;t=np.asarray(cc).sum(0);summary['models'][tag]=dict(arm=arm,seed=seed,epoch=3,prediction_sha256='synthetic',metrics=dict(primary=dict(f1=2*t[0]/(t[1]+t[2]))))
                fixtures[f'{tag}_epoch3_test_official.jsonl']=records
        captured={};read_paths=[]
        def read_json(path):
            read_paths.append(str(path))
            if Path(path).name=='summary.json':return summary
            if Path(path).name=='overlap_sensitivity.json':return dict(records=[dict(doc_key='e1')])
            raise RuntimeError('Unexpected synthetic JSON request '+str(path))
        def read_lines(path):
            read_paths.append(str(path));name=Path(path).name
            if name=='events_test.jsonl':return events
            if name=='queries_test.jsonl':return queries
            return fixtures[name]
        def dump(path,value):captured[str(path)]=value
        tree=ast.parse(source.read_text(encoding='utf8'));function=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run');module=ast.Module(body=[function],type_ignores=[]);ast.fix_missing_locations(module)
        namespace=dict(Counter=Counter,defaultdict=defaultdict,json=json,np=np,ROOT=Path('SYNTHETIC_ONLY'),read_json=read_json,read_lines=read_lines,dump=dump,sha=lambda p:'synthetic')
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(module,str(source),'exec'),namespace);namespace['run']()
        need(len(captured)==1,'exactly one synthetic output');out=next(iter(captured.values()))
        references={}
        for pop,indices in [('all_official',list(range(5))),('overlap_excluded',[0,2,3,4])]:
            us=sorted({urls[i] for i in indices});draws=np.random.default_rng(1729).integers(len(us),size=(2000,len(us)));bootstrap={};point={}
            for tag,rows in event_counts.items():
                # Explicit bootstrap URL multiplicities, independent of the
                # production advanced-indexing accumulation.
                byurl={u:tuple(sum(rows[i][j] for i in indices if urls[i]==u) for j in range(3)) for u in us}
                totals=tuple(sum(rows[i][j] for i in indices) for j in range(3));point[tag]=2*totals[0]/(totals[1]+totals[2]);samples=[]
                for draw in draws:
                    multiplicity=Counter(us[int(k)] for k in draw);t=tuple(sum(byurl[u][j]*n for u,n in multiplicity.items()) for j in range(3));samples.append(2*t[0]/(t[1]+t[2]))
                bootstrap[tag]=np.asarray(samples);actual=out['populations'][pop]['models'][tag]
                need(tuple(actual[k] for k in ('correct','predicted','gold'))==totals,pop+'/'+tag+'/Counter totals')
                need(np.isclose(actual['f1'],point[tag]),pop+'/'+tag+'/microF1')
                need(np.allclose(actual['ci95'],np.quantile(samples,[.025,.975])),pop+'/'+tag+'/URL cluster bootstrap')
            for seed in (17,29,43):
                full=f'full_s{seed}';blind=f'roleblind_s{seed}';record=out['populations'][pop]['contrasts'][f'full_minus_roleblind_s{seed}'];delta=bootstrap[full]-bootstrap[blind]
                need(np.isclose(record['difference'],point[full]-point[blind]),pop+f'/paired point seed{seed}');need(np.allclose(record['ci95'],np.quantile(delta,[.025,.975])),pop+f'/paired URL CI seed{seed}')
            for arm in ('full','roleblind','frozen_encoder'):
                tags=[f'{arm}_s{s}' for s in (17,29,43)];actual=out['populations'][pop]['three_fixed_seed_means'][arm];values=[point[t] for t in tags];mean_boot=np.mean([bootstrap[t] for t in tags],axis=0)
                need(np.isclose(actual['mean_f1'],np.mean(values)) and np.allclose(actual['seed_range'],[min(values),max(values)]),pop+'/'+arm+'/fixed seed summary');need(np.allclose(actual['example_bootstrap_ci95'],np.quantile(mean_boot,[.025,.975])),pop+'/'+arm+'/fixed seed mean uncertainty')
            need(out['populations'][pop]['events']==len(indices) and out['populations'][pop]['source_urls']==len(us),pop+'/overlap population counts');references[pop]=point
        expected_gates={str(s):dict(full_f1_at_least_40=references['all_official'][f'full_s{s}']>=.4,full_roleblind_gap_at_least_10=references['all_official'][f'full_s{s}']-references['all_official'][f'roleblind_s{s}']>=.1) for s in (17,29,43)}
        need(out['task_gates']==expected_gates and out['task_all_seeds_pass']==all(all(v.values()) for v in expected_gates.values()),'per-seed gate conjunction');need(out['overlap_flagged_events']==1 and not out['selection_on_test'],'fixed overlap and no TEST selection')
        for tag,record in out['error_breakdown'].items():need(record['total_queries']==len(queries)==sum(record['counts'].values()),tag+'/exclusive complete error categories')
        # A single failed training seed must fail the conjunction; a pooled
        # mean or two successful seeds must not conceal it.
        fixtures['full_s43_epoch3_test_official.jsonl']=fixtures['roleblind_s43_epoch3_test_official.jsonl']
        summary['models']['full_s43']['metrics']=summary['models']['roleblind_s43']['metrics'];captured.clear()
        with contextlib.redirect_stdout(io.StringIO()):namespace['run']()
        failed_seed=next(iter(captured.values()));need(not failed_seed['task_all_seeds_pass'] and not any(failed_seed['task_gates']['43'].values()),'one failed seed fails the study task gate');need(all(failed_seed['task_gates']['17'].values()) and all(failed_seed['task_gates']['29'].values()),'failed seed does not change other seed gates')
        need(all(str(p).startswith('SYNTHETIC_ONLY') for p in read_paths),'all analyzer reads intercepted in synthetic fixture')
        need(digest(source)==before,'source unchanged during review')
    except Exception:failures.append(traceback.format_exc())
    report=dict(status='NO_BLOCKING_FORMULA_BUG_FOUND' if not failures else 'FAIL',checks=checks,failures=failures,source_sha256=before,reviewer='Training runner author; independent author of this analyzer review.',reviewed=dict(primary='Exact trigger/span/role Counter intersection, preserving duplicate multiplicity.',bootstrap='Original URL cluster sampling with replacement; common draws across models; paired difference and fixed-seed mean derived per draw.',gates='Each of 3 full models F1>=.40 and matched full-roleblind gap>=.10; conjunction across seeds, matching confirmation_protocol.',overlap='Only predeclared event IDs excluded; official complete TEST remains primary.',tests='Executable AST-isolated analyzer run with synthetic in-memory fixtures; independent explicit cluster-multiplicity reference.'),notes=['The TEST partial-overlap category uses ANY predicted span overlap, whereas prior DEV descriptive boundary-like category required EVERY prediction to overlap. The TEST rule explicitly states this; do not directly compare those category counts as identically defined.','This analyzer relies on upstream validated event/schema/freeze artifacts and prediction hashes; it does not independently validate the causal freeze or bind predictions to selected checkpoints. Those are separate runner/selection audits.','Bootstrap intervals are conditional on these fixed training runs, not estimates of variation over all possible training seeds.'],runtime=dict(device='CPU',production_imported=False,real_test_model_outputs_read=False,model_forward=False,artificial_fixtures_only=True),timestamp_utc=datetime.now(timezone.utc).isoformat())
    (ROOT/'results/test_task_analyzer_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(dict(status=report['status'],checks=checks,failures=failures),ensure_ascii=False));return int(bool(failures))


if __name__=='__main__':raise SystemExit(run())
