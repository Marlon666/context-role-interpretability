"""Independent pre-execution source/mask review; no model or production imports."""
import ast
from datetime import datetime,timezone
import json
from pathlib import Path
from types import SimpleNamespace
import traceback
import numpy as np
from verify_causal import Audit,sha
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/lexical_control_dev'


def main():
    a=Audit();a.file(__file__)
    try:
        prep=a.read(OUT/'preparation.json');policy=a.read(ROOT/'lexical_control_protocol_draft.json');source=ROOT/'lexical_control_runner.py';text=source.read_text(encoding='utf8');a.file(source)
        for name,h in prep['sources'].items():a.file(ROOT/name,h)
        a.file(OUT/'pairs.jsonl',prep['pairs_sha256']);a.file(OUT/'mask_checks.json',prep['mask_check_sha256']);a.file(prep['checkpoint']['path'],prep['checkpoint']['sha256'])
        original=a.read(ROOT/'results/cross_story_dev/pairs.jsonl',True);pairs=a.read(OUT/'pairs.jsonl',True);expected=[dict(p,original_pair_index=i) for i,p in enumerate(original) if p['stratum']=='opposite_order'];a.equal(pairs,expected,'exact old opposite-order population and fixed donors');a.equal(len(pairs),1762,'all1762 directions');a.equal(prep['seed'],17,'seed17 fixed');a.equal(prep['layer'],2,'layer2 fixed');a.equal(prep['threshold'],0,'old threshold0 fixed')
        base=a.read(ROOT/'data/prepared_manifest.json')
        for name,h in base['output_hashes'].items():a.file(name,h)
        path=ROOT/'data/encoded_train.npz';a.file(path)
        with np.load(path,allow_pickle=False) as f:ids=f['input_ids'];mask=f['input_mask']
        tree=ast.parse(text);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('mode_data','vector')];namespace=dict(np=np,old=SimpleNamespace(SEEDS=(103,211,307,401)));module=ast.Module(body=functions,type_ignores=[]);ast.fix_missing_locations(module);exec(compile(module,str(source),'exec'),namespace)
        data=dict(arrays=dict(input_ids=ids,input_mask=mask));ranges={}
        for mode in ('N','P','R'):
            result=namespace['mode_data'](data,mode);actual=result['arrays']['input_mask'];want=np.zeros_like(mask)
            if mode=='N':want=mask;a.check(result is data,'N reuses exactly original donor data')
            elif mode=='P':want[:,np.arange(64)]=mask[:,np.arange(64)]
            else:
                for row in range(len(mask)):
                    active=[0,1,2,63]+[j for j in range(3,11) if mask[row,j]];want[row,active]=mask[row,active]
            a.array(actual,want,mode+'/entire mask exact',0,0);a.check(result['arrays']['input_ids'] is ids,mode+'/all IDs unchanged');a.check(np.all(actual<=mask),mode+'/no newly activated padding');ranges[mode]=[int(actual.sum(1).min()),int(actual.sum(1).max())]
            for p in pairs:a.array(actual[p['donor_row_a']],actual[p['donor_row_b']],mode+'/DA DB equal masks',0,0)
        a.check(np.all(ids[:,0]==101) and np.all(ids[:,63]==102) and np.all(ids[:,1:3]==[2535,1024]),'actual CLS role colon SEP IDs');a.check(np.all(mask[:,[0,1,2,63]]==1),'structural anchors always active')
        for stem,ref in prep['references'].items():
            mp=ROOT/'results/cross_story_dev/raw'/f'{stem}.json';meta=a.read(mp);a.file(mp,ref['metadata_sha256']);a.equal(meta['sha256'],ref['raw_sha256'],'old raw reference binding');a.file(mp.with_suffix('.npz'),ref['raw_sha256'])
        # Check signed paired differences use each same case's N reference.
        conditions={name:dict(A_exact=False,B_exact=False,margin=0.) for name in ('natural_a','natural_b','same_role','cross_role','self','random_103','random_211','random_307','random_401')}
        conditions['cross_role'].update(B_exact=True,margin=6.);conditions['same_role'].update(A_exact=True,margin=1.)
        r=dict(conditions=conditions,N_cross_B=False,N_same_A=True,agreement_N_cross=False,agreement_natural_B=True);a.array(namespace['vector'](r),[1,1,0,0,5,6,1,1,0,0,1],'signed within-case metric vector',0,0)
        a.equal(policy['statistics_and_decision']['noninferiority_margin'],.05,'predeclared5pp tolerance');a.derived.update(mask_key_ranges=ranges,directions=len(pairs),recipient_urls=len({p['canonical_source_url'] for p in pairs}))
    except Exception as error:a.check(False,'review exception',dict(error=str(error),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.equal(sha(path),h,'review input immutable/'+path)
    result=dict(status='NO_BLOCKING_CODE_ISSUE' if not a.failed else 'FAIL',checks=a.checks,failed_checks=a.failed,failures=a.failures,input_sha256=a.hashes,derived=a.derived,source_review=['N/P/R each own a donor-row cache; recipient cache and forward input always use unchanged DEV inputs/masks.','P preserves original0..63 mask; R keeps CLS, role label and colon, active role tokens and prefix SEP; IDs and positions never change.','For every mode old.values_for uses that mode same-story D_A/D_B states, common deterministic Gaussian directions, and norm of D_B-D_A centered on D_A.','Every hook is removed in finally; self/replay/restores and all9 N reference logits are checked; P/R visible-pattern state invariance and finite donor states/logits are asserted.','No accuracy is assigned to masked donor extraction outputs. Their states are diagnostic objects.','All paired noninferiority values use fixed natural-recipient-both-correct cases, canonical source-URL cluster bootstrap and lower95percent bound strictly above minus0.05 for both B success and A retention.','Retained-mode decision also requires original support, A retention>=.75, positive all-case margin specificity CI and positive fixed-subset B-minus-random CI.','P/R success is alternative-state sufficiency under this intervention; it cannot prove natural donor non-use, absence of recipient-context use or abstract relational understanding.'],runtime=dict(CPU_only=True,GPU_used=False,model_forward=False,production_modules_imported=False,AST_only_pure_mask_and_vector_functions_executed=True),timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'independent_code_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf8');print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,failures=a.failures[:3],derived=a.derived),ensure_ascii=False,default=str));return int(bool(a.failed))


if __name__=='__main__':raise SystemExit(main())
