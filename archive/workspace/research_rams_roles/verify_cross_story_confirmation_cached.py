"""Per-seed raw audit and final collection using the completed preparation audit.

No scientific preparation checks or earlier raw audits are rerun. Every cached
audit input SHA is revalidated; only the new seed's raw/statistical work executes.
"""
import argparse
from datetime import datetime,timezone
import json,traceback
from pathlib import Path
import numpy as np
import verify_cross_story_confirmation as auditcode
from verify_causal import compare,sha

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/cross_story_confirmation'
SEEDS=(17,29,43)


def cached_preparation(a):
    review_path=OUT/'preparation_verification.json';review=a.read(review_path)
    a.check(review['status']=='PASS' and review['failed_checks']==0 and review['preparation_only'],'completed annotation audit reusable')
    for path,digest in review['input_sha256'].items():a.file(path,digest)
    freeze=a.read(ROOT/'results/causal_dev_selection_freeze.json');selected=a.read(ROOT/'results/repeated/selected_checkpoint_manifest.json');prep=a.read(OUT/'preparation.json');protocol=a.read(ROOT/'cross_story_confirmation_protocol.json');pairs=a.read(OUT/'pairs.jsonl',True);overlap=a.read(OUT/'overlap_sensitivity.json')
    a.pair_docs={p['id']:p['doc_key'] for p in pairs};a.flagged={r['doc_key'] for r in overlap['records']};data={}
    for logical,directory,split in [('dev',ROOT/'data/confirmation_test','test'),('train',ROOT/'data','train')]:
        path=directory/f'encoded_{split}.npz';a.file(path)
        with np.load(path,allow_pickle=False) as f:arrays={key:f[key].copy() for key in ('start_word','end_word','word_sentence','start_valid','end_valid')}
        data[logical]=dict(arrays=arrays,events=a.read(directory/f'events_{split}.jsonl',True))
    a.derived['coverage']=prep['coverage'];a.derived['reused_preparation']=dict(path=str(review_path),sha256=sha(review_path),status=review['status'],prior_checks=review['checks'],inputs_revalidated=True)
    return freeze,selected,prep,protocol,data,pairs


def run_seed(a,seed):
    freeze,selected,prep,protocol,data,pairs=cached_preparation(a)
    return {str(seed):auditcode.analyze_seed(a,seed,freeze,selected,prep,protocol,data,pairs)}


def collect(a):
    results={};prior={}
    for seed in SEEDS:
        path=OUT/f'seed_{seed}/independent_verification.json';review=a.read(path)
        a.check(review['status']=='PASS' and review['failed_checks']==0,'seed raw/statistics audit passed/'+str(seed));a.equal(set(review['seeds']),{str(seed)},'correct single-seed audit identity')
        for source,digest in review['input_sha256'].items():a.file(source,digest)
        results[str(seed)]=review['seeds'][str(seed)];prior[str(seed)]=dict(path=str(path),sha256=sha(path),checks=review['checks'])
    combined=a.read(OUT/'summary.json');a.equal(combined['seeds'],list(SEEDS),'all three trained seeds included')
    allpass=all(r['decision']['passed'] for r in results.values());cleanpass=all(r['sensitivity_decision']['passed'] for r in results.values());a.equal(combined['confirmed_across_three_seeds'],allpass,'all seed main requirements conjunction');a.equal(combined['sensitivity_all_seeds_pass'],cleanpass,'all seed sensitivity requirements conjunction')
    compare(a,combined['per_seed_decisions'],{s:r['decision'] for s,r in results.items()},'collected main decisions');compare(a,combined['per_seed_sensitivity'],{s:r['sensitivity_decision'] for s,r in results.items()},'collected sensitivity decisions')
    for seed,h in combined['result_hashes'].items():a.file(OUT/f'seed_{seed}/summary.json',h)
    a.derived.update(per_seed_audits=prior,confirmed_across_three_seeds=allpass,sensitivity_all_seeds_pass=cleanpass)
    return results


def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--seed',type=int,choices=SEEDS);group.add_argument('--collect',action='store_true');args=parser.parse_args();a=auditcode.Audit();results={};a.file(__file__);a.file(ROOT/'verify_cross_story_confirmation.py')
    try:results=collect(a) if args.collect else run_seed(a,args.seed)
    except Exception as exc:a.check(False,'audit exception',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
    for path,digest in list(a.hashes.items()):a.equal(sha(path),digest,'audited input unchanged/'+path)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,seeds=results,derived=a.derived,input_sha256=a.hashes,mode='collection_of_individually_verified_seeds' if args.collect else 'single_seed_raw_and_statistics',authorship='Independent author of cross-story verification, not the cross-story production runner/analysis; authored earlier base training runner.',runtime=dict(device='CPU',GPU_used=False,model_forward=False,production_runner_imported=False,recomputed_preparation=False,recomputed_prior_seed_raw=False),limitations=['All-run norm checks use saved scalar/per-token records; entire TEST hidden-vector tensors were not independently replayed.','Source bootstrap is conditional on fixed TRAIN donors and trained checkpoints.','Passing the narrow intervention criteria does not identify a unique abstract role variable or eliminate role-word, answer-type and event-schema explanations.'],timestamp_utc=datetime.now(timezone.utc).isoformat())
    path=OUT/('independent_verification.json' if args.collect else f'seed_{args.seed}/independent_verification.json');path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf8')
    scientific={s:dict(main=r['decision'],sensitivity=r['sensitivity_decision'],opposite=r['layers']['2']['opposite_order']) for s,r in results.items()}
    print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,first_failures=a.failures[:3],scientific=scientific),ensure_ascii=False,default=str));return int(bool(a.failed))


if __name__=='__main__':raise SystemExit(main())
