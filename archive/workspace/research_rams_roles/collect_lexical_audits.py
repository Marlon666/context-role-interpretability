"""Bind independent raw/statistics audits without rerunning their calculations."""
from datetime import datetime,timezone
import json
from pathlib import Path
from verify_causal import sha
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/lexical_control_dev'


def main():
    files={name:OUT/name for name in ('independent_raw_verification.json','independent_statistics_verification.json')};reports={name:json.loads(path.read_text(encoding='utf8')) for name,path in files.items()};hashes={};failures=[]
    for name,report in reports.items():
        if report['status']!='PASS' or report['failed_checks']:failures.append(name+' did not pass')
        for path,h in report['input_sha256'].items():
            if path in hashes and hashes[path]!=h:failures.append('audits used different input versions: '+path)
            hashes[path]=h
    for path,h in hashes.items():
        if sha(path)!=h:failures.append('input changed after audit: '+path)
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf8'));statistics=reports['independent_statistics_verification.json']['derived'];assert statistics['decisions']==summary['decisions'];concise={}
    for mode,pop in statistics['summaries'].items():
        full=pop['all_eligible'];both=pop['fixed_both_correct'];wrong=pop['natural_B_wrong_nonempty'];concise[mode]=dict(all_cross_B=full['metrics']['cross_B_rate'],fixed_subset_cross_B=both['metrics']['cross_B_rate'],fixed_subset_same_A=both['metrics']['same_A_rate'],B_difference_from_N_ci95=both['ci95']['B_difference_from_N'],A_difference_from_N_ci95=both['ci95']['A_difference_from_N'],wrong_nonempty_fidelity=wrong['metrics']['agreement_natural_B'])
    result=dict(status='PASS' if not failures else 'FAIL',failures=failures,audits={name:dict(path=str(path),sha256=sha(path),status=reports[name]['status']) for name,path in files.items()},scientific_decisions=summary['decisions'],scientific_summary=concise,interpretation='Both P and R fail the predeclared joint5pp noninferiority criterion. Their effects remain above random controls. P is close to the noninferiority boundary; R reduces conditional B success by10pp. Neither successful role switching nor failure of this masking control establishes abstract role understanding or necessity of donor facts.',model_forward=False,production_files_modified=False,timestamp_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(result,ensure_ascii=False));return int(bool(failures))


if __name__=='__main__':raise SystemExit(main())
