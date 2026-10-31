"""Check exported provenance, result arithmetic, evidence scope, and English source syntax."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]

def main():
    failures=[]
    def check(condition,message):
        if not condition:
            failures.append(message)
    manifest=json.loads((ROOT/'manifests/export_provenance.json').read_text(encoding='utf-8'))
    for entry in manifest['records']:
        p=ROOT/entry['path']
        check(p.is_file(),f'Missing exported file: {entry["path"]}')
        if p.is_file():
            actual=hashlib.sha256(p.read_bytes()).hexdigest()
            check(actual==entry['export_sha256'],f'Export changed: {entry["path"]}')
            if entry['kind']=='byte_identical_scientific_source':
                check(actual==entry['original_sha256'],f'Historical source changed: {entry["path"]}')
    with (ROOT/'benchmarks/rams_full_task.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    check(len(rows)==9,'Expected 3 arms x 3 seeds')
    for row in rows:
        f1=2*int(row['correct'])/(int(row['predicted'])+int(row['gold_links']))
        check(abs(f1-float(row['f1']))<1e-12,'F1 inconsistent with counts: '+str(row))
        check(int(row['events'])==871 and int(row['gold_links'])==2023,'Wrong full-task population')
    full=[float(r['f1']) for r in rows if r['model']=='full']
    check(abs(sum(full)/3-0.4556042253414805)<1e-10,'README full-task mean differs from evidence')
    cross=json.loads((ROOT/'benchmarks/rams_cross_story.json').read_text(encoding='utf-8'))
    for entry in cross['seeds']:
        all_group=entry['groups']['all_eligible']
        selected=entry['groups']['recipient_both_correct']
        check(all_group['count']==1456,'Unexpected cross-story denominator')
        check(0.17<selected['count']/1456<0.22,'Both-correct coverage must remain explicit')
        check(all_group['metrics']['cross_B_rate']<0.45,'All-case result confused with conditional success')
    lexical=json.loads((ROOT/'benchmarks/rams_lexical_control.json').read_text(encoding='utf-8'))
    for mode in ('P','R'):
        m=lexical['metrics'][mode]
        passes=m['B_difference_from_N_ci95'][0]>-0.05 and m['A_difference_from_N_ci95'][0]>-0.05
        check(not passes and not lexical['decisions'][mode]['retained_control_effect'],f'Incorrect noninferiority verdict: {mode}')
    count=0
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if any(part in ('.git','.runs','.assets','.venv','__pycache__') for part in rel.parts) or not p.is_file():
            continue
        count+=1
        check(p.suffix not in ('.safetensors','.pt','.pth','.bin','.npz','.jsonl','.jsonlines'),f'Large/raw artifact in repository: {rel}')
        if p.suffix in ('.py','.md','.json','.csv','.txt','.yml'):
            content=p.read_text(encoding='utf-8-sig')
            check(re.search(r'[\u4e00-\u9fff]',content) is None,f'Non-English editorial text: {rel}')
            if p.suffix=='.py':
                try: ast.parse(content,filename=str(rel))
                except SyntaxError as error: failures.append(str(error))
            if p.suffix=='.json':
                try: json.loads(content)
                except ValueError as error: failures.append(str(error))
            if p.suffix=='.md':
                for target in re.findall(r'\]\(([^)]+)\)',content):
                    if not re.match(r'\w+://|mailto:|#',target):
                        check((p.parent/target.split('#')[0]).exists(),f'Broken local link in {rel}: {target}')
    print(json.dumps({'status':'FAIL' if failures else 'PASS','files_checked':count,'provenance_records':len(manifest['records']),'failures':failures},indent=2))
    if failures: raise SystemExit(1)

if __name__=='__main__': main()
