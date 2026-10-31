"""Root's independent annotation/selection checks; no neural model imports."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
from urllib.parse import urlsplit,parse_qsl,urlencode
ROOT=Path(__file__).resolve().parent
def jl(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(u):
 p=urlsplit(u);host=(p.hostname or '').casefold();host=host[4:] if host.startswith('www.') else host
 params=sorted((k,v) for k,v in parse_qsl(p.query,keep_blank_values=True) if not k.casefold().startswith('utm_') and k.casefold() not in ('fbclid','gclid'))
 return host+p.path.rstrip('/')+('?' +urlencode(params) if params else '')
def run():
 out=ROOT/'results/cross_story_confirmation';prep=json.loads((out/'preparation.json').read_text());n=0
 def check(x):
  nonlocal n
  assert x;n+=1
 for p,h in prep['sources'].items():check(sha(ROOT/p)==h)
 for p,h in prep['outputs'].items():check(sha(out/p)==h)
 bank=jl(ROOT/'cross_story_annotation_bank_train.jsonl');rs=jl(out/'eligible_recipients.jsonl');selected=jl(out/'selected_donors.jsonl');cases=jl(out/'pairs.jsonl')
 native=jl(ROOT/'results/causal_confirmation/pairs.jsonl')
 key=lambda r:(r['event_type'],tuple(r['roles']),r['capacity'],tuple(r['role_positions']))
 index=defaultdict(list)
 for d in bank:index[key(d)].append(d)
 expected=[]
 for r in rs:
  candidates=[d for d in index[key(r)] if canon(d['source_url'])!=canon(r['source_url']) and d['text_digest']!=r['text_digest'] and not(set(d['surfaces'])&set(r['surfaces']))]
  for st in ('opposite_order','same_order'):
   pool=[d for d in candidates if (d['order']!=r['order'])==(st=='opposite_order')]
   if pool:
    rank=lambda d:(int.from_bytes(hashlib.sha256(f'31337|{r["id"]}|{st}|{d["id"]}'.encode()).digest()[:8],'little'),d['id'])
    d=min(pool,key=rank)
    expected.append(dict(recipient_id=r['id'],recipient_source_url=r['source_url'],recipient_event_type=r['event_type'],donor_id=d['id'],donor_source_url=d['source_url'],stratum=st,available_donors=len(pool)))
 check(expected==selected)
 check({(r['doc_key'],tuple(r['roles']),r['window_index']) for r in rs}=={(p['doc_key'],tuple(sorted((p['role_a'],p['role_b']))),p['window_index']) for p in native})
 sm={(s['recipient_id'],s['stratum']):s for s in selected};bm={d['id']:d for d in bank};rm={r['id']:r for r in rs}
 check(len(cases)==2*len(selected));check(len({p['id'] for p in cases})==len(cases))
 for p in cases:
  r=rm[p['recipient_pair_id']];d=bm[p['donor_pair_id']];s=sm[(p['recipient_pair_id'],p['stratum'])]
  check(p['donor_pair_id']==s['donor_id']);check(canon(r['source_url'])!=canon(d['source_url']));check(not(set(r['surfaces'])&set(d['surfaces'])))
  a=r['roles'].index(p['role_a']);b=1-a
  for field,expected_value in [('row_a',r['row_indices'][a]),('row_b',r['row_indices'][b]),('donor_row_a',d['row_indices'][a]),('donor_row_b',d['row_indices'][b]),
   ('gold_a',r['gold_spans'][a]),('gold_b',r['gold_spans'][b]),('donor_gold_a',d['gold_spans'][a]),('donor_gold_b',d['gold_spans'][b]),('role_positions',r['role_positions'])]:check(p[field]==expected_value)
  check((r['order']!=d['order'])==(p['stratum']=='opposite_order'))
 reviewed=['cross_story_confirmation_protocol.json','cross_story_confirmation_runner.py','cross_story_engine.py','cross_story_runner.py']
 result=dict(status='NO_BLOCKING_CODE_ISSUE_AND_ANNOTATION_CHECKS_PASS',reviewer='Root, not author of the cross-story implementation; designed part of scientific question.',
  annotation_checks=n,failed_checks=0,reviewed_sources={p:sha(ROOT/p) for p in reviewed},
  source_review=['Guard pins actual selected9 checkpoint manifest, immutable TEST freeze and fixed layer2 before model forward.',
   'Native post-layer hooks and paired donor controls reuse audited DEV math; new parameterized engine preserves all3524 original DEV cases exactly.',
   'FP32 inference, no parameter update, cached role-site states; replay/self/restore and graph endpoints asserted.',
   'Three seed decisions include all-population role/specificity CI positivity and actual-answer criteria on a separately labelled both-correct population.',
   'Source URL bootstrap is conditional on fixedTRAIN donors; overlap sensitivity does not replace full official primary population.'],
  limitations=['This pre-execution source/annotation check does not verify future TEST logits.','Numeric results require later independent raw-output audit.'],gpu_used=False,test_neural_inference=False)
 (out/'independent_pre_execution_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(dict(status=result['status'],annotation_checks=n)))
if __name__=='__main__':run()
