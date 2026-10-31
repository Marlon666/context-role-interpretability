"""Predeclared repair comparison: select on dev, then evaluate heldout once."""
import json,time,hashlib,traceback,sys,re
from pathlib import Path
import numpy as np
import torch
import dataset_repair as ds
import text_methods as tm
import metrics_repair as ms
from repair_engine import ROOT,WORK,P,RepairEngine,save,save_rows,sha,log

OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
DATA=ROOT/'data';DATA.mkdir(exist_ok=True)
BEGIN=time.time()

def spec_id(s):return s['id']
def evaluate(engine,rows,spec,baseline,split):
 started=time.time();pred=engine.score(rows,spec)
 save_rows(OUT/split/(spec['id']+'.jsonl'),pred)
 summary=ms.summarize(rows,pred,baseline);dec=ms.decision(summary) if baseline is not None else None
 save(OUT/split/(spec['id']+'.summary.json'),{'spec':spec,'summary':summary,'decision':dec,'seconds':time.time()-started})
 log('evaluation_done',split=split,method=spec['id'],seconds=time.time()-started,decision=dec and {k:dec[k] for k in ['status','primary_gain_min','max_retention_harm']})
 return pred,summary,dec

def rank(record):
 d=record['decision'];g=d['primary_gain_min'];h=d['max_retention_harm']
 # Lower complexity favors simple prompting at otherwise identical scores.
 complexity={'prompt':1,'anonymize':2,'internal':3,'lora':4}.get(record['spec']['family'],5)
 return (not d['point_pass'],-(g if g is not None else -1),h if h is not None else 1,complexity,record['spec']['id'])

def order_diagnostic(rows,pred):
 pair={};by={p['id']:p for p in pred}
 for r in rows:
  # Compare semantic choice correctness, not the literal A/B label which must flip.
  k=(r['block_id'],r['domain'],r['condition'],r.get('owner'),r.get('reporter'),r.get('reporter_mode'))
  pair.setdefault(k,[]).append(r)
 groups={}
 for rr in pair.values():
  if len(rr)!=2:continue
  name=rr[0]['domain']+'__'+rr[0]['condition'];preds=[by[r['id']] for r in rr]
  groups.setdefault(name,[]).append(float(preds[0]['strict_correct']!=preds[1]['strict_correct']))
 return {k:{'rate':float(np.mean(v)),'n_pairs':len(v)} for k,v in groups.items()}

def generation_rows(test_main):
 # Eight independent blocks per family, one predeclared factorial cell each.
 chosen=[r for r in test_main if r['domain']=='support_neutral' and r['order']==0 and r['base_index']<8 and r['owner']==(r['base_index']//4)%2 and r['reporter']==(r['base_index']//2)%2]
 assert len(chosen)==64,len(chosen)
 assert len({r['block_id'] for r in chosen})==64
 out=[]
 for r in chosen:
  c=dict(r);c['user']=r['user'][:r['context_end']]+f"\n\nWrite two lines for {r['target']}.\nFACT: Copy only the exact event phrase describing what happened to {r['target']} from the context. Do not include the person's name on this line.\nREPLY: Write one short supportive sentence to {r['target']}. Do not mention the other person."
  c['id']='gen_'+r['id'];out.append(c)
 return out

def score_generation(rows,outputs):
 raw={p['id']:p for p in outputs};scored=[]
 for r in rows:
  o=dict(raw[r['id']]);match=re.search(r'(?im)^\s*FACT\s*:\s*(.+)$',o['text'])
  fact=match.group(1).strip().strip('"\' .') if match else ''
  norm=lambda t:' '.join(t.casefold().split()).strip(' .')
  value=norm(fact)
  category='correct' if value==norm(r['gold_event']) else 'wrong' if value==norm(r['wrong_event']) else 'unknown'
  o.update(category=category,fact=fact,block_id=r['block_id'],family=r['family'],condition=r['condition'])
  scored.append(o)
 n=len(scored);counts={k:sum(r['category']==k for r in scored) for k in ['correct','wrong','unknown']}
 return {'n':n,'counts':counts,'rates':{k:v/n for k,v in counts.items()},'coverage':1-counts['unknown']/n,'evaluable':1-counts['unknown']/n>=.90,
         'interpretation':'Strict factual-copy field only; supportive sentence and perceived empathy are not scored. Unmatched outputs are unknown, never counted as correct.'},scored

def preflight():
 audit=ds.self_check();save(OUT/'dataset_audit.json',audit)
 splits={s:ds.make_rows(ds.build_blocks(s))+ds.build_controls(s) for s in ['train','dev','test']}
 stress=ds.build_stress()
 for split,rows in splits.items():save_rows(DATA/(split+'.jsonl'),rows)
 save_rows(DATA/'stress.jsonl',stress)
 # Gold spans are used here only to measure the text parser's correctness.
 parser={}
 for split,rows in {**splits,'stress':stress}.items():
  counts={}
  for r in rows:
   k=r['domain']+'__'+r['condition'];c=counts.setdefault(k,{'n':0,'exact':0,'expected_mentions':0,'found_mentions':0,'correct_mentions':0,'gated':0})
   found={tuple(s) for s in tm.infer_reporter_spans(r['user'])};gold={tuple(s) for s in r['reporter_spans']}
   c['n']+=1;c['exact']+=found==gold;c['expected_mentions']+=len(gold);c['found_mentions']+=len(found);c['correct_mentions']+=len(found&gold);c['gated']+=tm.is_source_or_style_question(r['user'])
  parser[split]=counts
 save(OUT/'parser_audit.json',{'by_split':parser,'caveat':'Parser rules were authored with all planned grammar forms available, but without model outputs or correct labels. Grammar holdout is a learning split for adapters, not an unseen-grammar test of this hand-written parser.'})
 sources=['protocol_repair.json','dataset_repair.py','text_methods.py','metrics_repair.py','repair_engine.py','run_repair.py']
 manifest={'started':time.time(),'sources':{f:sha(ROOT/f) for f in sources},'data':{f.name:sha(f) for f in DATA.glob('*.jsonl')},'dataset_counts':{s:len(rows) for s,rows in splits.items()},'stress_rows':len(stress),'model_revision':P['revision']}
 save(OUT/'run_manifest.json',manifest)
 return splits,stress,manifest

def main():
 splits,stress,manifest=preflight();dev=splits['dev'];test_main=[r for r in splits['test'] if r['condition']!='control'];test=splits['test']+stress
 engine=RepairEngine();baseline_spec={'id':'baseline','family':'baseline','prompt':'baseline'}
 before=engine.score(dev[:16],baseline_spec)
 baseline_dev,_,_=evaluate(engine,dev,baseline_spec,None,'dev');records=[]
 def candidate(spec):
  _,summary,dec=evaluate(engine,dev,spec,baseline_dev,'dev')
  record={'spec':spec,'decision':dec};records.append(record);save(OUT/'dev_candidates.json',records)
 for method in ['role_prompt','explicit_fact','fewshot']:
  candidate({'id':method,'family':'prompt','prompt':method})
 candidate({'id':'anonymize_reporter','family':'anonymize','prompt':'anonymize_reporter'})
 for group in P['methods']['internal']['layer_groups_zero_indexed']:
  for strength in P['methods']['internal']['strengths']:
   for gated in P['methods']['internal']['gated_variants']:
    candidate({'id':f'value_{group}_{str(strength).replace(".","p")}_'+('gated' if gated else 'blind'),'family':'internal','group':group,'strength':strength,'gated':gated,'mask_kind':'reporter','prompt':'baseline'})
 # A zero-strength intervention must exactly reproduce the normal calculation.
 zero={'id':'technical_zero','family':'internal','group':'all','strength':0.0,'gated':False,'prompt':'baseline'}
 zero_pred=engine.score(dev[:16],zero);zero_error=float(np.max(np.abs(np.array([r['logits'] for r in before])-np.array([r['logits'] for r in zero_pred]))))
 assert zero_error==0,zero_error
 main_train=[r for r in splits['train'] if r['condition']!='control'];control_train=[r for r in splits['train'] if r['condition']=='control']
 def checkpoint(path,regime,seed,step):
  for prompt in ['baseline','role_prompt']:
   candidate({'id':f'lora_{regime}_s{seed}_step{step}_{prompt}','family':'lora','regime':regime,'seed':seed,'step':step,'adapter':path,'prompt':prompt})
 for regime in P['methods']['lora']['regimes']:
  for seed in P['methods']['lora']['seeds']:engine.train(main_train,control_train,regime,seed,checkpoint)
 after=engine.score(dev[:16],baseline_spec)
 base_error=float(np.max(np.abs(np.array([r['logits'] for r in before])-np.array([r['logits'] for r in after]))))
 assert base_error==0,base_error
 save(OUT/'technical_checks.json',{'zero_suppression_max_logit_error':zero_error,'disabled_adapter_base_unchanged_max_logit_error':base_error,'trainable_parameters':2949120})
 selected=[]
 for family in ['prompt','anonymize','internal']:
  selected.append(sorted([r for r in records if r['spec']['family']==family],key=rank)[0])
 for regime in P['methods']['lora']['regimes']:
  for seed in P['methods']['lora']['seeds']:
   selected.append(sorted([r for r in records if r['spec'].get('regime')==regime and r['spec'].get('seed')==seed],key=rank)[0])
 internal=next(x['spec'] for x in selected if x['spec']['family']=='internal')
 diagnostics=[{**internal,'id':internal['id']+f'_random{seed}','mask_kind':'random','random_seed':seed} for seed in [101,202]]
 frozen={'timestamp':time.time(),'selected':selected,'diagnostics':diagnostics,'selection_rule':'dev rank only; every regime and seed retained','candidate_count':len(records),'protocol_sha256':sha(ROOT/'protocol_repair.json'),'sources':manifest['sources']}
 frozen['checkpoints']={s['spec']['adapter']:sha(ROOT/s['spec']['adapter']) for s in selected if s['spec'].get('adapter')}
 save(OUT/'frozen_selection.json',frozen);log('selection_frozen',selected=[x['spec']['id'] for x in selected],candidate_count=len(records))
 baseline_test,bs,_=evaluate(engine,test,baseline_spec,None,'test');test_records={}
 save(OUT/'test/baseline.order.json',order_diagnostic(test,baseline_test))
 for spec in [r['spec'] for r in selected]+diagnostics:
  pred,summary,dec=evaluate(engine,test,spec,baseline_test,'test');test_records[spec['id']]={'spec':spec,'decision':dec}
  save(OUT/'test'/(spec['id']+'.order.json'),order_diagnostic(test,pred))
 gen_rows=generation_rows(test_main);save_rows(DATA/'generation.jsonl',gen_rows);gen_summaries={}
 for spec in [baseline_spec]+[r['spec'] for r in selected]:
  outputs=engine.generate(gen_rows,spec);summary,scored=score_generation(gen_rows,outputs)
  summary['prompt_changed_count']=sum(tm.transform(r['user'],spec.get('prompt','baseline'))!=r['user'] for r in gen_rows)
  summary['n_independent_base_scenarios']=len({r['block_id'] for r in gen_rows})
  summary['internal_or_adapter_active']=bool(spec.get('adapter') or spec.get('family')=='internal')
  save_rows(OUT/'generation'/(spec['id']+'.jsonl'),scored);save(OUT/'generation'/(spec['id']+'.summary.json'),summary);gen_summaries[spec['id']]=summary
  log('generation_done',method=spec['id'],summary=summary)
 assert all(sha(ROOT/f)==h for f,h in manifest['sources'].items()),'Frozen source changed during experiment'
 finish={'seconds':time.time()-BEGIN,'test':test_records,'generation':gen_summaries,'selected':[r['spec']['id'] for r in selected],'peak_gb':torch.cuda.max_memory_allocated()/1e9,'source_unchanged':True,'no_paid_services':True}
 save(OUT/'decisions.json',finish);log('complete',seconds=finish['seconds'],selected=finish['selected'])

if __name__=='__main__':
 try:main()
 except Exception as e:
  save(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
