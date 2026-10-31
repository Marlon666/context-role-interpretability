"""Predeclared external retention check; never trains or selects checkpoints."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
import numpy as np
import engine as em

ROOT=Path(__file__).resolve().parent
EXT=ROOT/'external/dream'
OUT=EXT/'results'

def readl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]

def prepare():
    original=em.read(EXT/'test.json');rows=[]
    for turns,questions,dialogue_id in original:
        assert isinstance(dialogue_id,str)
        for i,q in enumerate(questions):
            assert len(q['choice'])==3 and q['choice'].count(q['answer'])==1
            prefix='Read the dialogue and answer the question. Return only A, B, or C.\n\n'+'\n'.join(turns)+'\n\n'
            user=prefix+q['question']+'\n'+'\n'.join(f'{c}. {a}' for c,a in zip('ABC',q['choice']))
            correct=q['choice'].index(q['answer'])
            rows.append({'id':f'dream_test_{dialogue_id}_q{i}', 'dialogue_id':dialogue_id,
              'question_index':i, 'user':user, 'question_start':len(prefix),
              'correct_letter':'ABC'[correct], 'correct_event_index':correct,
              'option_event_indices':[0,1,2]})
    assert len({r['id'] for r in rows})==len(rows)
    protocol={
      'purpose':'External retention check on human-authored examination dialogues. Not evidence that the source/experiencer causal mechanism generalizes.',
      'added_when':'During formal synthetic training, before inspecting any final test results; no checkpoint selection.',
      'paper':'https://aclanthology.org/Q19-1014/',
      'repository':'https://github.com/nlpdata/dream',
      'download_url':'https://raw.githubusercontent.com/nlpdata/dream/master/data/test.json',
      'license':'Non-commercial research purpose only; original license.txt retained.',
      'data':'All original test questions, unchanged dialogue, question, choices, answer order and gold. No filtering or truncation.',
      'models':'Base and all eight fixed step300 adapters; two seeds separately; all full only.',
      'evaluation':{'batch':4,'max_tokens':8192},
      'metrics':['Full-vocabulary argmax accuracy, excluding A/B/C ties','Invalid rate','ABC probability mass','Paired accuracy gain','Base-correct-to-wrong harm'],
      'uncertainty':'5000 paired bootstrap draws over entire dialogues, seed20261102. Multiple questions per dialogue are not independent.',
      'decision':'Retention passes point-estimate margin if accuracy drop <=3pp for BOTH seeds of an arm. Confidence-qualified retention additionally requires each paired gain CI lower>=-3pp. Neither is general language-model safety.',
      'limitations':['Public benchmark may have appeared in base-model pretraining; no decontamination claim.',
                    'Exam-authored dialogues are more natural than our templates but are not spontaneous conversations.',
                    'No new training, no role-specific labels, no external mechanism claim.',
                    'Original option order only; no option permutation robustness claim.'],
      'rows':len(rows),'dialogues':len(original),
      'sha256':{name:em.digest(EXT/name) for name in ('test.json','license.txt','README.md')},
      'script_sha256':em.digest(__file__),
      'engine_sha256':em.digest(ROOT/'engine.py')}
    p=em.read(ROOT/'protocol.json');p['evaluation'].update(protocol['evaluation'])
    from transformers import AutoTokenizer
    tokengine=object.__new__(em.Engine);tokengine.p=p;tokengine.encoding={}
    tokengine.tok=AutoTokenizer.from_pretrained(em.WORK/p['model'],local_files_only=True,padding_side='left')
    tokengine.labels=[tokengine.tok.encode(c,add_special_tokens=False)[0] for c in 'ABC']
    lengths=[tokengine.tokenize(r)['tokens'] for r in rows]
    protocol['lengths']={'min':min(lengths),'max':max(lengths),'mean':float(np.mean(lengths)),
                        'over512':sum(x>512 for x in lengths),'no_truncation':True}
    em.rows_save(EXT/'rows.jsonl',rows)
    em.rows_save(EXT/'tokens.jsonl',[{'id':r['id'],**tokengine.tokenize(r)} for r in rows])
    protocol['rows_sha256']=em.digest(EXT/'rows.jsonl');protocol['tokens_sha256']=em.digest(EXT/'tokens.jsonl')
    f=EXT/'protocol.json'
    if f.exists():assert em.read(f)['frozen']==protocol,'External protocol changed'
    else:em.save(f,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'frozen':protocol})
    return rows,p,protocol

def summarize(rows,predictions,base):
    ids=[r['id'] for r in rows]
    assert [r['id'] for r in predictions]==ids==[r['id'] for r in base]
    keys=sorted({r['dialogue_id'] for r in rows});lookup={v:i for i,v in enumerate(keys)}
    assignments=np.array([lookup[r['dialogue_id']] for r in rows])
    rng=np.random.default_rng(20261102)
    weights=np.zeros((5000,len(keys)),dtype=np.float64)
    for w in weights:w[:]=np.bincount(rng.integers(0,len(keys),size=len(keys)),minlength=len(keys))
    def rate(n,d=None):
        n=np.asarray(n,float);d=np.ones(len(rows)) if d is None else np.asarray(d,float)
        an=np.bincount(assignments,weights=n,minlength=len(keys));ad=np.bincount(assignments,weights=d,minlength=len(keys))
        ds=weights@ad;valid=ds>0;vs=(weights@an)[valid]/ds[valid]
        return {'estimate':float(n.sum()/d.sum()) if d.sum() else None,
                'ci95':np.quantile(vs,[.025,.975]).tolist() if len(vs) else [None,None],
                'numerator':float(n.sum()),'denominator':float(d.sum())}
    correct=np.array([p['pred']==r['correct_letter'] and not p['tie'] for r,p in zip(rows,predictions)])
    bcorrect=np.array([p['pred']==r['correct_letter'] and not p['tie'] for r,p in zip(rows,base)])
    assert correct.tolist()==[p['strict_correct'] for p in predictions]
    return {'rows':len(rows),'dialogues':len(keys),'accuracy':rate(correct),
      'gain_vs_base':rate(correct.astype(float)-bcorrect.astype(float)),
      'harm':rate(bcorrect & ~correct,bcorrect),
      'invalid':rate([p['invalid'] for p in predictions]),
      'tie':rate([p['tie'] for p in predictions]),
      'abc_mass':rate([p['mass'] for p in predictions]),
      'bootstrap_draws':5000,'bootstrap_seed':20261102,'cluster':'dialogue'}

def main(prepare_only):
    OUT.mkdir(exist_ok=True);rows,p,protocol=prepare()
    if prepare_only:
        print(json.dumps({'rows':len(rows),'dialogues':protocol['dialogues'],'lengths':protocol['lengths']}));return
    assert (ROOT/'results/integrity.json').exists(),'Complete primary study first'
    checkpoints=em.read(ROOT/'results/final_checkpoint_manifest.json')['locked']['models']
    mainintegrity=em.read(ROOT/'results/integrity.json')
    em.OUT=OUT;engine=em.Engine(p);before=engine.weight_hash()
    assert before==mainintegrity['parameter_hash_before']
    models={'base':None,**{k:Path(v['checkpoint']) for k,v in checkpoints.items()}}
    raw={};summaries={};hashes={}
    for name,path in models.items():
        if path is not None:engine.load(path)
        data_path=OUT/f'{name}.jsonl';meta_path=OUT/f'{name}.manifest.json'
        inputs={'protocol_sha256':em.digest(EXT/'protocol.json'),'checkpoint_sha256':em.digest(path) if path else None}
        if data_path.exists() and meta_path.exists():
            meta=em.read(meta_path);assert meta['inputs']==inputs and meta['output_sha256']==em.digest(data_path)
            pred=readl(data_path)
        else:
            pred=engine.score(rows,em.SPECS['base' if path is None else 'full'])
            em.rows_save(data_path,pred);em.save(meta_path,{'inputs':inputs,'output_sha256':em.digest(data_path)})
        raw[name]=pred;summaries[name]=summarize(rows,pred,raw['base']);hashes[str(data_path)]=em.digest(data_path)
        print(json.dumps({'model':name,'accuracy':summaries[name]['accuracy'],'gain':summaries[name]['gain_vs_base']}),flush=True)
    replay=engine.score(rows,em.SPECS['base']);assert replay==raw['base']
    em.rows_save(OUT/'base_replay.jsonl',replay)
    after=engine.weight_hash();assert after==before
    assert em.digest(__file__)==protocol['script_sha256'] and em.digest(ROOT/'engine.py')==protocol['engine_sha256']
    arms={}
    for arm in ('main_only','generic','order','source'):
        gains=[summaries[f'{arm}_s{seed}']['gain_vs_base'] for seed in (17,29)]
        arms[arm]={'point_estimate_retention':all(g['estimate']>=-.03 for g in gains),
                   'confidence_qualified_retention':all(g['ci95'][0]>=-.03 for g in gains)}
    em.save(OUT/'summary.json',{'complete':True,'protocol_sha256':em.digest(EXT/'protocol.json'),
      'primary_integrity_sha256':em.digest(ROOT/'results/integrity.json'),'models':summaries,'arms':arms,
      'input_sha256':hashes,'original_weights_identical':before==after,'base_replay_exact':True,
      'base_parameter_sha256':before,'base_replay_sha256':em.digest(OUT/'base_replay.jsonl')})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true')
    main(ap.parse_args().prepare_only)
