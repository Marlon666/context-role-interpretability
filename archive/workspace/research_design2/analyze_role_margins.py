"""Pre-test-frozen descriptive log-odds supplement; no new selection/gates."""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import metrics as ms

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def freeze():
    core={'source_sha256':sha(__file__),'metrics_sha256':sha(ROOT/'metrics.py'),'protocol_sha256':sha(ROOT/'protocol.json'),
      'purpose':'Descriptive supplement because DEV cross-source accuracy approached zero after main-only training. Accuracy floor can hide changes in competing-event scores.',
      'metric':'On source questions where source and experienced events differ, source-gold logit minus experienced-event logit. Exactly log P(source event letter)/P(experienced event letter) for the scored next token; no softmax calibration claim.',
      'models':'For test/permutation/paraphrase: base and all8 full models, plus main_only2seed context_only/answer_only. Primarytest also source2seed context_only/answer_only.',
      'statistics':'Mean signed log-odds and all2x2 paired differences/interaction;5000 family/base bootstrap, seed20261101. Both seeds separately.',
      'interpretation':'Negative means favoring the experienced-event distractor. Descriptive only, not a new pass/fail gate, selection criterion or pure-role representation claim.',
      'scope':'Factual/source task choice; not empathy. Does not by itself distinguish erasure from incompatible continuation.',
      'limitations':['Rows selected only by gold source/experience conflict, never by errors or valid outputs.',
        'Third-option or non-ABC tokens can still win. This two-token log-odds is not accuracy or probability of correct answering.',
        'BF16 logit quantization and adapter-dependent logit scales limit interpretation of magnitude; larger margin does not mean more role information.',
        'All available option orders retained; per-order means/range reported descriptively. Paraphrase challenge has only order0.',
        'Continuous-score effects cannot rescue failed primary behavioral or selectivity decisions.']}
    path=OUT/'role_margin_preregistration.json'
    if path.exists():assert read(path)['frozen']==core
    else:
        assert not list((OUT/'test').glob('*.jsonl')),'Cannot preregister after TEST outputs'
        save(path,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'test_outputs_present':False,'frozen':core})
    return core

def main():
    prereg=read(OUT/'role_margin_preregistration.json');core=prereg['frozen']
    assert core['source_sha256']==sha(__file__) and core['metrics_sha256']==sha(ROOT/'metrics.py')
    assert (OUT/'integrity.json').exists()
    idx=read(OUT/'summary_index.json')['evaluations'];result={};hashes={}
    for split in ('test','permutation','paraphrase'):
        path=ROOT/'data'/f'{split}.jsonl';allrows=lines(path);hashes[str(path.relative_to(ROOT))]=sha(path)
        rows=[r for r in allrows if r['task']=='source' and r['gold_events']['source']!=r['gold_events']['support']]
        names=['base']+[f'{a}_s{s}_step300_full' for s in (17,29) for a in ('main_only','generic','order','source')]
        mech_arms=('main_only','source') if split=='test' else ('main_only',)
        names += [f'{a}_s{s}_step300_{v}' for a in mech_arms for s in (17,29) for v in ('context_only','answer_only')]
        values={}
        for name in names:
            info=idx[split][name];p=ROOT/info['predictions'];assert sha(p)==info['predictions_sha256']
            hashes[str(p.relative_to(ROOT))]=sha(p);pred={p['id']:p for p in lines(p)}
            values[name]=np.array([pred[r['id']]['logits']['ABC'.index(r['correct_letter'])]-
                pred[r['id']]['logits'][r['option_event_indices'].index(r['gold_events']['support'])] for r in rows])
        means={}
        for name,v in values.items():
            orders={str(o):float(v[[r['order']==o for r in rows]].mean()) for o in sorted({r['order'] for r in rows})}
            means[name]={**ms._ratio(rows,v),'mean_by_option_order':orders,'range_over_option_order_means':[min(orders.values()),max(orders.values())]}
        matrices={}
        for arm in mech_arms:
            matrices[arm]={}
            for seed in (17,29):
                prefix=f'{arm}_s{seed}_step300_';names4={'00':'base','11':prefix+'full','10':prefix+'context_only','01':prefix+'answer_only'}
                pairs={f'{a}_minus_{b}':ms._ratio(rows,values[names4[a]]-values[names4[b]]) for a,b in
                       (('11','00'),('10','00'),('01','00'),('10','11'),('01','11'),('01','10'))}
                interaction=values[names4['11']]-values[names4['10']]-values[names4['01']]+values[names4['00']]
                matrices[arm][str(seed)]={'cells':{k:means[v] for k,v in names4.items()},'differences':pairs,
                                           'interaction_full_minus_context_minus_answer_plus_base':ms._ratio(rows,interaction)}
        result[split]={'n_source_conflict_rows':len(rows),'bases':len({r['block_id'] for r in rows}),
                      'families':len({r['family'] for r in rows}),'means':means,'matrices':matrices}
    save(OUT/'role_margin_summary.json',{'complete':True,'preregistration_sha256':sha(OUT/'role_margin_preregistration.json'),
       'source_sha256':sha(__file__),'primary_integrity_sha256':sha(OUT/'integrity.json'),'input_sha256':hashes,
       'splits':result,'changes_primary_decisions':False,'interpretation':core['interpretation']})
    print(json.dumps({'complete':True,'splits':{s:len(v['means']) for s,v in result.items()}}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');args=p.parse_args()
    if args.freeze:freeze();print('Role-margin supplement frozen before TEST')
    else:main()
