"""DEV-only task/implementation feasibility check. No heldout outputs or tuning."""
import json,time
import torch
import dataset as data
from engine import Engine,ROOT,OUT,read,save,rows_save,digest,log,SPECS

def main():
    p=read(ROOT/'protocol.json');OUT.mkdir(exist_ok=True)
    assert not (OUT/'pilot_summary.json').exists(),'Keep the completed pilot immutable'
    save(OUT/'pilot_manifest.json',{'stage':'DEV-only engineering and task feasibility; no test used',
        'sources':{s:digest(ROOT/s) for s in ('protocol.json','dataset.py','engine.py','pilot.py')},'started':time.time()})
    save(OUT/'dataset_check.json',data.self_check())
    engine=Engine(p);before=engine.weight_hash()
    dev=data.build_rows('dev');base=engine.score(dev);rows_save(OUT/'pilot_dev_baseline.jsonl',base)
    by={r['id']:r for r in dev};summary={}
    for task in data.TASKS:
        summary[task]={}
        for condition in ('all','cross','self'):
            ss=[s for s in base if by[s['id']]['task']==task and (condition=='all' or by[s['id']]['condition']==condition)]
            summary[task][condition]={'n':len(ss),'correct':sum(s['strict_correct'] for s in ss),'accuracy':sum(s['strict_correct'] for s in ss)/len(ss)}
    save(OUT/'pilot_baseline_summary.json',summary);log('pilot_baseline_complete',summary=summary)
    cc=data.build_contexts(split='train')
    mainrows=[data.make_question(cc[i*11],('support','factual')[i%2],i%3,i%2) for i in range(8)]
    aux=[data.make_question(cc[i*11],'source',i%3,i%2) for i in range(8)]
    engine.preflight_training(mainrows,aux)
    # Nonzero adapters make implementation checks nontrivial. These diagnostic
    # updates are discarded; all substantive runs reset seed and optimizer.
    engine.reset(991);opt=torch.optim.AdamW(engine.params,lr=2e-4,weight_decay=.01)
    for _ in range(2):
        opt.zero_grad(set_to_none=True);engine.model.train()
        engine.backward_examples(mainrows,1.);engine.backward_examples(aux,1.)
        torch.nn.utils.clip_grad_norm_(engine.params,1.);opt.step()
    opt.zero_grad(set_to_none=True);del opt
    checks=engine.positive_controls(dev,'pilot_nonzero')
    after=engine.weight_hash();assert before==after
    save(OUT/'pilot_summary.json',{'dev_baseline':summary,'microbatch':engine.micro,'checkpointing':engine.checkpointing,
        'original_model_hash':before,'base_weights_unchanged':True,'positive_controls':checks,
        'main_ids':[r['id'] for r in mainrows],'aux_ids':[r['id'] for r in aux],
        'diagnostic_training_steps':2,'diagnostic_adapters_discarded':True,'test_not_evaluated':True})
    log('pilot_complete',baseline=summary)

if __name__=='__main__':main()
