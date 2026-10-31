"""Repeat only DEV baseline after removing ambiguous normative reply wording."""
import time
import dataset as data
from engine import Engine,ROOT,OUT,read,save,rows_save,digest,log

def main():
    assert not (OUT/'pilot_clarified_summary.json').exists()
    save(OUT/'pilot_clarified_manifest.json',{'started':time.time(),'test_not_used':True,
         'reason':'Support now explicitly concerns the addressee own experience; other tasks unchanged. Original pilot sources retained.',
         'sources':{s:digest(ROOT/s) for s in ('protocol.json','dataset.py','engine.py','pilot_clarified.py')}})
    save(OUT/'dataset_check_clarified.json',data.self_check())
    e=Engine(read(ROOT/'protocol.json'));rows=data.build_rows('dev');pred=e.score(rows)
    rows_save(OUT/'pilot_clarified_dev_baseline.jsonl',pred)
    by={r['id']:r for r in rows};summary={}
    for task in data.TASKS:
        summary[task]={}
        for condition in ('all','cross','self'):
            ss=[s for s in pred if by[s['id']]['task']==task and (condition=='all' or by[s['id']]['condition']==condition)]
            summary[task][condition]={'n':len(ss),'correct':sum(s['strict_correct'] for s in ss),'accuracy':sum(s['strict_correct'] for s in ss)/len(ss)}
    save(OUT/'pilot_clarified_summary.json',summary);log('clarified_dev_complete',summary=summary)

if __name__=='__main__':main()
