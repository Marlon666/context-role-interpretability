"""Annotation-only donor feasibility: no model imports, weights, logits or TEST reads."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def read_lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def digest(*items):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,items)).encode()).digest()[:8], 'little')

def surface(words, span):
    return ' '.join(words[span[0]:span[1]+1]).casefold().strip()

def eligible(split):
    events = {x['doc_key']:x for x in read_lines(ROOT/f'data/events_{split}.jsonl')}
    queries = read_lines(ROOT/f'data/queries_{split}.jsonl')
    rows = read_lines(ROOT/f'data/rows_{split}.jsonl')
    with np.load(ROOT/f'data/encoded_{split}.npz', allow_pickle=False) as archive:
        a = {name:archive[name] for name in ('start_word','end_word','input_mask','input_ids')}
    bydoc = defaultdict(list)
    for qi,q in enumerate(queries):
        if len(q['gold_spans']) == 1: bydoc[q['doc_key']].append(qi)
    manifest = json.loads((ROOT/'data/prepared_manifest.json').read_text(encoding='utf-8'))
    rolepos = manifest['configuration']['query_field_positions']['role']
    out = []
    for doc in sorted(bydoc):
        qids = sorted(bydoc[doc], key=lambda qi:(queries[qi]['role'],qi))
        words = [w for sentence in events[doc]['sentences'] for w in sentence]
        for j,ai in enumerate(qids):
            for bi in qids[j+1:]:
                qa,qb = queries[ai],queries[bi]
                ga,gb = qa['gold_spans'][0],qb['gold_spans'][0]
                if not (ga[1]<gb[0] or gb[1]<ga[0]) or qa['capacity'] != qb['capacity']: continue
                ar = {rows[r]['window_index']:r for r in qa['window_rows']}
                br = {rows[r]['window_index']:r for r in qb['window_rows']}
                chosen = None
                for wi in sorted(set(ar)&set(br)):
                    ra,rb=ar[wi],br[wi]
                    if all(np.any(a['start_word'][ra]==g[0]) and np.any(a['end_word'][ra]==g[1]) for g in (ga,gb)):
                        chosen=(wi,ra,rb); break
                if chosen is None: continue
                wi,ra,rb=chosen
                if not np.array_equal(a['input_mask'][ra],a['input_mask'][rb]): continue
                pos=[p for p in rolepos if a['input_mask'][ra,p]]
                outside=np.ones(512,dtype=bool);outside[pos]=False
                assert np.array_equal(a['input_ids'][ra,outside],a['input_ids'][rb,outside])
                assert np.any(a['input_ids'][ra,pos]!=a['input_ids'][rb,pos])
                out.append(dict(id=f'{split}:{doc}::{qa["role"]}|{qb["role"]}::w{wi}',split=split,
                    doc_key=doc,source_url=qa['source_url'],event_type=qa['event_type'],
                    roles=[qa['role'],qb['role']],capacity=qa['capacity'],role_positions=pos,
                    query_indices=[ai,bi],row_indices=[ra,rb],window_index=wi,gold_spans=[ga,gb],
                    surfaces=[surface(words,ga),surface(words,gb)],order=1 if ga[0]<gb[0] else -1,
                    text_digest=hashlib.sha256(' '.join(words).casefold().encode()).hexdigest()))
    return out

def summarize(records):
    return dict(unordered_pairs=len(records),directed_pairs=2*len(records),
        events=len({x['doc_key'] for x in records}),source_urls=len({x['source_url'] for x in records}),
        event_types=len({x['event_type'] for x in records}),role_pairs=len({tuple(x['roles']) for x in records}))

def key(p): return (p['event_type'],tuple(p['roles']),p['capacity'],tuple(p['role_positions']))

def analyze(recipients, donors, enforce_distinct_surfaces):
    index=defaultdict(list)
    for d in donors:index[key(d)].append(d)
    selected=[];stats={}
    for r in recipients:
        ds=[d for d in index[key(r)] if d['source_url']!=r['source_url'] and d['text_digest']!=r['text_digest']
            and (not enforce_distinct_surfaces or not(set(d['surfaces'])&set(r['surfaces'])))]
        for stratum in ('opposite_order','same_order'):
            candidates=[d for d in ds if (d['order']!=r['order'])==(stratum=='opposite_order')]
            if not candidates:continue
            d=min(candidates,key=lambda d:(digest(31337,r['id'],stratum,d['id']),d['id']))
            selected.append(dict(recipient_id=r['id'],recipient_source_url=r['source_url'],recipient_event_type=r['event_type'],
                donor_id=d['id'],donor_source_url=d['source_url'],stratum=stratum,available_donors=len(candidates)))
    for s in ('opposite_order','same_order'):
        ss=[x for x in selected if x['stratum']==s]
        stats[s]=dict(unordered_recipients=len(ss),directed_recipients=2*len(ss),recipient_urls=len({x['recipient_source_url'] for x in ss}),
            donor_urls=len({x['donor_source_url'] for x in ss}),event_types=len({x['recipient_event_type'] for x in ss}),
            selected_unique_donor_events=len({x['donor_id'].split('::')[0] for x in ss}),
            maximum_reuses_of_one_donor=max([sum(y['donor_id']==x['donor_id'] for y in ss) for x in ss],default=0))
    os={x['recipient_id'] for x in selected if x['stratum']=='opposite_order'}
    same={x['recipient_id'] for x in selected if x['stratum']=='same_order'}
    stats['both_order_strata_unordered_recipients']=len(os&same)
    return stats,selected

def main():
    train,dev=eligible('train'),eligible('dev')
    for name,records in (('bank_train',train),('recipients_dev',dev)):
        (ROOT/f'cross_story_annotation_{name}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf-8')
    result=dict(scope='ANNOTATIONS_AND_PREPARED_INPUTS_ONLY_NO_NEURAL_OR_TEST_READS',
        base_populations=dict(train=summarize(train),dev=summarize(dev)),donor_options={})
    for split,pool in (('dev',dev),('train',train)):
        for distinct in (False,True):
            name=f'{split}_donors_'+('cross_story_answer_surfaces_disjoint' if distinct else 'surface_unrestricted')
            stats,selected=analyze(dev,pool,distinct)
            result['donor_options'][name]=stats
            (ROOT/f'cross_story_annotation_pairs_{name}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')
    result['input_sha256']={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'data/prepared_manifest.json']+
        [ROOT/f'data/{name}_{split}.{ext}' for split in ('train','dev') for name,ext in [('events','jsonl'),('queries','jsonl'),('rows','jsonl'),('encoded','npz')]]}
    result['analysis_code_sha256']=sha(__file__)
    (ROOT/'cross_story_coverage.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
