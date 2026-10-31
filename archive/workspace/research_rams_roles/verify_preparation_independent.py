"""Independent CPU audit; does not import the preparation or training code."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'research_scope_review/sources/rams/RAMS_1.0c'

def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def check(condition, message):
    if not bool(condition): raise AssertionError(message)

def main():
    manifest=json.loads((ROOT/'data/prepared_manifest.json').read_text(encoding='utf-8'))
    protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    tokenizer=AutoTokenizer.from_pretrained(protocol['models']['pretrained_path'],local_files_only=True,use_fast=True)
    token_cache={}
    for name,value in manifest['source_hashes'].items():
        check(digest(ROOT/name)==value,'changed source '+name)
    for family in ('input_hashes','output_hashes'):
        for path,value in manifest[family].items():check(digest(path)==value,'changed '+path)
    check(not manifest['test_neural_inference'],'test scope')
    check(not (ROOT/'data/encoded_test.npz').exists(),'unexpected test features')
    ontology={}
    for line in (SOURCE/'scorer/event_role_multiplicities.txt').read_text().splitlines():
        tokens=line.split();ontology[tokens[0]]=dict(zip(tokens[1::2],map(int,tokens[2::2])))
    stats={}
    for split in ('train','dev'):
        raw={d['doc_key']:d for d in rows(SOURCE/'data'/f'{split}.jsonlines')}
        events={d['doc_key']:d for d in rows(ROOT/'data'/f'events_{split}.jsonl')}
        queries=rows(ROOT/'data'/f'queries_{split}.jsonl')
        records=rows(ROOT/'data'/f'rows_{split}.jsonl')
        expected={}
        for key,event in raw.items():
            trigger=event['evt_triggers'][0]
            gold=defaultdict(list)
            for tr,span,role in event['gold_evt_links']:
                check(tr==trigger[:2],'gold trigger')
                check(role[:3]=='evt' and role[6:9]=='arg','role format')
                gold[role[11:]].append(tuple(span))
            for role,capacity in ontology[trigger[2][0][0]].items():
                expected[key+'::role='+role]=(Counter(gold[role]),capacity)
            check(events[key]['sentences']==event['sentences'],'original text')
            check(events[key]['source_url']==event['source_url'],'source grouping')
            words=[w for sent in event['sentences'] for w in sent]
            pieces=[]
            for word in words:
                if word not in token_cache:
                    token_cache[word]=tokenizer(word,add_special_tokens=False)['input_ids'] or [100]
                pieces.append(token_cache[word])
            check(events[key]['word_subtokens']==pieces,'independent original-word tokenization')
        check(len(queries)==len(expected),'complete ontology role count')
        check({q['id'] for q in queries}==set(expected),'complete ontology role ids')
        with np.load(ROOT/'data'/f'encoded_{split}.npz',allow_pickle=False) as archive:
            data={name:archive[name].copy() for name in archive.files}
            check(len(records)==data['input_ids'].shape[0],'row alignment')
            check(data['input_ids'].shape[1]==512,'sequence length')
            observed_rows=[];blind={};total_gold=0;nulls=0;multis=0;duplicates=0
            for qi,q in enumerate(queries):
                gold,capacity=expected[q['id']]
                check(Counter(map(tuple,q['gold_spans']))==gold,'original gold multiset')
                check(q['capacity']==capacity,'capacity')
                total_gold+=sum(gold.values());nulls+=not gold;multis+=sum(gold.values())>1
                duplicates+=sum(gold.values())-len(gold)
                covered=Counter()
                for ri in q['window_rows']:
                    record=records[ri];observed_rows.append(ri)
                    check(record['query_index']==qi and record['doc_key']==q['doc_key'],'query row id')
                    left,right=record['start_word'],record['end_word_exclusive']
                    local=Counter({span:n for span,n in gold.items() if left<=span[0] and span[1]<right})
                    decoded=Counter()
                    for s,e in data['targets'][ri]:
                        s,e=int(s),int(e)
                        if s==e==0:continue
                        check(64<=s<=e<511,'target passage bounds')
                        check(data['start_valid'][ri,s] and data['end_valid'][ri,e],'word boundaries')
                        check(data['input_mask'][ri,s] and data['input_mask'][ri,e],'target not masked')
                        decoded[(int(data['start_word'][ri,s]),int(data['end_word'][ri,e]))]+=1
                    check(decoded==local,'local target Counter incl duplicates')
                    covered|=decoded
                    slot=(q['doc_key'],record['window_index'])
                    signature=(data['roleblind_ids'][ri].tobytes(),data['roleblind_mask'][ri].tobytes())
                    if slot in blind:check(signature==blind[slot],'roleblind input identity')
                    else:
                        blind[slot]=signature
                        ev=events[q['doc_key']];body=[]
                        for wi in range(left,right):
                            if wi==ev['trigger'][0]:body.append(1)
                            body.extend(ev['word_subtokens'][wi])
                            if wi==ev['trigger'][1]:body.append(2)
                        expected_ids=body+[102]+[0]*(447-len(body))
                        expected_mask=[1]*(len(body)+1)+[0]*(447-len(body))
                        check(np.array_equal(data['input_ids'][ri,64:],expected_ids),'original context bytes/markers')
                        check(np.array_equal(data['input_mask'][ri,64:],expected_mask),'original context mask')
                    check(np.array_equal(data['input_ids'][ri,64:],data['roleblind_ids'][ri,64:]),'passage identity')
                    check(np.array_equal(data['input_mask'][ri,64:],data['roleblind_mask'][ri,64:]),'passage mask identity')
                    check(data['start_valid'][ri,0] and data['end_valid'][ri,0],'null enabled')
                    check(not data['start_valid'][ri,1:64].any() and not data['end_valid'][ri,1:64].any(),'no query answers')
                    for s,e in data['targets'][ri]:
                        if int(s):check(data['word_sentence'][ri,int(s)]==data['word_sentence'][ri,int(e)],'gold sentence constraint')
                check(covered==gold,'complete gold covered by windows')
            check(sorted(observed_rows)==list(range(len(records))),'each prepared row assigned once')
            expected_counts={'role_queries':len(queries),'model_window_rows':len(records),'gold_links':total_gold,
                             'null_role_queries':int(nulls),'multiple_value_role_queries':int(multis),
                             'duplicate_canonical_gold_links':duplicates}
            for name,n in expected_counts.items():check(manifest['statistics'][split][name]==n,'manifest count '+name)
            stats[split]=expected_counts
    schedule=json.loads((ROOT/'data/training_schedule.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(protocol['training']['seed']);n=stats['train']['model_window_rows']
    for epoch in schedule:
        check(epoch['order']==rng.permutation(n).tolist(),'fixed seeded order')
        check([i for batch in epoch['batches'] for i in batch]==epoch['order'],'all batches include tail')
        check(all(0<len(b)<=16 for b in epoch['batches']),'batch sizes')
    out={'status':'PASS','scope':'Independent source-hash, complete ontology/multiset, null and duplicate targets, all-gold coverage, roleblind input identity, schedule and scope checks',
         'counts':stats,'test_neural_inference':False,'prepared_manifest_sha256':digest(ROOT/'data/prepared_manifest.json'),
         'verification_source_sha256':digest(__file__),'remaining':'Model/loss/decoding and training results need separate independent audit.'}
    path=ROOT/'results/verification_preparation_independent.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))

if __name__=='__main__':main()
