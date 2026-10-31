"""Author-side CPU checks of repeated schedules and complete TEST preparation.
No production imports or model forward. Independent-author review is separate.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'research_scope_review/sources/rams/RAMS_1.0c'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()]


def main():
    checks=0;failures=[];hashes={}
    def check(ok,name):
        nonlocal checks
        checks+=1
        if not bool(ok):failures.append(name)
    def consumed(path,expected=None):
        value=sha(path);hashes[str(Path(path).resolve())]=value
        if expected is not None:check(value==expected,'sha/'+str(path))
    rp=ROOT/'results/repeated/preparation_manifest.json';m=read(rp);consumed(rp);p=read(ROOT/'repetition_protocol.json');consumed(ROOT/'repetition_protocol.json');old=read(ROOT/'protocol.json');consumed(ROOT/'protocol.json');bp=read(ROOT/'data/prepared_manifest.json');consumed(ROOT/'data/prepared_manifest.json')
    for name,h in m['sources'].items():consumed(ROOT/name,h)
    for family in ('protected_pilot_hashes','schedule_hashes'):
        for name,h in m[family].items():consumed(name,h)
    for name in ('epochs','batch_size','encoder_learning_rate','head_learning_rate','weight_decay','gradient_clip_norm','warmup_fraction'):check(p[name]==old['training'][name],'identical hyperparameter/'+name)
    check(p['new_seeds']==[29,43] and p['arms']==['full','frozen_encoder','roleblind'],'complete repeated seeds/arms')
    n=bp['statistics']['train']['model_window_rows'];orders={}
    for seed in (29,43):
        path=ROOT/'data/repeated'/f'schedule_s{seed}.json';records=read(path);consumed(path);rng=np.random.default_rng(seed)
        for ep in records:
            expected=rng.permutation(n).tolist();check(ep['order']==expected,'independent shuffle/'+str(seed)+'/'+str(ep['epoch']));check(ep['batches']==[expected[i:i+16] for i in range(0,n,16)],'batch partition/'+str(seed)+'/'+str(ep['epoch']))
        check([r['epoch'] for r in records]==[1,2,3],'three fixed epochs');orders[seed]=records[0]['order'];check(sum(len(ep['batches']) for ep in records)==5148,'5148 updates')
    check(orders[29]!=orders[43],'different seeds distinct schedules')
    directory=ROOT/'data/confirmation_test';tm=read(directory/'prepared_manifest.json');consumed(directory/'prepared_manifest.json')
    check(tm['status']=='TEST_PREPARED_CPU_ONLY_NO_MODEL_FORWARD' and not tm['test_neural_inference'],'CPU-only TEST preparation')
    consumed(SOURCE/'data/test.jsonlines',tm['source_sha256']);consumed(ROOT/'prepare_data.py',tm['base_preparation_code_sha256']);consumed(ROOT/'repeat_runner.py',tm['new_preparation_code_sha256']);consumed(rp,tm['repetition_preparation_sha256'])
    for path,h in tm['outputs'].items():consumed(path,h)
    original=lines(SOURCE/'data/test.jsonlines');events=lines(directory/'events_test.jsonl');queries=lines(directory/'queries_test.jsonl');rows=lines(directory/'rows_test.jsonl')
    with np.load(directory/'encoded_test.npz',allow_pickle=False) as f:z={k:f[k].copy() for k in f.files}
    check([e['doc_key'] for e in events]==[e['doc_key'] for e in original],'all871events original order');check(len(queries)==3261 and len(rows)==3277,'allqueries/windows counts')
    ontology={}
    for line in (SOURCE/'scorer/event_role_multiplicities.txt').read_text().splitlines():
        x=line.split();ontology[x[0]]=dict(zip(x[1::2],map(int,x[2::2])))
    tokenizer=AutoTokenizer.from_pretrained(old['models']['pretrained_path'],local_files_only=True,use_fast=True)
    qbyevent=defaultdict(list)
    for qi,q in enumerate(queries):qbyevent[q['doc_key']].append((qi,q))
    counted_gold=0;null=0;multi=0;dups=0;covered=0
    for raw,event in zip(original,events):
        key=raw['doc_key'];words=[w for sentence in raw['sentences'] for w in sentence];sentences=[i for i,s in enumerate(raw['sentences']) for _ in s];tr=raw['evt_triggers'][0];trigger=tr[:2];etype=tr[2][0][0]
        check(event['source_url']==raw['source_url'] and event['sentences']==raw['sentences'] and event['trigger']==trigger and event['event_type']==etype,key+'/original input metadata')
        pieces=[tokenizer.encode(w,add_special_tokens=False) or [100] for w in words];check(event['word_subtokens']==pieces and event['word_sentence_ids']==sentences,key+'/independent original-word tokenization')
        units=[]
        for i,pp in enumerate(pieces):
            unit=[]
            if i==trigger[0]:unit.append((1,-1,False,False))
            unit.extend((token,i,j==0,j==len(pp)-1) for j,token in enumerate(pp))
            if i==trigger[1]:unit.append((2,-1,False,False))
            units.append(unit)
        offsets=[0]
        for unit in units:offsets.append(offsets[-1]+len(unit))
        ws=[];start=0
        while start<len(words):
            candidates=[i for i in range(start+1,len(words)+1) if offsets[i]-offsets[start]<=447];end=max(candidates);ws.append(dict(start_word=start,end_word_exclusive=end,start_subtoken=offsets[start],end_subtoken_exclusive=offsets[end]))
            if end==len(words):break
            start=min(range(start+1,end+1),key=lambda i:(abs(offsets[i]-(offsets[start]+128)),i))
        check(event['windows']==ws,key+'/independent windows')
        byrole=defaultdict(list)
        for trg,span,rawrole in raw['gold_evt_links']:check(trg==trigger,key+'/gold trigger');byrole[re.sub(r'^evt\d{3}arg\d{2}','',rawrole)].append(span)
        check([q['role'] for _,q in qbyevent[key]]==list(ontology[etype]),key+'/complete ontology inventory')
        blind={}
        for qi,q in qbyevent[key]:
            role=q['role'];gold=sorted(byrole[role]);check(q['gold_spans']==gold and q['capacity']==ontology[etype][role],q['id']+'/gold capacity');counted_gold+=len(gold);null+=not gold;multi+=len(gold)>1;dups+=len(gold)-len(set(map(tuple,gold)));check(len(q['window_rows'])==len(ws),q['id']+'/all windows')
            coverage=[[j for j,win in enumerate(ws) if win['start_word']<=s and e<win['end_word_exclusive']] for s,e in gold];check(q['gold_coverage_window_indices']==coverage,q['id']+'/coverage mapping');covered+=sum(bool(v) for v in coverage)
            prefix=[101];mask=[1]
            for label,text,width in (('role',role,8),('event',etype,32),('trigger',' '.join(words[trigger[0]:trigger[1]+1]),16)):
                framing=tokenizer.encode(label+':',add_special_tokens=False);tokens=tokenizer.encode(text,add_special_tokens=False) or [100];check(len(framing)==2 and len(tokens)<=width,q['id']+'/field length');prefix+=framing+tokens+[0]*(width-len(tokens));mask += [1]*len(framing)+[1]*len(tokens)+[0]*(width-len(tokens))
            prefix+=[102];mask+=[1];check(len(prefix)==64,q['id']+'/prefix64')
            for wi,index in enumerate(q['window_rows']):
                row=rows[index];win=ws[wi];body=[v for unit in units[win['start_word']:win['end_word_exclusive']] for v in unit];seq=prefix+[v[0] for v in body]+[102];ms=mask+[1]*(len(body)+1);pad=512-len(seq);seq+=[0]*pad;ms+=[0]*pad
                check(row['query_index']==qi and row['window_index']==wi and row['doc_key']==key and row['role']==role,q['id']+'/row alignment');check(np.array_equal(z['input_ids'][index],seq) and np.array_equal(z['input_mask'][index],ms),row['id']+'/full visible IDs/mask')
                bs=seq.copy();bm=ms.copy();bs[3:11]=[100]+[0]*7;bm[3:11]=[1]+[0]*7;check(np.array_equal(z['roleblind_ids'][index],bs) and np.array_equal(z['roleblind_mask'][index],bm),row['id']+'/blind exact field')
                if wi in blind:check(np.array_equal(z['roleblind_ids'][index],blind[wi][0]) and np.array_equal(z['roleblind_mask'][index],blind[wi][1]),row['id']+'/blind invariant across roles')
                else:blind[wi]=(z['roleblind_ids'][index],z['roleblind_mask'][index])
                sw=np.full(512,-1,np.int32);ew=sw.copy();si=sw.copy();sv=np.zeros(512,np.uint8);ev=sv.copy();sv[0]=ev[0]=1
                for pos,(_,word,first,last) in enumerate(body,64):
                    if word>=0:si[pos]=sentences[word]
                    if first:sw[pos]=word;sv[pos]=1
                    if last:ew[pos]=word;ev[pos]=1
                for name,value in (('start_word',sw),('end_word',ew),('word_sentence',si),('start_valid',sv),('end_valid',ev)):check(np.array_equal(z[name][index],value),row['id']+'/'+name)
                targets=[]
                for s,e in gold:
                    ss=np.flatnonzero(sw==s);ee=np.flatnonzero(ew==e)
                    if len(ss) and len(ee):targets.append([int(ss[0]),int(ee[0])])
                targets.sort();targets+=[[0,0]]*(2-len(targets));check(np.array_equal(z['targets'][index],targets),row['id']+'/local Counter targets')
    check(counted_gold==covered==2023 and null==1304 and multi==66 and dups==7,'all gold/null/multiple/duplicate retained')
    urls={e['source_url'] for e in events}
    for split in ('train','dev'):check(urls.isdisjoint({e['source_url'] for e in lines(ROOT/'data'/f'events_{split}.jsonl')}),'source disjoint/'+split)
    for path,h in hashes.items():check(sha(path)==h,'unchanged/'+path)
    out=dict(status='PASS' if not failures else 'FAIL',authorship_scope='Author-side verification; not independent-author audit. Separate code with no production imports.',checks=checks,failures=failures,input_sha256=hashes,statistics=dict(test_events=len(events),test_queries=len(queries),test_window_rows=len(rows),full_gold_covered=covered,null_queries=int(null),multi_queries=int(multi),duplicate_links=dups),runtime=dict(device='CPU',model_forward=False,test_neural_outputs_read=False),timestamp_utc=datetime.now(timezone.utc).isoformat())
    dump=ROOT/'results/repeated/preparation_checks.json';dump.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(dict(status=out['status'],checks=checks,failures=failures[:5],statistics=out['statistics'])));return 1 if failures else 0


if __name__=='__main__':raise SystemExit(main())
