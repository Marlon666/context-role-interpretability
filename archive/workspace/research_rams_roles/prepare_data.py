"""CPU-only preparation of the complete RAMS role inventory with windowed span targets."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time
import numpy as np
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from transformers import AutoTokenizer
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'research_scope_review/sources/rams/RAMS_1.0c'
MAX_LENGTH=512
ROLE_WIDTH=8
EVENT_WIDTH=32
TRIGGER_WIDTH=16
PREFIX_LENGTH=64
CONTEXT_BUDGET=447
WINDOW_START_STEP=128


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(path)


def dump_lines(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')


def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))
def read_lines(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf8').splitlines() if x.strip()]


def role_name(raw):
    m=re.fullmatch(r'evt\d{3}arg\d{2}(.+)',raw)
    if m is None:raise ValueError('Unexpected full RAMS role: '+raw)
    return m.group(1)


def ontology():
    out={}
    for line in (SOURCE/'scorer/event_role_multiplicities.txt').read_text().splitlines():
        p=line.split();assert len(p)%2==1
        out[p[0]]={p[i]:int(p[i+1]) for i in range(1,len(p),2)}
    assert len(out)==139 and max(v for roles in out.values() for v in roles.values())==2
    return out


def prefix(tokenizer,role,event_type,trigger_text):
    ids=[tokenizer.cls_token_id];mask=[1];field_positions={};field_lengths={}
    for name,text,width in (('role',role,ROLE_WIDTH),('event',event_type,EVENT_WIDTH),('trigger',trigger_text,TRIGGER_WIDTH)):
        label=tokenizer.encode(name+':',add_special_tokens=False);assert len(label)==2,(name,label)
        ids.extend(label);mask.extend([1]*len(label));positions=list(range(len(ids),len(ids)+width));field_positions[name]=positions
        content=tokenizer.encode(text,add_special_tokens=False) or [tokenizer.unk_token_id]
        field_lengths[name]=len(content)
        if len(content)>width:raise ValueError(f'Fixed {name} field too short: {text}: {len(content)}>{width}; revise and refreeze before training')
        ids.extend(content+[tokenizer.pad_token_id]*(width-len(content)));mask.extend([1]*len(content)+[0]*(width-len(content)))
    ids.append(tokenizer.sep_token_id);mask.append(1);assert len(ids)==PREFIX_LENGTH
    blind_ids=ids.copy();blind_mask=mask.copy();rp=field_positions['role']
    for j,pos in enumerate(rp):blind_ids[pos]=tokenizer.unk_token_id if j==0 else tokenizer.pad_token_id;blind_mask[pos]=1 if j==0 else 0
    return ids,mask,blind_ids,blind_mask,field_positions,field_lengths


def tokenize_document(tokenizer,words,trigger):
    units=[];word_subtokens=[];empty=[]
    for i,word in enumerate(words):
        pieces=tokenizer.encode(word,add_special_tokens=False)
        if not pieces:pieces=[tokenizer.unk_token_id];empty.append(i)
        word_subtokens.append(pieces)
        unit=[]
        if i==trigger[0]:unit.append((tokenizer.convert_tokens_to_ids('[unused0]'),-1,False,False))
        unit.extend((piece,i,j==0,j==len(pieces)-1) for j,piece in enumerate(pieces))
        if i==trigger[1]:unit.append((tokenizer.convert_tokens_to_ids('[unused1]'),-1,False,False))
        units.append(unit)
    assert all(len(unit)<=CONTEXT_BUDGET for unit in units),'An original word exceeds the complete context budget'
    return units,word_subtokens,empty


def make_windows(units):
    """Word-aligned windows, starts advance about128 subwords; independent of gold."""
    lengths=np.array([len(u) for u in units],dtype=np.int64);offsets=np.concatenate(([0],np.cumsum(lengths)));out=[];start=0
    while start<len(units):
        end=int(np.searchsorted(offsets,offsets[start]+CONTEXT_BUDGET,side='right')-1);end=min(end,len(units));assert end>start
        body=[token for unit in units[start:end] for token in unit];assert len(body)<=CONTEXT_BUDGET
        out.append(dict(start_word=start,end_word_exclusive=end,start_subtoken=int(offsets[start]),end_subtoken_exclusive=int(offsets[end]),body=body))
        if end==len(units):break
        target=offsets[start]+WINDOW_START_STEP;right=int(np.searchsorted(offsets,target,side='left'))
        candidates={max(start+1,min(right,end)),max(start+1,min(right-1,end))}
        start=min(candidates,key=lambda k:(abs(int(offsets[k])-int(target)),k))
    covered={w for win in out for _,w,_,_ in win['body'] if w>=0};assert covered==set(range(len(units)))
    return out


def encode_window(tokenizer,pre,win,gold,word_sentence_ids):
    ids,mask,bids,bmask,positions,_=pre;body=win['body'];n=len(body)
    arrays={}
    for name,pi,pm in (('input',ids,mask),('roleblind',bids,bmask)):
        sequence=pi+[t[0] for t in body]+[tokenizer.sep_token_id];attention=pm+[1]*n+[1];pad=MAX_LENGTH-len(sequence)
        arrays[name+'_ids']=np.array(sequence+[tokenizer.pad_token_id]*pad,dtype=np.int32);arrays[name+'_mask']=np.array(attention+[0]*pad,dtype=np.uint8)
    starts=np.zeros(MAX_LENGTH,dtype=np.uint8);ends=starts.copy();starts[0]=ends[0]=1
    sw=np.full(MAX_LENGTH,-1,dtype=np.int32);ew=sw.copy();sentence_ids=sw.copy();slookup={};elookup={}
    for j,(_,word,is_start,is_end) in enumerate(body,PREFIX_LENGTH):
        if word>=0:sentence_ids[j]=word_sentence_ids[word]
        if is_start:starts[j]=1;sw[j]=word;slookup[word]=j
        if is_end:ends[j]=1;ew[j]=word;elookup[word]=j
    local=[(slookup[a],elookup[b]) for a,b in gold if a in slookup and b in elookup]
    assert len(local)<=2
    local.sort();local+= [(0,0)]*(2-len(local))
    arrays.update(start_valid=starts,end_valid=ends,start_word=sw,end_word=ew,word_sentence=sentence_ids,targets=np.array(local,dtype=np.int16))
    assert all(starts[s] and ends[e] for s,e in local)
    return arrays


def self_check():
    units=[[(i,i,True,True)] for i in range(700)];w=make_windows(units)
    assert [x['start_word'] for x in w]==[0,128,256] and w[-1]['end_word_exclusive']==700
    assert all(any(x['start_word']<=s and e<x['end_word_exclusive'] for x in w) for s,e in ((0,0),(400,450),(690,699)))
    assert role_name('evt041arg01participant')==role_name('evt041arg02participant')=='participant'
    return dict(status='PASS',checks=4,gpu_used=False,tokenizer_loaded=False)


def prepare():
    p=read_json(ROOT/'protocol.json');assert p['stage']=='TRAIN_DEV_PILOT_ONLY'
    assert p['status'].startswith('DESIGN_FIXED_BEFORE_NEURAL_OUTPUTS'),p['status']
    assert p['input_preparation'].get('pending_implementation_fields')==[],'Protocol still has unresolved fields'
    assert (ROOT/'training_runner.py').is_file(),'Finish the complete runner before preparing data'
    target=ROOT/'data/prepared_manifest.json'
    if target.exists():raise RuntimeError('Preparation exists; no silent overwrite')
    tokenizer=AutoTokenizer.from_pretrained(p['models']['pretrained_path'],local_files_only=True,use_fast=True)
    assert tokenizer.cls_token_id==101 and tokenizer.sep_token_id==102 and tokenizer.pad_token_id==0 and tokenizer.unk_token_id==100
    assert tokenizer.convert_tokens_to_ids('[unused0]')==1 and tokenizer.convert_tokens_to_ids('[unused1]')==2
    ont=ontology();inputs={str(path.resolve()):sha(path) for path in sorted(SOURCE.rglob('*')) if path.is_file()};outputs={};stats={};groups={};prepared={};coverage_failures=[];field_tokenizations={k:{} for k in ('role','event','trigger')};max_field_lengths={k:0 for k in field_tokenizations}
    # Build in memory first, so coverage failures cannot leave a misleading prepared lock.
    for split in ('train','dev'):
        events=read_lines(SOURCE/'data'/f'{split}.jsonlines');groups[split]={e['source_url'] for e in events};queries=[];rows=[];encoded=defaultdict(list);event_records=[];wordpiece_counts=[];empty_words=[];windows_per_event=Counter();gold_total=0;covered_total=0;overlap_links=0;multi_queries=0;null_queries=0;duplicated_gold=0
        for event in events:
            key=event['doc_key'];assert event['split']==split and len(event['evt_triggers'])==1
            tr=event['evt_triggers'][0];trigger=tuple(tr[:2]);event_type=tr[2][0][0];words=[w for sentence in event['sentences'] for w in sentence];word_sentence_ids=[j for j,sentence in enumerate(event['sentences']) for _ in sentence]
            goldbyrole=defaultdict(list)
            for trigger_link,span,rawrole in event['gold_evt_links']:
                role=role_name(rawrole);assert tuple(trigger_link)==trigger and role in ont[event_type]
                goldbyrole[role].append(tuple(span));overlap_links+=max(span[0],trigger[0])<=min(span[1],trigger[1])
            units,wordpieces,empty=tokenize_document(tokenizer,words,trigger);wins=make_windows(units);windows_per_event[len(wins)]+=1;wordpiece_counts.append(sum(map(len,units)))
            if empty:empty_words.append(dict(doc_key=key,original_word_indices=empty))
            event_records.append(dict(doc_key=key,source_url=event['source_url'],trigger=list(trigger),event_type=event_type,sentences=event['sentences'],word_sentence_ids=word_sentence_ids,word_subtokens=wordpieces,windows=[{k:v for k,v in win.items() if k!='body'} for win in wins],gold_links=[dict(span=span,role=role_name(raw)) for _,span,raw in event['gold_evt_links']]))
            blind_reference={}
            for role,capacity in ont[event_type].items():
                gold=sorted(goldbyrole.get(role,[]));assert len(gold)<=capacity<=2
                gold_total+=len(gold);multi_queries+=len(gold)>1;null_queries+=not gold;duplicated_gold+=len(gold)-len(set(gold))
                qid=key+'::role='+role;qindex=len(queries);window_indices=[];coverage=[]
                pre=prefix(tokenizer,role,event_type,' '.join(words[trigger[0]:trigger[1]+1]))
                texts=dict(role=role,event=event_type,trigger=' '.join(words[trigger[0]:trigger[1]+1]))
                for name,positions in pre[4].items():
                    field_tokenizations[name][texts[name]]=dict(input_ids=[pre[0][j] for j in positions],attention_mask=[pre[1][j] for j in positions]);max_field_lengths[name]=max(max_field_lengths[name],pre[5][name])
                for a,b in gold:
                    possible=[j for j,win in enumerate(wins) if win['start_word']<=a and b<win['end_word_exclusive']];coverage.append(possible);covered_total+=bool(possible)
                    if not possible:coverage_failures.append(dict(split=split,doc_key=key,role=role,span=[a,b],span_subtokens=sum(len(units[i]) for i in range(a,b+1)),reason='No deterministic window completely contains this gold span'))
                for j,win in enumerate(wins):
                    row_arrays=encode_window(tokenizer,pre,win,gold,word_sentence_ids)
                    if j not in blind_reference:blind_reference[j]=(row_arrays['roleblind_ids'].copy(),row_arrays['roleblind_mask'].copy())
                    else:assert np.array_equal(row_arrays['roleblind_ids'],blind_reference[j][0]) and np.array_equal(row_arrays['roleblind_mask'],blind_reference[j][1])
                    index=len(rows);window_indices.append(index)
                    rows.append(dict(id=qid+f'::window={j}',query_index=qindex,doc_key=key,role=role,window_index=j,start_word=win['start_word'],end_word_exclusive=win['end_word_exclusive'],local_gold_count=int(np.sum(row_arrays['targets'][:,0]!=0))))
                    for name,value in row_arrays.items():encoded[name].append(value)
                queries.append(dict(id=qid,doc_key=key,source_url=event['source_url'],event_type=event_type,trigger=list(trigger),role=role,capacity=capacity,gold_spans=[list(x) for x in gold],window_rows=window_indices,gold_coverage_window_indices=coverage))
        arrays={k:np.stack(v) for k,v in encoded.items()};prepared[split]=(events,event_records,queries,rows,arrays)
        stats[split]=dict(events=len(events),source_urls=len(groups[split]),role_queries=len(queries),model_window_rows=len(rows),null_role_queries=int(null_queries),multiple_value_role_queries=int(multi_queries),duplicate_canonical_gold_links=duplicated_gold,gold_links=gold_total,gold_links_covered_by_at_least_one_window=covered_total,gold_trigger_overlap_links=int(overlap_links),windows_per_event=dict(sorted(windows_per_event.items())),max_context_subtokens=max(wordpiece_counts),empty_original_words_mapped_to_UNK=empty_words,all_words_covered=True,roleblind_inputs_and_masks_exact_same_across_event_roles=True)
    assert groups['train'].isdisjoint(groups['dev'])
    if coverage_failures:
        dump(ROOT/'results/preparation_coverage_failure.json',dict(status='FAIL',failures=coverage_failures,statistics=stats));raise RuntimeError(f'{len(coverage_failures)} uncovered gold spans; no training allowed')
    for split,(_,event_records,queries,rows,arrays) in prepared.items():
        directory=ROOT/'data';directory.mkdir(exist_ok=True)
        for kind,records in (('events',event_records),('queries',queries),('rows',rows)):
            path=directory/f'{kind}_{split}.jsonl';dump_lines(path,records);outputs[str(path.resolve())]=sha(path)
        path=directory/f'encoded_{split}.npz';np.savez_compressed(path,**arrays);outputs[str(path.resolve())]=sha(path)
    rng=np.random.default_rng(p['training']['seed']);n=len(prepared['train'][3]);schedule=[]
    for epoch in range(1,p['training']['epochs']+1):
        order=rng.permutation(n).tolist();schedule.append(dict(epoch=epoch,order=order,batches=[order[i:i+p['training']['batch_size']] for i in range(0,n,p['training']['batch_size'])]))
    path=ROOT/'data/training_schedule.json';dump(path,schedule);outputs[str(path.resolve())]=sha(path)
    pretrained=Path(p['models']['pretrained_path'])
    for name in ('config.json','model.safetensors','pytorch_model.bin','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json'):
        path=pretrained/name
        if path.exists():inputs[str(path.resolve())]=sha(path)
    fields=prepared['train'][2][0];example=prefix(tokenizer,fields['role'],fields['event_type'],'example')
    manifest=dict(created_epoch=time.time(),status='PREPARED_CPU_ONLY',source_hashes={n:sha(ROOT/n) for n in ('protocol.json','prepare_data.py','training_runner.py')},input_hashes=inputs,output_hashes=outputs,statistics=stats,configuration=dict(max_length=MAX_LENGTH,prefix_length=PREFIX_LENGTH,role_width=ROLE_WIDTH,event_width=EVENT_WIDTH,trigger_width=TRIGGER_WIDTH,context_budget=CONTEXT_BUDGET,window_start_step_subtokens=WINDOW_START_STEP,window_boundary_rule='Nearest whole-word start to previous start+128subtokens; tie earlier; strict progress; final window ends at passage end',query_field_positions=example[4],roleblind='Role field first UNK,remaining PAD,mask1then0; fixed story offset64',max_span_subtokens=None,within_sentence_span=True,all_gold_preserved=True),measured_max_field_subtokens=max_field_lengths,field_tokenizations=field_tokenizations,schedule=dict(seed=p['training']['seed'],epochs=len(schedule),batches_per_epoch=[len(e['batches']) for e in schedule],planned_updates=sum(len(e['batches']) for e in schedule)),test_neural_inference=False,self_check=self_check())
    dump(target,manifest);print(json.dumps(dict(status=manifest['status'],statistics=stats,schedule=manifest['schedule']),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:print(json.dumps(self_check()))
    else:prepare()
