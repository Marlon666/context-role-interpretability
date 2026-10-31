"""CPU preparation of an explicitly exploratory reverse-retrieval DEV screen."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
MAIN = WORK/'research_design2'
OUT = ROOT/'results'
TASKS = ('person_to_experience','person_to_report','event_to_experiencer','event_to_reporter')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def save(path,value):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def rows_save(path,rows):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def fixed_json(path,value):
    if Path(path).exists():
        assert read(path) == value, f'Refuse to replace frozen artifact: {path}'
    else:
        save(path,value)


def fixed_rows(path,rows):
    if Path(path).exists():
        assert read_rows(path) == rows, f'Refuse to replace frozen rows: {path}'
    else:
        rows_save(path,rows)


def protocol():
    return {
        'version':1,'title':'Exploratory forward/reverse retrieval screen on reused DEV contexts',
        'scope':'Screening only: the 36 original development bases are already observed. New question directions do not make these heldout or confirmatory scenarios.',
        'model':'models/Qwen3-4B','dtype':'bfloat16','thinking':False,
        'tasks':list(TASKS),'bases':36,'contexts_per_base':9,'answer_orders':[0,1,2],
        'rows':3888,'batch':4,'max_tokens':512,'models':['base','main_only_s17','main_only_s29','source_s17','source_s29'],
        'target_person_rule':'Original base.target_slot; names and contexts unchanged.',
        'target_event_rule':'Original base.target_slot interpreted as an event index, fixed independently of model predictions and role assignments.',
        'questions':{
            'person_to_experience':'Which event did {person} experience?',
            'person_to_report':'Which event did {person} report?',
            'event_to_experiencer':'Which person experienced the event described as "{event}"?',
            'event_to_reporter':'Which person reported the event described as "{event}"?'},
        'choices':'Original full event phrases for person-to-event; original full names for event-to-person. Three cyclic ABC rotations for every context/question.',
        'scoring':'Saved full-vocabulary argmax must equal gold A/B/C, with no tied ABC maximum; invalid/tied outputs count as wrong.',
        'statistics':{'draws':5000,'seed':20261103,'unit':'paired family then base-scenario bootstrap; seeds separate'},
        'screen':{'population':'All source questions, including aligned and conflicting roles; conflict-only results are separately descriptive.',
                  'baseline_inverse_source_accuracy_min':.80,'main_only_inverse_source_accuracy_drop_max':.05,
                  'main_only_forward_source_accuracy_drop_min':.15,'both_seeds_required':True,
                  'decision':'Point thresholds screen a candidate, not a mechanism claim. CIs reported without changing the frozen point gate. Failure rejects this directional-preservation candidate on this screen; no rewording selection.'},
        'controls':'Inverse experiencer question controls the person-answer format; source-trained models are reported as preservation comparisons, not gate-selected alternatives.',
        'resources':'Inference only; one BF16 model, batch4, no training or FP32 numerical controls. CPU preparation does not load model weights.',
        'limitations':['A passing exploratory screen must be followed by new heldout scenarios and within-model causal interventions.',
                       'One fixed wording per task cannot establish direction effects independent of every paraphrase.',
                       'Inverse tasks choose names whereas forward tasks choose events; inverse experiencer is a format control, not a complete elimination of this difference.',
                       'Retained reverse accuracy would refute universal unavailability of reporting relations, not prove information-theoretic preservation.',
                       'This screen neither changes the primary research decisions nor supports publication or course-grade guarantees.']}


def build_rows(source):
    contexts = {}
    for row in source:
        if row['task'] == 'generic':
            continue
        assert row['split'] == 'dev'
        cid = row['context_id']
        if cid in contexts:
            assert contexts[cid]['user_prefix'] == row['user_prefix']
        else:
            contexts[cid] = row
    assert len(contexts) == 324
    rows = [];p = protocol()
    for cid,context in contexts.items():
        names,events = context['names'],context['events']
        person_slot = context['target_slot'];event_index = context['target_slot']
        gold = {'person_to_experience':context['owner_slots'].index(person_slot),
                'person_to_report':context['reporter_slots'].index(person_slot),
                'event_to_experiencer':context['owner_slots'][event_index],
                'event_to_reporter':context['reporter_slots'][event_index]}
        for task in TASKS:
            inverse = task.startswith('event_to_');kind = 'person' if inverse else 'event'
            pool = names if inverse else events
            question = p['questions'][task].format(person=names[person_slot],event=events[event_index])
            aligned = gold['event_to_experiencer'] == gold['event_to_reporter'] if inverse else gold['person_to_experience'] == gold['person_to_report']
            for order in (0,1,2):
                options = [(order+i)%3 for i in range(3)];choices = [pool[i] for i in options]
                prefix = context['user_prefix'];user = prefix+question+'\n\n'+'\n'.join(f'{letter}. {text}' for letter,text in zip('ABC',choices))+'\n\nAnswer only A, B, or C.'
                rows.append({'id':f'reverse_screen_{cid}_{task}_a{order}', 'context_id':cid,
                    'block_id':context['block_id'],'family':context['family'],'family_name':context['family_name'],
                    'split':'reused_dev_exploratory','source_split':'dev','source_row_id':context['id'],
                    'task':task,'domain':task,'condition':'self' if aligned else 'cross','order':order,
                    'target_person_slot':person_slot,'target_event_index':event_index,'names':names,'events':events,
                    'owner_slots':context['owner_slots'],'reporter_slots':context['reporter_slots'],
                    'sentence_order':context['sentence_order'],'user_prefix':prefix,'context':context['context'],
                    'context_start':context['context_start'],'context_end':context['context_end'],
                    'question_start':context['question_start'],'question_end':len(prefix)+len(question),
                    'question':question,'user':user,'choice_kind':kind,'options':choices,
                    'option_choice_indices':options,
                    # Compatibility alias required by the frozen Engine.score.
                    # Runner renames its pred_event_index to pred_choice_index.
                    'option_event_indices':options,'correct_choice_index':gold[task],
                    'correct_letter':'ABC'[options.index(gold[task])], 'gold_choice':pool[gold[task]]})
    return list(contexts.values()),rows


def self_check(contexts,rows):
    assert len(contexts) == 324 and len(rows) == 3888
    assert len({r['id'] for r in rows}) == len(rows)
    assert len({r['block_id'] for r in rows}) == 36
    assert {r['family'] for r in rows} == {6,7,8}
    assert Counter(r['task'] for r in rows) == Counter({task:972 for task in TASKS})
    checks = 5
    bybase = defaultdict(list)
    for c in contexts:
        bybase[c['block_id']].append(c)
    for base,cc in bybase.items():
        assert len(cc) == 9
        assert len({(tuple(c['owner_slots']),tuple(c['reporter_slots'])) for c in cc}) == 9
        assert len({c['target_slot'] for c in cc}) == 1
        checks += 3
    for row in rows:
        inverse = row['task'].startswith('event_to_')
        relation = row['reporter_slots'] if row['task'] in ('person_to_report','event_to_reporter') else row['owner_slots']
        correct = relation[row['target_event_index']] if inverse else relation.index(row['target_person_slot'])
        assert correct == row['correct_choice_index']
        assert row['option_choice_indices']['ABC'.index(row['correct_letter'])] == correct
        assert row['options']['ABC'.index(row['correct_letter'])] == row['gold_choice']
        assert row['user'][:row['question_start']] == row['user_prefix']
        assert row['user'][row['question_start']:row['question_end']] == row['question']
        assert row['target_event_index'] == row['target_person_slot']
        checks += 6
    for task in TASKS:
        for order in (0,1,2):
            counts = Counter(r['correct_letter'] for r in rows if r['task'] == task and r['order'] == order)
            assert counts == Counter({'A':108,'B':108,'C':108})
            checks += 1
    return {'status':'PASS','checks':checks,'rows':len(rows),'contexts':len(contexts),'bases':36,
            'tasks':dict(Counter(r['task'] for r in rows)), 'no_model_outputs_used':True,
            'target_event_slot_balanced_across_bases':{str(k):v for k,v in Counter(cc[0]['target_slot'] for cc in bybase.values()).items()}}


def main():
    # Deliberately inside main: importing helpers from the GPU runner must not
    # hide its CUDA device or change its library backend.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1';os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    source_path = MAIN/'data/dev.jsonl';source = read_rows(source_path)
    contexts,rows = build_rows(source);audit = self_check(contexts,rows)
    tok = AutoTokenizer.from_pretrained(WORK/'models/Qwen3-4B',local_files_only=True,padding_side='left')
    assert [tok.encode(c,add_special_tokens=False) for c in 'ABC'] == [[32],[33],[34]]
    tokens = [];prefixes = {}
    for row in rows:
        text = tok.apply_chat_template([{'role':'user','content':row['user']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        encoded = tok(text,add_special_tokens=False,return_offsets_mapping=True)
        boundary = text.index(row['user'])+row['question_start'];offsets = encoded['offset_mapping']
        assert not any(a<boundary<b for a,b in offsets)
        q = next(i for i,(a,b) in enumerate(offsets) if a>=boundary and b>a)
        assert 0<q<len(encoded['input_ids'])<=512
        assert tok.encode(text+'A',add_special_tokens=False) == encoded['input_ids']+[32]
        prefix = encoded['input_ids'][:q];cid = row['context_id']
        if cid in prefixes:assert prefixes[cid] == prefix
        else:prefixes[cid] = prefix
        tokens.append({'id':row['id'],'tokens':len(encoded['input_ids']),'prefix_length':q,
                       'token_ids_sha256':canonical(encoded['input_ids']), 'user_sha256':hashlib.sha256(row['user'].encode()).hexdigest()})
    locked = read(MAIN/'results/final_checkpoint_manifest.json')['locked']
    models = {'base':{'checkpoint':None,'checkpoint_sha256':None}}
    for arm in ('main_only','source'):
        for seed in (17,29):
            key = f'{arm}_s{seed}';record = locked['models'][key]
            assert record['step'] == 300 and sha(record['checkpoint']) == record['checkpoint_sha256']
            models[key] = {'checkpoint':record['checkpoint'],'checkpoint_sha256':record['checkpoint_sha256'],
                           'arm':arm,'seed':seed,'step':300}
    fixed_json(ROOT/'protocol.json',protocol())
    fixed_rows(ROOT/'data/rows.jsonl',rows)
    fixed_rows(ROOT/'data/tokens.jsonl',tokens)
    model_paths = {'original_dev':source_path,'original_engine':MAIN/'engine.py','original_protocol':MAIN/'protocol.json',
                   'locked_checkpoints':MAIN/'results/final_checkpoint_manifest.json'}
    core = {'sources':{name:sha(ROOT/name) for name in ('prepare_screen.py','run_screen.py','protocol.json')},
            'inputs':{label:{'path':str(path),'sha256':sha(path)} for label,path in model_paths.items()},
            'data':{name:sha(ROOT/name) for name in ('data/rows.jsonl','data/tokens.jsonl')},
            'models':models,'rows':len(rows),'contexts':len(contexts),'bases':36,'max_tokens':max(r['tokens'] for r in tokens),
            'scope':'Exploratory reused DEV; no new heldout claim','models_or_gates_selected_from_screen_outputs':False}
    dest = ROOT/'screen_manifest.json'
    if dest.exists():assert read(dest)['frozen'] == core
    else:
        assert not list(OUT.glob('*.predictions.jsonl'))
        save(dest,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'screen_predictions_present':False,'frozen':core})
    audit.update(max_tokens=core['max_tokens'],tokenized_rows=len(tokens),prefixes_independent_of_task_and_options=True,
                 gpu_model_loaded=False,screen_manifest_sha256=sha(dest))
    fixed_json(OUT/'preparation_check.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
