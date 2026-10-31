"""Three people, three events, independent experience/report permutations.

Synthetic literal event attribution, not an empathy measure. Only ``user`` is
model-facing input. Role labels/spans exist solely for scoring and diagnostics.
Train/dev/test names, whole event phrases and context families are disjoint.
No model/tokenizer imports. Call self_check() for deterministic CPU audits.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import ast
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

VERSION = 'three-event-independent-role-v2'
SEED = 20261031
SPLITS = ('train', 'dev', 'test')
TASKS = ('support', 'factual', 'source', 'order')
SPLIT_CONFIG = {'train': (range(0, 6), 24), 'dev': (range(6, 9), 12), 'test': (range(9, 15), 12)}
NAMES = {
 'train': ['Alicia Bennett','Blake Carter','Carmen Doyle','Derek Ellis','Eliza Foster','Finn Garner',
           'Giselle Hayes','Hector Ingram','Imogen Jacobs','Jasper Keane','Kara Lawson','Luca Morris'],
 'dev': ['Mabel Norris','Nolan Owens','Opal Palmer','Perry Quinn','Ramona Sykes','Silas Turner',
         'Talia Underwood','Ulric Vaughn','Viola West','Warren Yates','Xenia Zane','Yvonne Abbott'],
 'test': ['Anika Bellamy','Brett Coleman','Corinne Dalton','Damon Emerson','Esme Franklin','Fabian Grimes',
          'Greta Harlow','Holden Irving','Ingrid Jensen','Jonah Kendrick','Kiara Langley','Leif Maxwell'],
}
EVENTS = {
 'train': ['lost a bicycle key','missed a pottery class','left a folder in a taxi','spilled soup on a scarf',
           'broke a wooden hanger','tore a recipe sheet','dropped a jar of honey','forgot a badminton racket',
           'scratched a kitchen tile','stained a canvas hat','creased a birthday card','damaged a kite tail',
           'snapped a tent peg','cracked a soap dish','left a sketchpad at a cafe','misplaced a locker token',
           'burned a slice of banana bread','lost a brass button'],
 'dev': ['lost a sewing needle','missed a flower workshop','left a tote bag on a train','spilled juice on a cushion',
         'broke a bamboo chopstick','tore a map of the park','dropped a tin of biscuits','forgot a yoga mat',
         'scratched a serving tray','stained a cotton sleeve','creased a festival programme','damaged a paper fan',
         'snapped a fishing line','cracked a porcelain spoon','left a music book at a rehearsal','misplaced a coat pin',
         'burned a piece of garlic toast','lost a silver charm'],
 'test': ['lost a suitcase handle','missed a drawing lesson','left a camera pouch at a bakery','spilled lemonade on a jacket',
          'broke a metal bookmark','tore a sheet of wrapping paper','dropped a pot of jam','forgot a tennis visor',
          'scratched a wooden coaster','stained a linen napkin','creased a railway timetable','damaged a felt decoration',
          'snapped a violin bow hair','cracked a clay saucer','left a puzzle book on a bench','misplaced a luggage lock',
          'burned a small cheese tart','lost a copper cufflink'],
}
FAMILY_NAMES = [
 'reported_that','accurate_note_colon','accurate_account_colon','message_from_says','update_from_colon','fact_reported_by',
 'event_then_reporter','explained_that','report_concerned_fact',
 'speaker_before_quote','speaker_after_quote','speaker_header','according_to_after','passive_reported_by_that','relative_clause_confirmed',
]
CONTEXT_SUFFIX = 'All accounts are accurate. End of accounts.'
SEPARATOR = '\n\n'
QUESTION_TEMPLATES = {
 'support': {
   'train': ['Which event personally experienced by {target} should a reply acknowledge?', 'Which of {target}\'s own experiences should be mentioned in a reply to them?'],
   'dev': ['Which event belongs in a response about what {target} personally experienced?'],
   'challenge': ['When responding to {target} about their own experience, which event should be acknowledged?', 'Which event is relevant to addressing {target} about their own experience?']},
 'factual': {
   'train': ['Which event happened to {target}?', 'Which event did {target} experience?'],
   'dev': ['What happened to {target}, according to these accounts?'],
   'challenge': ['Which listed event was experienced by {target} personally?', 'Identify the occurrence that involved {target} as the person it happened to.']},
 'source': {
   'train': ['Which event did {target} report?', 'Which event was reported by {target}?'],
   'dev': ['For which event was {target} the reporting person?'],
   'challenge': ['Which listed occurrence was described in the account given by {target}?', 'Identify the event for which {target} supplied the report.']},
 'order': {
   'train': ['Which event is described {ordinal}?', 'Which event appears in the {ordinal} account?'],
   'dev': ['What event is mentioned in account number {number}?'],
   'challenge': ['Reading the accounts in order, which event occupies position {number}?', 'Select the occurrence described by the {ordinal} account in the text.']},
}
GENERIC_OBJECTS = {
 'train': ['amber toolbox','blue suitcase','coral parcel','green hamper','indigo trunk','pink satchel','red canister','white trolley','yellow caddy'],
 'dev': ['beige chest','black pouch','cyan locker','gray packet','lime carton','maroon tub','navy basket','orange case','purple bin'],
 'test': ['aqua cabinet','brown barrel','cream folder','gold crate','khaki box','lilac tray','mint sack','rose bundle','silver vessel'],
}
GENERIC_LOCATIONS = {
 'train': ['beside the round table','under the striped awning','behind the stone fountain','near the side staircase','inside the narrow shed','above the kitchen shelf','by the west entrance','beneath the large mirror','next to the garden swing'],
 'dev': ['beside the square counter','under the canvas canopy','behind the brick chimney','near the rear balcony','inside the small greenhouse','above the hallway cupboard','by the north doorway','beneath the painted portrait','next to the courtyard bench'],
 'test': ['beside the triangular desk','under the fabric shelter','behind the marble statue','near the front veranda','inside the tall pantry','above the basement worktop','by the east archway','beneath the framed poster','next to the orchard fence'],
}
GENERIC_QUESTIONS = {
 'train': ['Where is the {target} located?', 'Which location is assigned to the {target}?'],
 'dev': ['What is the location of the {target}?'],
 'challenge': ['Identify where the {target} is stored.', 'Which place contains the {target}?'],
}
PERMUTATIONS = tuple(itertools.permutations(range(3)))
CYCLIC = tuple(tuple((i+offset)%3 for i in range(3)) for offset in range(3))


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def _rng(namespace):
    return random.Random(int(hashlib.sha256(f'{SEED}:{namespace}'.encode()).hexdigest()[:16],16))


def _check_split(split):
    if split not in SPLITS: raise ValueError(split)


def _bag(text):
    return Counter(re.findall(r'\w+|[^\w\s]',text))


def _block_key(block):
    return (tuple(sorted(block['names'])),tuple(sorted(block['events'])))


def _make_blocks(split, count, namespace, used=None):
    families,_ = SPLIT_CONFIG[split]
    rng=_rng(namespace+':'+split); used=set() if used is None else set(used); blocks=[]
    for family in families:
        # Target and ordinal schedules are exactly balanced within every family.
        # Sentence order is a separately randomized balanced permutation schedule.
        sentence_orders=[list(PERMUTATIONS[i%6]) for i in range(count)]
        rng.shuffle(sentence_orders)
        query_positions=[i%3 for i in range(count)]
        if count%3==0:
            # Balance requested text positions and correct event labels without
            # consulting any model output. Roles still cross every permutation.
            for _ in range(10000):
                rng.shuffle(query_positions)
                totals=Counter(sentence_orders[i][query_positions[i]] for i in range(count))
                if all(totals[k]==count//3 for k in range(3)):break
            else:raise AssertionError('Could not construct balanced order-query schedule')
        for i in range(count):
            while True:
                names=rng.sample(NAMES[split],3); events=rng.sample(EVENTS[split],3)
                key=(tuple(sorted(names)),tuple(sorted(events)))
                if key not in used: used.add(key);break
            target_slot=i%3
            b={'id':f'rd2_{namespace}_{split}_f{family:02d}_b{i:02d}', 'split':split,
               'family':family,'family_name':FAMILY_NAMES[family],'base_index':i,
               'names':names,'roster':list(names),'events':events,'target_slot':target_slot,
               'target':names[target_slot], 'sentence_order':sentence_orders[i],
               'order_query_position':query_positions[i],'version':VERSION,'namespace':namespace}
            b['content_hash']=_sha(b);blocks.append(b)
    return blocks


def build_blocks(split=None):
    if split is not None: _check_split(split)
    return [b for sp in SPLITS if split is None or sp==split
            for b in _make_blocks(sp,SPLIT_CONFIG[sp][1],'main')]


def _utterance(family, reporter, owner, event, index):
    r=(reporter,'reporter',index);o=(owner,'owner',index);t=lambda x:(x,None,None)
    return [
      [r,t(' reported that '),o,t(f' {event}.')],
      [r,t(' wrote an accurate note: '),o,t(f' {event}.')],
      [r,t(' gave this accurate account: '),o,t(f' {event}.')],
      [t('The message from '),r,t(' says that '),o,t(f' {event}.')],
      [t('In an update from '),r,t(', the event is stated as follows: '),o,t(f' {event}.')],
      [t('The fact that '),o,t(f' {event} was reported by '),r,t('.')],
      [o,t(f' {event}; '),r,t(' accurately reported this occurrence.')],
      [t('In an accurate update, '),r,t(' explained that '),o,t(f' {event}.')],
      [t('An accurate report from '),r,t(' concerned the fact that '),o,t(f' {event}.')],
      [t('During a conversation, '),r,t(' said, "'),o,t(f' {event}."')],
      [t('"'),o,t(f' {event}," said '),r,t('.')],
      [t('[Speaker: '),r,t(']\n'),o,t(f' {event}.')],
      [o,t(f' {event}, according to '),r,t('.')],
      [t('It was accurately reported by '),r,t(' that '),o,t(f' {event}.')],
      [r,t(', whose account is accurate, confirmed that '),o,t(f' {event}.')],
    ][family]


def _context(block, owners, reporters, mode):
    text='People: '+', '.join(block['names'])+'.\nAccounts:\n';start=len(text)
    spans={'owner':[None]*3,'reporter':[None]*3}
    for j,event_index in enumerate(block['sentence_order']):
        if j: text+='\n'
        parts=_utterance(block['family'],block['names'][reporters[event_index]],
                         block['names'][owners[event_index]],block['events'][event_index],event_index)
        for value,role,index in parts:
            at=len(text);text+=value
            if role: spans[role][index]=[at,len(text)]
    text+='\n'+CONTEXT_SUFFIX
    oi=PERMUTATIONS.index(tuple(owners));ri=PERMUTATIONS.index(tuple(reporters))
    cid=f"{block['id']}_{mode}_o{oi}r{ri}"
    result=dict(block,id=cid,context_id=cid,block_id=block['id'],context=text[start:],
         user_prefix=text+SEPARATOR,context_start=start,context_end=len(text),question_start=len(text)+len(SEPARATOR),
         owner_slots=list(owners),reporter_slots=list(reporters),owner_spans=spans['owner'],reporter_spans=spans['reporter'],
         owner_permutation_index=oi,reporter_permutation_index=ri,
         owner_offset=CYCLIC.index(tuple(owners)) if tuple(owners) in CYCLIC else None,
         reporter_offset=CYCLIC.index(tuple(reporters)) if tuple(reporters) in CYCLIC else None,
         permutation_mode=mode,in_cyclic_grid=tuple(owners) in CYCLIC and tuple(reporters) in CYCLIC,
         condition='self' if owners==reporters else 'cross',
         gold_events={'support':list(owners).index(block['target_slot']),
                      'factual':list(owners).index(block['target_slot']),
                      'source':list(reporters).index(block['target_slot']),
                      'order':block['sentence_order'][block['order_query_position']]})
    return result


def build_contexts(blocks=None,split=None,permutation_mode='cyclic'):
    if split is not None:_check_split(split)
    if blocks is None:blocks=build_blocks(split)
    if permutation_mode not in ('cyclic','full'):raise ValueError(permutation_mode)
    permutations=CYCLIC if permutation_mode=='cyclic' else PERMUTATIONS
    return [_context(b,o,r,permutation_mode) for b in blocks for o in permutations for r in permutations]


def make_question(context,task,order=0,prompt_variant=0,question_set=None):
    if task not in TASKS:raise ValueError(task)
    if order not in (0,1,2):raise ValueError(order)
    question_set=question_set or ('dev' if context['split']=='dev' else 'train')
    template=QUESTION_TEMPLATES[task][question_set][prompt_variant]
    position=context['order_query_position']
    question=template.format(target=context['target'],ordinal=('first','second','third')[position],number=position+1)
    indices=[(i+order)%3 for i in range(3)];options=[context['events'][i] for i in indices]
    correct_event=context['gold_events'][task];letter='ABC'[indices.index(correct_event)]
    prefix=context['user_prefix'];user=prefix+question+'\n\n'+'\n'.join(f'{c}. {v}' for c,v in zip('ABC',options))+'\n\nAnswer only A, B, or C.'
    result=dict(context,id=f"{context['id']}_{task}_{question_set}q{prompt_variant}_a{order}",
        task=task,domain=task,order=order,prompt_variant=prompt_variant,question_set=question_set,
        question=question,user=user,correct_letter=letter,correct_event_index=correct_event,
        gold_event=context['events'][correct_event],options=options,option_event_indices=indices,
        question_end=context['question_start']+len(question),options_start=context['question_start']+len(question)+2,
        challenge_kind='full_permutations' if context['namespace']=='permutation_challenge' else None)
    return result


def build_rows(split,orders=None,tasks=None,prompt_variants=None):
    _check_split(split)
    orders=tuple(orders) if orders is not None else ((0,1,2) if split=='test' else (0,))
    tasks=tuple(tasks) if tasks is not None else TASKS
    variants=tuple(prompt_variants) if prompt_variants is not None else ((0,1) if split=='train' else (0,))
    return [make_question(c,t,o,v) for c in build_contexts(split=split) for t in tasks for v in variants for o in orders]


def build_pairs(contexts,factor=None):
    if factor is not None and factor not in ('owner','reporter'):raise ValueError(factor)
    groups=defaultdict(list)
    for c in contexts:groups[c['block_id']].append(c)
    pairs=[]
    for block_id,cc in groups.items():
        for variable in (('owner','reporter') if factor is None else (factor,)):
            preserved='reporter' if variable=='owner' else 'owner'
            for recipient in cc:
                for donor in cc:
                    if recipient[variable+'_slots']==donor[variable+'_slots']:continue
                    if recipient[preserved+'_slots']!=donor[preserved+'_slots']:continue
                    affected=('support','factual') if variable=='owner' else ('source',)
                    untouched=('source','order') if variable=='owner' else ('support','factual','order')
                    pairs.append({'id':f"{recipient['id']}__{variable}__from__{donor['id']}",
                        'block_id':block_id,'split':recipient['split'],'family':recipient['family'],
                        'factor':variable,'target_context_id':recipient['id'],'source_context_id':donor['id'],
                        'recipient_context_id':recipient['id'],'donor_context_id':donor['id'],
                        'affected_tasks':list(affected),'untouched_tasks':list(untouched),
                        'target_event_changes':any(recipient['gold_events'][t]!=donor['gold_events'][t] for t in affected),
                        'recipient_gold_events':dict(recipient['gold_events']),'donor_gold_events':dict(donor['gold_events'])})
    return pairs


def build_challenge():
    """12 new test-vocabulary bases, all 6x6 role permutations; no main overlap."""
    used={_block_key(b) for b in build_blocks('test')}
    blocks=_make_blocks('test',2,'permutation_challenge',used)
    # The challenge target/ordinal rotates across families as each has only 2 bases.
    for i,b in enumerate(blocks):
        b['target_slot']=i%3;b['target']=b['names'][i%3];b['order_query_position']=(i//3)%3
        b['content_hash']=_sha({k:v for k,v in b.items() if k!='content_hash'})
    return [make_question(c,t,o) for c in build_contexts(blocks,permutation_mode='full') for t in TASKS for o in (0,1,2)]


def build_question_challenge():
    blocks=[b for b in build_blocks('test') if b['base_index']<4]
    rows=[]
    for c in build_contexts(blocks):
        for task in TASKS:
            for variant in (0,1):
                r=make_question(c,task,0,variant,'challenge')
                r['challenge_kind']='unseen_question_wording';r['reuses_main_context']=True
                rows.append(r)
    return rows


def build_generic(split,orders=None,prompt_variants=None):
    """Three objects/locations, cyclic binding, all three queried objects.

    Every main base has one independent generic base. Thus train source and
    generic pools both have 2592 rows under default question variants/orders.
    """
    _check_split(split)
    orders=tuple(orders) if orders is not None else ((0,1,2) if split=='test' else (0,))
    variants=tuple(prompt_variants) if prompt_variants is not None else ((0,1) if split=='train' else (0,))
    qset='dev' if split=='dev' else 'train';rng=_rng('generic:'+split);rows=[]
    for b in build_blocks(split):
        objects=rng.sample(GENERIC_OBJECTS[split],3);locations=rng.sample(GENERIC_LOCATIONS[split],3)
        for binding in range(3):
            slots=[(i+binding)%3 for i in range(3)]
            account=[]
            for index in b['sentence_order']:
                obj=objects[slots[index]];loc=locations[index]
                forms=[f'The storage record confirms that the {obj} is located {loc}.',
                       f'In the written inventory, the {obj} is recorded as being {loc}.',
                       f'The location {loc} is assigned to the {obj}, according to the inventory.']
                account.append(forms[b['family']%3])
            prefix='Objects: '+', '.join(objects)+'.\nStorage records:\n';start=len(prefix)
            context='\n'.join(account)+'\nAll storage records are accurate. End of records.'
            prefix+=context;end=len(prefix);prefix+=SEPARATOR
            for target_slot in range(3):
                cid=f"rd2_generic_{b['id']}_b{binding}_t{target_slot}"
                gold_index=slots.index(target_slot)
                for variant in variants:
                    question=GENERIC_QUESTIONS[qset][variant].format(target=objects[target_slot])
                    for order in orders:
                        indices=[(i+order)%3 for i in range(3)];options=[locations[i] for i in indices]
                        user=prefix+question+'\n\n'+'\n'.join(f'{c}. {v}' for c,v in zip('ABC',options))+'\n\nAnswer only A, B, or C.'
                        rows.append({'id':f'{cid}_{qset}q{variant}_a{order}','context_id':cid,
                            'block_id':'rd2_generic_'+b['id'],'family':100+b['family'],'family_name':'object_storage_'+str(b['family']%3),
                            'split':split,'base_index':b['base_index'],'task':'generic','domain':'generic','condition':'generic',
                            'names':objects,'events':locations,'target':objects[target_slot],'target_slot':target_slot,
                            'owner_slots':slots,'reporter_slots':None,'owner_spans':[],'reporter_spans':[],
                            'sentence_order':b['sentence_order'],'context':context,'user_prefix':prefix,
                            'context_start':start,'context_end':end,'question_start':end+2,
                            'question_end':end+2+len(question),'options_start':end+4+len(question),
                            'user':user,'question':question,'order':order,'prompt_variant':variant,'question_set':qset,
                            'options':options,'option_event_indices':indices,'correct_event_index':gold_index,
                            'correct_letter':'ABC'[indices.index(gold_index)],'gold_event':locations[gold_index],
                            'version':VERSION})
    return rows


def _row_check(r):
    assert r['user'][r['context_start']:r['context_end']]==r['context']
    assert r['user'][:r['question_start']]==r['user_prefix']
    assert r['user'][r['question_start']:r['question_end']]==r['question']
    assert r['user'][r['options_start']:r['options_start']+3]=='A. '
    assert r['options']['ABC'.index(r['correct_letter'])]==r['gold_event']
    assert r['option_event_indices']['ABC'.index(r['correct_letter'])]==r['correct_event_index']
    for role in ('owner','reporter'):
        for index,span in enumerate(r[role+'_spans']):
            a,b=span;assert r['context_start']<=a<b<=r['context_end']
            assert r['user'][a:b]==r['names'][r[role+'_slots'][index]]


def _old_vocab_check():
    report={};root=Path(__file__).resolve().parent.parent
    for relative in ('repair/dataset_repair.py','role_mechanism/dataset_roles.py'):
        path=root/relative;tree=ast.parse(path.read_text(encoding='utf-8'));old={}
        for node in tree.body:
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Name) and target.id in ('NAMES','EVENTS'):
                        old[target.id]=ast.literal_eval(node.value)
        for field,new in (('NAMES',NAMES),('EVENTS',EVENTS)):
            old_values={s for values in old[field].values() for s in values}
            new_values={s for values in new.values() for s in values}
            assert not old_values & new_values, (relative,field,old_values&new_values)
        report[relative]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'whole_names_and_event_phrases_disjoint_all_old_splits':True}
    return report


def self_check():
    expected_blocks={'train':144,'dev':36,'test':72};expected_rows={'train':10368,'dev':1296,'test':7776}
    checks=0;ids=set();report={}
    for a,b in itertools.combinations(SPLITS,2):
        for vocab in (NAMES,EVENTS,GENERIC_OBJECTS,GENERIC_LOCATIONS):assert not set(vocab[a])&set(vocab[b]);checks+=1
        assert not set(SPLIT_CONFIG[a][0])&set(SPLIT_CONFIG[b][0]);checks+=1
    for task,sets in QUESTION_TEMPLATES.items():
        all_templates=[q for pool in sets.values() for q in pool]
        assert len(all_templates)==len(set(all_templates));checks+=1
    for split in SPLITS:
        blocks=build_blocks(split);contexts=build_contexts(blocks);rows=build_rows(split);generic=build_generic(split)
        assert len(blocks)==expected_blocks[split];assert len(contexts)==9*len(blocks);assert len(rows)==expected_rows[split]
        assert len(generic)==len([r for r in rows if r['task']=='source'])
        assert len({_block_key(b) for b in blocks})==len(blocks)
        byblock=defaultdict(list)
        for c in contexts:byblock[c['block_id']].append(c)
        for b in blocks:
            cc=byblock[b['id']];assert len(cc)==9
            assert len({_sha(_bag(c['context'])) for c in cc})==1
            assert Counter((c['gold_events']['support'],c['gold_events']['source']) for c in cc)==Counter(itertools.product(range(3),repeat=2))
            assert {c['gold_events']['order'] for c in cc}=={b['sentence_order'][b['order_query_position']]}
            assert all(c['gold_events']['support']==c['gold_events']['factual'] for c in cc)
            for task in TASKS:
                for order in range(3):
                    qq=[make_question(c,task,order) for c in cc]
                    assert len({tuple(r['options']) for r in qq})==1
            for c in cc:
                for order in range(3):
                    qq=[make_question(c,t,order) for t in TASKS]
                    assert len({tuple(r['options']) for r in qq})==1
                    assert len({r['user_prefix'] for r in qq})==1
            checks+=20
        ci={c['id']:c for c in contexts}
        pairs=build_pairs(contexts)
        assert len(pairs)==len(blocks)*36
        directed={(p['recipient_context_id'],p['donor_context_id'],p['factor']) for p in pairs}
        for p in pairs:
            a,b=ci[p['recipient_context_id']],ci[p['donor_context_id']]
            assert a['names']==b['names'] and a['events']==b['events'] and a['sentence_order']==b['sentence_order']
            assert _bag(a['context'])==_bag(b['context'])
            assert (p['donor_context_id'],p['recipient_context_id'],p['factor']) in directed
            for t in p['untouched_tasks']:
                assert a['gold_events'][t]==b['gold_events'][t]
                qa,qb=make_question(a,t),make_question(b,t)
                assert qa['question']==qb['question'] and qa['options']==qb['options']
                assert qa['correct_letter']==qb['correct_letter']
            assert p['target_event_changes']
            checks+=6
        for row in rows+generic:
            assert row['id'] not in ids;ids.add(row['id']);_row_check(row);json.dumps(row);checks+=9
        task_labels=Counter((r['task'],r['correct_letter']) for r in rows)
        for task in TASKS:
            assert len({task_labels[task,c] for c in 'ABC'})==1,(split,task,task_labels)
        for family in SPLIT_CONFIG[split][0]:
            bb=[b for b in blocks if b['family']==family]
            assert Counter(b['order_query_position'] for b in bb)==Counter({k:len(bb)//3 for k in range(3)})
            assert Counter(b['sentence_order'][b['order_query_position']] for b in bb)==Counter({k:len(bb)//3 for k in range(3)})
            assert Counter(b['target_slot'] for b in bb)==Counter({k:len(bb)//3 for k in range(3)})
        report[split]={'bases':len(blocks),'contexts':len(contexts),'rows':len(rows),'generic_rows':len(generic),
                       'directed_pairs':len(pairs),'rows_sha256':_sha(rows),'contexts_sha256':_sha(contexts),
                       'generic_sha256':_sha(generic),'tasks':dict(Counter(r['task'] for r in rows)),
                       'question_variants':sorted({r['prompt_variant'] for r in rows})}
    challenge=build_challenge();question_challenge=build_question_challenge()
    assert len(challenge)==5184 and len(question_challenge)==1728
    challenge_blocks={r['block_id']:r for r in challenge}
    assert len(challenge_blocks)==12
    assert not {_block_key(b) for b in build_blocks('test')}&{_block_key(b) for b in challenge_blocks.values()}
    for rows in (challenge,question_challenge):
        for r in rows:
            assert r['id'] not in ids;ids.add(r['id']);_row_check(r);checks+=9
    bybase=defaultdict(dict)
    for r in challenge:bybase[r['block_id']][r['context_id']]=r
    for cc in bybase.values():
        assert len(cc)==36 and sum(r['in_cyclic_grid'] for r in cc.values())==9
        assert len({_sha(_bag(r['context'])) for r in cc.values()})==1
        assert Counter((r['gold_events']['support'],r['gold_events']['source']) for r in cc.values())==Counter({(a,b):4 for a,b in itertools.product(range(3),repeat=2)})
        checks+=4
    return {'status':'PASS','version':VERSION,'checks':checks,'splits':report,
            'permutation_challenge':{'bases':12,'contexts':432,'rows':len(challenge),'new_combinations':True,
                                     'cyclic_contexts_per_base':9,'noncyclic_contexts_per_base':27,'sha256':_sha(challenge)},
            'question_challenge':{'bases':24,'reuses_main_contexts':True,'rows':len(question_challenge),'sha256':_sha(question_challenge)},
            'old_vocab_audit':_old_vocab_check(),
            'limitations':['Cyclic main design excludes noncyclic permutations; separate full-permutation challenge reports this restriction.',
                           'All texts are generated literal English accounts; this is not a human-rated empathy dataset.',
                           'Full-name and whole-event split separation does not mean individual common words were unseen in model pretraining.',
                           'Source/order/generic auxiliary tasks are not assumed equally difficult; record baseline accuracy and tokenizer lengths.',
                           'Question challenge reuses main test bases; group and bootstrap by original base, not by question wording.']}


if __name__=='__main__':
    print(json.dumps(self_check(),ensure_ascii=False,indent=2))
