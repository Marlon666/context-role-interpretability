"""Independent full annotation-only TRAIN donor / DEV recipient pairing audit."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl, urlencode
import hashlib, json, traceback
import numpy as np
from verify_causal import Audit, endpoints

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/cross_story_dev'


def canonical(url):
    p = urlsplit(url)
    host = (p.hostname or '').casefold()
    if host.startswith('www.'): host = host[4:]
    params = [(k,v) for k,v in parse_qsl(p.query,keep_blank_values=True)
        if not k.casefold().startswith('utm_') and k.casefold() not in ('fbclid','gclid')]
    return host + p.path.rstrip('/') + ('?' + urlencode(sorted(params)) if params else '')


def reconstruct(a, split, rolefield):
    events = a.read(ROOT/f'data/events_{split}.jsonl', True)
    emap = {e['doc_key']:e for e in events}
    queries = a.read(ROOT/f'data/queries_{split}.jsonl', True)
    rows = a.read(ROOT/f'data/rows_{split}.jsonl', True)
    path = ROOT/f'data/encoded_{split}.npz';a.file(path)
    with np.load(path,allow_pickle=False) as f:
        arrays = {k:f[k].copy() for k in ('input_ids','input_mask','start_word','end_word','word_sentence','start_valid','end_valid')}
    groups = defaultdict(list)
    for i,q in enumerate(queries):
        if len(q['gold_spans']) == 1: groups[q['doc_key']].append(i)
    expected=[];reason_counts=Counter()
    for doc in sorted(groups):
        words = [word for sentence in emap[doc]['sentences'] for word in sentence]
        indices=sorted(groups[doc],key=lambda i:(queries[i]['role'],i))
        for ai,bi in combinations(indices,2):
            qa,qb=queries[ai],queries[bi];ga,gb=qa['gold_spans'][0],qb['gold_spans'][0]
            if max(ga[0],gb[0])<=min(ga[1],gb[1]):reason_counts['overlapping_gold']+=1;continue
            if qa['capacity']!=qb['capacity']:reason_counts['capacity']+=1;continue
            aa={rows[i]['window_index']:i for i in qa['window_rows']};bb={rows[i]['window_index']:i for i in qb['window_rows']}
            choices=[wi for wi in sorted(aa.keys()&bb.keys()) if all(endpoints(arrays,aa[wi],g) is not None for g in (ga,gb))]
            if not choices:reason_counts['no_full_common_window']+=1;continue
            wi=choices[0];ra,rb=aa[wi],bb[wi]
            if not np.array_equal(arrays['input_mask'][ra],arrays['input_mask'][rb]):reason_counts['mask_length']+=1;continue
            positions=[p for p in rolefield if arrays['input_mask'][ra,p]]
            outside=np.ones(512,bool);outside[positions]=False
            a.array(arrays['input_ids'][ra,outside],arrays['input_ids'][rb,outside],split+'/outside role input exact',0,0)
            a.check(bool(positions) and np.any(arrays['input_ids'][ra,positions]!=arrays['input_ids'][rb,positions]),split+'/role field nonempty and changes')
            for field in ('input_mask','start_word','end_word','word_sentence','start_valid','end_valid'):
                a.array(arrays[field][ra],arrays[field][rb],split+'/within-story alignment/'+field,0,0)
            a.equal(qa['event_type'],qb['event_type'],split+'/same supplied event type')
            a.equal(qa['trigger'],qb['trigger'],split+'/same supplied trigger')
            a.equal(qa['source_url'],qb['source_url'],split+'/same source')
            expected.append(dict(id=f'{split}:{doc}::{qa["role"]}|{qb["role"]}::w{wi}',split=split,doc_key=doc,
                source_url=qa['source_url'],event_type=qa['event_type'],roles=[qa['role'],qb['role']],capacity=qa['capacity'],
                role_positions=positions,query_indices=[ai,bi],row_indices=[ra,rb],window_index=wi,gold_spans=[ga,gb],
                surfaces=[' '.join(words[g[0]:g[1]+1]).casefold().strip() for g in (ga,gb)],
                order=1 if ga[0]<gb[0] else -1,text_digest=hashlib.sha256(' '.join(words).casefold().encode()).hexdigest()))
    artifact='bank_train' if split=='train' else 'recipients_dev'
    saved=a.read(ROOT/f'cross_story_annotation_{artifact}.jsonl',True)
    a.equal(len(saved),len(expected),split+'/complete annotation universe size')
    a.equal(saved,expected,split+'/all annotation fields, first windows and ordering reconstructed')
    a.derived[split+'_candidate_exclusions']=dict(reason_counts)
    return expected,dict(events=events,emap=emap,queries=queries,rows=rows,arrays=arrays)


def main():
    a=Audit()
    try:
        a.file(__file__);protocol=a.read(ROOT/'cross_story_protocol.json');prep=a.read(OUT/'preparation.json')
        for path,h in prep['hashes'].items():a.file(ROOT/path,h)
        for key,value in protocol['dependencies'].items():
            if not key.endswith('_sha256') and key+'_sha256' in protocol['dependencies']:
                a.file(ROOT.parent/value,protocol['dependencies'][key+'_sha256'])
        base=a.read(ROOT/'data/prepared_manifest.json')
        for path,h in base['output_hashes'].items():
            if '_train.' in path or '_dev.' in path:a.file(path,h)
        field=base['configuration']['query_field_positions']['role']
        bank,train=reconstruct(a,'train',field);recipients,dev=reconstruct(a,'dev',field)
        trainurls={canonical(e['source_url']) for e in train['events']};devurls={canonical(e['source_url']) for e in dev['events']}
        a.equal(trainurls&devurls,set(),'complete TRAIN/DEV canonical sources disjoint')
        def schema(p):return p['event_type'],tuple(p['roles']),p['capacity'],tuple(p['role_positions'])
        grouped=defaultdict(list)
        for d in bank:grouped[schema(d)].append(d)
        selected=[];excluded=[]
        for r in recipients:
            candidates=[d for d in grouped[schema(r)] if canonical(d['source_url'])!=canonical(r['source_url'])
                and d['source_url']!=r['source_url'] and d['text_digest']!=r['text_digest']
                and set(d['surfaces']).isdisjoint(r['surfaces'])]
            for stratum in ('opposite_order','same_order'):
                eligible=[d for d in candidates if (r['order']!=d['order'])==(stratum=='opposite_order')]
                if not eligible:
                    excluded.append(dict(recipient_pair_id=r['id'],stratum=stratum,reason='no_eligible_fixed_train_donor'))
                    continue
                def rank(d):
                    key=f'31337|{r["id"]}|{stratum}|{d["id"]}'
                    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'),d['id']
                d=min(eligible,key=rank)
                selected.append(dict(recipient_id=r['id'],recipient_source_url=r['source_url'],recipient_event_type=r['event_type'],
                    donor_id=d['id'],donor_source_url=d['source_url'],stratum=stratum,available_donors=len(eligible)))
        saved=a.read(ROOT/'cross_story_annotation_pairs_train_donors_cross_story_answer_surfaces_disjoint.jsonl',True)
        a.equal(saved,selected,'all chosen TRAIN donors and available-candidate counts independently recomputed')
        a.equal(a.read(OUT/'exclusions.jsonl',True),excluded,'all missing-donor exclusions independently exact')
        rmap={r['id']:r for r in recipients};dmap={d['id']:d for d in bank};expected=[]
        for selection in selected:
            r,d=rmap[selection['recipient_id']],dmap[selection['donor_id']]
            words=[w for sentence in dev['emap'][r['doc_key']]['sentences'] for w in sentence]
            window=dev['rows'][r['row_indices'][0]]
            visible=' '+' '.join(words[window['start_word']:window['end_word_exclusive']]).casefold()+' '
            for ai,bi in ((0,1),(1,0)):
                directed=f'{r["id"]}::{r["roles"][ai]}=>{r["roles"][bi]}'
                expected.append(dict(id=directed+f'::stratum={selection["stratum"]}::donor={d["id"]}',
                    directed_recipient_id=directed,recipient_pair_id=r['id'],donor_pair_id=d['id'],stratum=selection['stratum'],
                    source_url=r['source_url'],canonical_source_url=canonical(r['source_url']),donor_source_url=d['source_url'],
                    donor_canonical_source_url=canonical(d['source_url']),doc_key=r['doc_key'],donor_doc_key=d['doc_key'],
                    event_type=r['event_type'],role_a=r['roles'][ai],role_b=r['roles'][bi],role_pair=r['roles'],capacity=r['capacity'],
                    row_a=r['row_indices'][ai],row_b=r['row_indices'][bi],donor_row_a=d['row_indices'][ai],donor_row_b=d['row_indices'][bi],
                    window_index=r['window_index'],donor_window_index=d['window_index'],role_positions=r['role_positions'],
                    gold_a=r['gold_spans'][ai],gold_b=r['gold_spans'][bi],donor_gold_a=d['gold_spans'][ai],donor_gold_b=d['gold_spans'][bi],
                    tokens_a=list(endpoints(dev['arrays'],r['row_indices'][ai],r['gold_spans'][ai])),
                    tokens_b=list(endpoints(dev['arrays'],r['row_indices'][ai],r['gold_spans'][bi])),
                    donor_surfaces=[d['surfaces'][ai],d['surfaces'][bi]],
                    donor_copy_opportunities=[(' '+d['surfaces'][ai]+' ') in visible,(' '+d['surfaces'][bi]+' ') in visible],
                    available_donors=selection['available_donors'],recipient_order=r['order'],donor_order=d['order']))
        pairs=a.read(OUT/'pairs.jsonl',True)
        a.equal(len(pairs),len(expected),'all directed cases count')
        a.equal(len({p['id'] for p in pairs}),len(pairs),'unique directed IDs')
        for i,(actual,want) in enumerate(zip(pairs,expected)):a.equal(actual,want,f'directed case{i}/all recipient-donor metadata and orientation')
        two=defaultdict(list)
        for p in pairs:two[(p['recipient_pair_id'],p['stratum'])].append(p)
        for key,pp in two.items():
            a.equal(len(pp),2,'two directions per selected donor')
            a.equal(pp[0]['donor_pair_id'],pp[1]['donor_pair_id'],'same TRAIN donor in both directions')
            a.equal([pp[0]['row_a'],pp[0]['row_b'],pp[0]['donor_row_a'],pp[0]['donor_row_b']],
                    [pp[1]['row_b'],pp[1]['row_a'],pp[1]['donor_row_b'],pp[1]['donor_row_a']],'recipient and donor roles reverse together')
        stats={}
        for stratum in ('opposite_order','same_order'):
            ss=[s for s in selected if s['stratum']==stratum];reuse=Counter(s['donor_id'] for s in ss)
            stats[stratum]=dict(unordered_recipients=len(ss),directed_recipients=2*len(ss),recipient_urls=len({s['recipient_source_url'] for s in ss}),
                donor_urls=len({s['donor_source_url'] for s in ss}),event_types=len({s['recipient_event_type'] for s in ss}),
                selected_unique_donor_events=len({dmap[s['donor_id']]['doc_key'] for s in ss}),maximum_reuses_of_one_donor=max(reuse.values(),default=0))
        sets=[{s['recipient_id'] for s in selected if s['stratum']==stratum} for stratum in ('opposite_order','same_order')]
        stats['both_order_strata_unordered_recipients']=len(sets[0]&sets[1])
        coverage=dict(annotation_selected=stats,directed_cases=len(pairs),excluded_unordered_strata=len(excluded),
            fixed_train_bank_unordered_pairs=len(bank),dev_base_unordered_pairs=len(recipients),canonical_source_overlap=0,
            selection_uses_predictions=False,source_split='train',recipient_split='dev')
        a.equal(prep['coverage'],coverage,'all declared population coverage exact')
        a.derived['coverage']=coverage
        a.derived['copy_opportunity_cases']=sum(any(p['donor_copy_opportunities']) for p in pairs)
        a.derived['capacity_values']=sorted({p['capacity'] for p in pairs})
    except Exception as exc:a.check(False,'audit exception',dict(error=str(exc),traceback=traceback.format_exc()))
    for path,h in list(a.hashes.items()):a.file(path,h)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,
        input_sha256=a.hashes,derived=a.derived,timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent full annotation-only rebuild of TRAIN donor bank, DEV recipient universe, fixed hash-selected donors, both directed assignments, answer order/surface/source criteria, first common windows and complete coverage. No production pairing/selection code imported.',
        runtime=dict(device='CPU',GPU_used=False,transformer_forward=False,TEST_inputs_read=False,neural_outputs_read=False),
        limitations=['This checks the planned paired assignment, not intervention effects or bootstrap statistics.','Disjoint gold answer surfaces do not eliminate aliases/entity-type shortcuts. Canonical URLs and whole-text digests do not establish complete semantic independence of articles.','TRAIN donor stories are not unseen examples.'])
    path=OUT/'independent_pair_review.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda v:sorted(v) if isinstance(v,set) else str(v))+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,failures=a.failures[:3],derived=a.derived),ensure_ascii=False,default=str))
    return 1 if a.failed else 0


if __name__=='__main__':raise SystemExit(main())
