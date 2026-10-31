"""Read-only schema/split audit of official RAMS 1.0c, no model or neural outputs."""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime,timezone
from difflib import SequenceMatcher
import hashlib
import itertools
import json
from pathlib import Path
import re
from urllib.parse import urlsplit,parse_qsl,urlencode
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'sources/rams/RAMS_1.0c'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
def norm(tokens):return ' '.join(tokens).casefold()
def url_key(url):
    p=urlsplit(url);host=(p.hostname or '').casefold();host=host[4:] if host.startswith('www.') else host
    params=sorted((k,v) for k,v in parse_qsl(p.query,keep_blank_values=True) if not k.casefold().startswith('utm_') and k.casefold() not in ('fbclid','gclid'))
    return host+p.path.rstrip('/')+('?' + urlencode(params) if params else '')
def plain_role(raw):
    m=re.fullmatch(r'evt(\d+)arg(\d+)(.+)',raw)
    return m.group(3) if m else None


def main():
    manifest=json.loads((ROOT/'sources/rams/download_manifest.json').read_text(encoding='utf8'))
    failures=[];checks=0;inputs={}
    def check(ok,name,detail=None):
        nonlocal checks
        checks+=1
        if not ok:failures.append({'check':name,'detail':detail})
    for p in sorted(BASE.rglob('*')):
        if p.is_file():inputs[str(p.resolve())]=sha(p)
    archive=ROOT/'sources/rams/RAMS_1.0c.tar.gz';inputs[str(archive.resolve())]=sha(archive);check(sha(archive)==manifest['sha256'],'official downloaded archive sha256')
    ontology={}
    for line in (BASE/'scorer/event_role_multiplicities.txt').read_text().splitlines():
        v=line.split();check(len(v)%2==1,'ontology role/count pairs',v[0]);roles={v[i]:int(v[i+1]) for i in range(1,len(v),2)}
        check(v[0] not in ontology,'unique ontology event type',v[0]);ontology[v[0]]=roles
    data={};stats={};indices={};role_examples=[];absence_examples=[];trigger_overlap_notes={};token_index={};url_index={}
    for split in ('train','dev','test'):
        records=[json.loads(x) for x in (BASE/'data'/f'{split}.jsonlines').read_text(encoding='utf8').splitlines() if x.strip()];data[split]=records
        ids=defaultdict(list);urls=defaultdict(list);canonical=defaultdict(list);texts=defaultdict(list);sentences=defaultdict(list);shingles=defaultdict(set)
        eventtypes=Counter();goldroles=Counter();slotmultiplicity=Counter();argdistance=Counter();slotcounts=Counter();windowlen=Counter();tokenlens=[];multivalues=[];exceeded=[];nolinks=[];role_pairs=0;strictpairs=0;pair_events=0;strict_pair_events=0;zeroargroles=Counter();shared_goldspan_roles=0;differentraw_samecanonical=[]
        links_count=0;candidate_slots=0;candidate_capacity=0;duplicate_links=0;entdisagreement=[];trigger_sentence_count=Counter();not_five=Counter();arglength=Counter();trigger_overlap=[]
        for n,r in enumerate(records):
            key=r['doc_key'];ids[key].append(n);urls[r['source_url']].append(key);canonical[url_key(r['source_url'])].append(key)
            toks=[t for sentence in r['sentences'] for t in sentence];texts[digest(norm(toks))].append(key);windowlen[len(r['sentences'])]+=1;tokenlens.append(len(toks))
            token_index[key]=[t.casefold() for t in toks];url_index[key]=r['source_url']
            for sentence in r['sentences']:
                if len(sentence)>=12:sentences[digest(norm(sentence))].append(key)
            for i in range(len(toks)-24):shingles[digest(norm(toks[i:i+25]))].add(key)
            check(r['split']==split,key+'/declared split');check(len(r['evt_triggers'])==1,key+'/one gold trigger');evt=r['evt_triggers'][0];trigger=tuple(evt[:2]);check(len(evt[2])==1,key+'/one gold type');eventtype=evt[2][0][0];eventtypes[eventtype]+=1
            check(eventtype in ontology,key+'/event type in ontology');legal=ontology[eventtype];candidate_slots+=len(legal);candidate_capacity+=sum(legal.values());check(0<=trigger[0]<=trigger[1]<len(toks),key+'/trigger valid inclusive span')
            sentmap=[i for i,s in enumerate(r['sentences']) for _ in s];check(sentmap[trigger[0]]==sentmap[trigger[1]],key+'/trigger within sentence');trigger_sentence_count[sentmap[trigger[0]]]+=1
            links=r['gold_evt_links'];links_count+=len(links);canon=defaultdict(list);rawrole=defaultdict(set);seen=Counter();ent=set()
            for start,end,labels in r['ent_spans']:
                for label,confidence in labels:ent.add((start,end,label))
            fromlinks=set()
            for triggerlink,arg,raw in links:
                role=plain_role(raw);check(role is not None,key+'/raw role schema',raw);check(tuple(triggerlink)==trigger,key+'/link target trigger');check(role in legal,key+'/role legal',role);check(0<=arg[0]<=arg[1]<len(toks),key+'/arg valid inclusive span');check(sentmap[arg[0]]==sentmap[arg[1]],key+'/arg within sentence')
                if max(arg[0],trigger[0])<=min(arg[1],trigger[1]):trigger_overlap.append(dict(doc_key=key,trigger=list(trigger),argument=arg,role=role,exact=tuple(arg)==trigger))
                canon[role].append(tuple(arg));rawrole[role].add(raw);goldroles[role]+=1;seen[(trigger,tuple(arg),role)]+=1;fromlinks.add((arg[0],arg[1],raw));argdistance[sentmap[arg[0]]-sentmap[trigger[0]]]+=1;arglength[arg[1]-arg[0]+1]+=1
            if ent!=fromlinks:entdisagreement.append(key)
            check(ent==fromlinks,key+'/ent_spans exactly annotated gold args, not independent candidates')
            duplicate_links+=sum(v-1 for v in seen.values() if v>1)
            if not links:nolinks.append(key)
            for role in legal:
                count=len(canon.get(role,[]));slotmultiplicity[count]+=1
                if count==0:zeroargroles[role]+=1
                if count>1:multivalues.append({'doc_key':key,'event_type':eventtype,'role':role,'spans':canon[role],'ontology_capacity':legal[role],'raw_role_ids':sorted(rawrole[role])})
                if count>legal[role]:exceeded.append({'doc_key':key,'role':role,'count':count,'capacity':legal[role]})
                if len(rawrole[role])>1:differentraw_samecanonical.append({'doc_key':key,'role':role,'ids':sorted(rawrole[role])})
            slotcounts[len(canon)]+=1
            available=list(canon);pairs=list(itertools.permutations(available,2));role_pairs+=len(pairs);pair_events+=bool(pairs);strict=0
            for left,right in pairs:
                if set(canon[left])&set(canon[right]):shared_goldspan_roles+=1
                if len(canon[left])==len(canon[right])==1 and not (max(canon[left][0][0],canon[right][0][0])<=min(canon[left][0][1],canon[right][0][1])):strict+=1
            strictpairs+=strict;strict_pair_events+=strict>0
        for key,v in ids.items():check(len(v)==1,split+'/unique doc_key',key)
        stats[split]={'examples':len(records),'unique_doc_keys':len(ids),'unique_source_urls':len(urls),'unique_canonical_source_urls':len(canonical),'unique_normalized_windows':len(texts),'repeated_source_urls_within_split':sum(len(v)>1 for v in urls.values()),'max_events_from_one_source_url':max(map(len,urls.values())),'gold_links':links_count,'gold_types':len(eventtypes),'gold_roles':len(goldroles),'ontology_event_role_queries':candidate_slots,'ontology_total_capacity':candidate_capacity,'present_role_queries':candidate_slots-slotmultiplicity[0],'absent_role_queries':slotmultiplicity[0],'absent_fraction':slotmultiplicity[0]/candidate_slots,'per_query_gold_count_distribution':dict(sorted(slotmultiplicity.items())),'multi_value_roles_count':len(multivalues),'multi_value_examples':multivalues[:10],'ontology_capacity_exceeded_count':len(exceeded),'ontology_capacity_exceeded_examples':exceeded[:10],'multiple_raw_role_ids_same_canonical_role':differentraw_samecanonical[:10],'duplicate_exact_canonical_links':duplicate_links,'gold_ent_link_disagreements':entdisagreement,'zero_argument_events':len(nolinks),'window_sentence_counts':dict(sorted(windowlen.items())),'token_length_min':min(tokenlens),'token_length_max':max(tokenlens),'token_length_mean':sum(tokenlens)/len(tokenlens),'examples_over_450_words':sum(v>450 for v in tokenlens),'argument_word_length_counts':dict(sorted(arglength.items())),'argument_sentence_distance_counts':dict(sorted(argdistance.items())),'gold_roles_per_event':dict(sorted(slotcounts.items())),'events_with_at_least_two_answered_roles':pair_events,'ordered_answered_role_pairs':role_pairs,'events_with_two_single_distinct_nonoverlapping_role_spans':strict_pair_events,'ordered_single_distinct_nonoverlapping_role_pairs':strictpairs,'ordered_role_pairs_sharing_exact_gold_span':shared_goldspan_roles,'types':dict(sorted(eventtypes.items())),'roles':dict(sorted(goldroles.items()))}
        indices[split]={'doc_key':ids,'source_url':urls,'canonical_source_url':canonical,'normalized_window':texts,'sentence_12plus_words':sentences,'shingle_25words':shingles}
        trigger_overlap_notes[split]={'gold_links_overlapping_trigger':len(trigger_overlap),'exact_same_span':sum(r['exact'] for r in trigger_overlap),'all_records':trigger_overlap}
    overlap={}
    for left,right in itertools.combinations(data,2):
        out={}
        for kind in indices[left]:
            shared=set(indices[left][kind])&set(indices[right][kind]);lr=set();rr=set()
            for k in shared:lr.update(indices[left][kind][k]);rr.update(indices[right][kind][k])
            out[kind]={'shared_keys':len(shared),'left_examples':len(lr),'right_examples':len(rr),'example_matches':[{'key':k,'left':sorted(indices[left][kind][k])[:3],'right':sorted(indices[right][kind][k])[:3]} for k in sorted(shared)[:10]]}
            if kind=='shingle_25words':
                pairs=set()
                for k in shared:pairs.update(itertools.product(indices[left][kind][k],indices[right][kind][k]))
                lengths=[]
                for l,r in sorted(pairs):
                    longest=SequenceMatcher(None,token_index[l],token_index[r],autojunk=False).find_longest_match().size
                    lengths.append({'left':l,'right':r,'longest_common_contiguous_words':longest,'fraction_of_shorter_window':longest/min(len(token_index[l]),len(token_index[r])),'left_source_url':url_index[l],'right_source_url':url_index[r]})
                lengths.sort(key=lambda x:(-x['longest_common_contiguous_words'],x['left'],x['right']))
                out[kind]['candidate_event_pairs']=len(pairs);out[kind]['longest_common_phrase_top10']=lengths[:10];out[kind]['left_example_ids']=sorted(lr);out[kind]['right_example_ids']=sorted(rr)
                affected_urls={url_index[k] for k in rr};out[kind]['right_source_urls_affected']=len(affected_urls);out[kind]['right_examples_in_affected_source_urls']=sum(r['source_url'] in affected_urls for r in data[right]);out[kind]['right_source_url_ids_for_conservative_sensitivity']=sorted(affected_urls)
        overlap[left+'__'+right]=out
    ontology_summary={'event_types':len(ontology),'canonical_role_names':len(set(r for roles in ontology.values() for r in roles)),'event_role_pairs':sum(len(r) for r in ontology.values()),'capacity_distribution':dict(Counter(v for roles in ontology.values() for v in roles.values())),'multiple_capacity_entries':[{'event_type':t,'role':r,'capacity':v} for t,roles in ontology.items() for r,v in roles.items() if v>1]}
    report={'status':'SCHEMA_VALID_WITH_DATA_NOTES' if not failures else 'REVIEW_REQUIRED','checked_at_utc':datetime.now(timezone.utc).isoformat(),'scope':'Read-only official RAMS1.0c data/schema/split audit. No neural results or model outputs read.','checks':checks,'failures':failures,'archive_sha256':sha(archive),'input_sha256':inputs,'ontology':ontology_summary,'splits':stats,'cross_split_overlap':overlap,'trigger_argument_overlap':trigger_overlap_notes,
      'data_notes':['A preliminary audit assumed trigger/argument spans must be disjoint from the annotation guideline. Actual gold has235 overlapping links (187TRAIN/27DEV/21TEST); the initial failed-assumption report is preserved separately. Do not suppress these gold spans or call this a parsing bug.','Exact URLs, canonical URLs, doc_keys and complete normalized windows do not cross official splits. Shared long phrases remain across different URLs; this is observed textual overlap, not proof every affected example leaks its answer.','Keep official full-split main scores and preregister a conservative shared-text/source-family sensitivity analysis. Do not delete inconvenient examples after seeing model results.'],
      'task_boundary':{'full_event_argument_extraction':'Given the passage and its gold event trigger/type, enumerate every role licensed by the event type and predict zero or more inclusive argument spans. Merge predictions back to per-event records and score exact (trigger,span,canonical role) links with the official scorer, preserving its multiset convention. Gold trigger/type are supplied, so this is not end-to-end trigger discovery.','answered_role_only_QA':'Choosing questions only for roles found in gold_evt_links leaks role presence as an oracle. This is conditional span selection with known-present roles, suitable only as a labelled diagnostic subset. Its answer EM is not full RAMS EAE F1.','gold_ent_spans':'ent_spans are exactly the annotated gold argument spans in these files. Providing them as candidates is a gold-argument/oracle candidate setting, not free span extraction.','absent_role_target':'For each ontology-legal role without an annotated link, train a null answer for the provided window. It means no annotated explicit filler in this window under the annotation scheme; it does not mean the role has no real-world referent or never appears elsewhere in the article.','multi_value_handling':'Preserve all gold links. A one-start/one-end head can emit at most one span per role unless extended with multiple slots/set prediction/iterative decoding. For the15event types with participant capacity2, two learned span slots with permutation-invariant matching are one feasible adaptation. A raw arg01/arg02 slot is not automatically a semantic first/second participant or text order.','duplicate_multiset':'Official scorer normalizes evt###arg##participant to participant and uses Counter. There are34/6/7 excess identical canonical links in TRAIN/DEV/TEST; two participant slots can point to the same span. Do not silently deduplicate gold or predictions if claiming exact official evaluation.','zero_argument_events':'Keep all250/28/23 TRAIN/DEV/TEST events whose entire gold link list is empty. Dropping them gives oracle event-level answerability.','token_window_handling':'Gold indices refer to original flattened words, inclusive. Subword encoding must map both endpoints back exactly. If a context exceeds model length, use documented overlapping windows and global decoding or clearly report a restricted task; never change a truncated-away positive answer to semantic null.','primary_metric':'Official micro precision/recall/F1 on exact labelled links over all examples/roles, including null decisions; add argument identification F1, null precision/recall and positive-role span EM as explicitly secondary diagnostics. Do not substitute all-query accuracy because nulls can dominate.','split_unit':'Keep official splits. Use source_url or documented source-connected grouping for uncertainty and internal splits, because one article can contribute several event windows. doc_key is a per-event-window identifier, not necessarily an independent news article.'},
      'causal_diagnostic_design':{'eligible_pairs':'Same event passage and trigger, two different ontology-legal roles with annotated, single, distinct nonoverlapping spans. This ensures both questions are valid and yields unambiguous donor-vs-recipient answers. Report this restriction and coverage separately from full-task metrics.','counterfactual_gold':'For an intervention from roleA query to roleB query, the donor answer is roleB gold for that same passage. Never retain roleA gold after changing the actual question and call roleB incorrect. Compare intervention to natural roleB forward and original roleA forward.','controls':['Unchanged-state replay and restoration must reproduce baseline.','Patch matched positions/sites with role-token alignment accounted for; token count differences must not silently shift the passage.','Use random or same-role different-event controls of matched magnitude/site and report off-distribution limits.','Separate donor-target shift in scores from complete output fidelity to natural donor question.','Choose layers/sites and intervention strengths on TRAIN/DEV; reserve TEST for one frozen experiment.','Do not pick only successful intervention examples or only correct-baseline pairs for the main task; if a correct-baseline subset is used, report unconditional coverage and paired subset counts.'],'interpretation_limit':'A controlled transfer can establish causal influence of a query-dependent internal state on role-conditioned span selection. It does not by itself show abstract human role understanding or isolate a unique role variable: the state may carry lexical query identity and other signals. Generalize across held-out role paraphrases/event types and compare lexical/position controls before stronger claims.'},
      'literature_primary_sources':[{'url':'https://nlp.jhu.edu/rams/','use':'Official version and data schema;1.0 fixes old overlap and1.0c fixes swapped precision/recall.'},{'url':'https://aclanthology.org/2020.acl-main.718.pdf','use':'Annotation asks for closest explicit role filler within the window; original experiments distinguish gold-argument and full-candidate settings.'},{'url':'https://arxiv.org/abs/2010.04098','use':'Existing BERTering RAMS attention-head probing prevents claiming first role-representation analysis on RAMS.'}],
      'paper_based_annotation_summary':'Annotations select a nearby explicit span per role in a short trigger-centered window; null is a meaningful target. Original RAMS experiments include different candidate-information settings, so headline scores cannot be compared without matching that setting.',
      'recommendation':'Use the official complete role inventory and null decisions for the trained EAE task, with a clearly labelled answered-role paired subset only for mechanistic intervention. Check actual overlap warnings before freezing preprocessing. No data or task definition has been changed by this audit.'}
    report['audit_source_sha256']=sha(__file__)
    report['original_paper_comparison_boundary']='Table2 headline68.3/73.3F1 uses gold argument candidate spans. A free-span extraction model must not compare its score as if this were the same information setting; the old no-given-args baseline is a different row.'
    out=ROOT/'rams_independent_review.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'status':report['status'],'checks':checks,'failures':failures[:5],'ontology':ontology_summary,'splits':{s:{k:v for k,v in st.items() if k in ('examples','unique_source_urls','gold_links','ontology_event_role_queries','absent_role_queries','multi_value_roles_count','ontology_capacity_exceeded_count','ordered_single_distinct_nonoverlapping_role_pairs')} for s,st in stats.items()},'overlap':{s:{k:v['shared_keys'] for k,v in o.items()} for s,o in overlap.items()},'output':str(out)},ensure_ascii=False))


if __name__=='__main__':main()
