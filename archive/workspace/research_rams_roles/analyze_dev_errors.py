"""Descriptive DEV errors for the fixed selected full model; no model execution."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def lines(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf8').splitlines() if x.strip()]
def overlap(left,right):return max(left[0],right[0])<=min(left[1],right[1])


def main():
    summary_path=ROOT/'results/summary.json';summary=read(summary_path);selection=summary['selected']['full'];epoch=selection['epoch'];threshold=selection['threshold'];predpath=ROOT/'results/predictions'/f'full_s17_epoch{epoch}_dev_official.jsonl';querypath=ROOT/'data/queries_dev.jsonl';eventpath=ROOT/'data/events_dev.jsonl';preds=lines(predpath);queries=lines(querypath);events=lines(eventpath);byevent={e['doc_key']:e for e in events};byrole=defaultdict(Counter)
    assert [p['doc_key'] for p in preds]==[e['doc_key'] for e in events]
    for p in preds:
        event=byevent[p['doc_key']];value=p['predictions'][0];assert value[0]==event['trigger']
        for start,end,role,confidence in value[1:]:byrole[(p['doc_key'],role)][(start,end)]+=1
    names=['null_correct_abstention','null_false_positive','positive_exact_multiset','positive_empty_miss','positive_other_role_span_only','positive_partial_overlap_boundary_like','positive_other']
    counts={name:0 for name in names};examples={name:[] for name in names};rows=[];other_reasons=Counter();dist={name:dict(gold_links=0,exact_correct_links=0) for name in ('same_sentence','cross_sentence')};total_correct=total_predicted=total_gold=0;correct_link_rows=[];roleconfusion_pairs=Counter();null_false_otherrole=0
    for q in queries:
        event=byevent[q['doc_key']];gold=Counter(map(tuple,q['gold_spans']));pred=byrole[(q['doc_key'],q['role'])];hit=gold&pred;goldset=set(gold);predset=set(pred);other_gold=defaultdict(set)
        for item in event['gold_links']:
            if item['role']!=q['role']:other_gold[tuple(item['span'])].add(item['role'])
        other_exclusive={span for span in other_gold if span not in goldset};exact_target_hit=bool(hit);other_role_matches=predset&other_exclusive
        if not gold:
            category='null_correct_abstention' if not pred else 'null_false_positive'
            if predset&set(other_gold):null_false_otherrole+=1
        elif gold==pred:category='positive_exact_multiset'
        elif not pred:category='positive_empty_miss'
        elif not exact_target_hit and predset<=other_exclusive:
            category='positive_other_role_span_only'
            for span in predset:
                for donor_role in other_gold[span]:roleconfusion_pairs[(q['role'],donor_role)]+=1
        elif not exact_target_hit and all(any(overlap(span,g) for g in goldset) for span in predset):category='positive_partial_overlap_boundary_like'
        else:
            category='positive_other'
            if exact_target_hit:other_reasons['at_least_one_correct_span_but_missing_extra_or_wrong_multiplicity']+=1
            elif other_role_matches:other_reasons['mixture_including_other_role_exact_span']+=1
            elif any(overlap(span,g) for span in predset for g in goldset):other_reasons['mixture_including_partial_target_overlap']+=1
            else:other_reasons['no_exact_other_role_or_target_overlap']+=1
        counts[category]+=1;total_correct+=sum(hit.values());total_predicted+=sum(pred.values());total_gold+=sum(gold.values())
        sm=event['word_sentence_ids'];ts=sm[event['trigger'][0]]
        for span,n in gold.items():
            key='same_sentence' if sm[span[0]]==ts else 'cross_sentence';dist[key]['gold_links']+=n;dist[key]['exact_correct_links']+=hit[span]
        record=dict(query_id=q['id'],doc_key=q['doc_key'],source_url=q['source_url'],event_type=q['event_type'],role=q['role'],gold_spans=[list(s) for s in gold.elements()],predicted_spans=[list(s) for s in pred.elements()],category=category,exact_correct_links=sum(hit.values()),other_role_exact_matches=[dict(span=list(s),other_roles=sorted(other_gold[s])) for s in sorted(other_role_matches)])
        rows.append(record)
        if len(examples[category])<5:examples[category].append(record)
    assert sum(counts.values())==len(queries)==3439
    positive=sum(bool(q['gold_spans']) for q in queries);null=len(queries)-positive
    assert sum(v for k,v in counts.items() if k.startswith('positive_'))==positive and counts['null_correct_abstention']+counts['null_false_positive']==null
    measured=dict(correct=total_correct,predicted=total_predicted,gold=total_gold,precision=total_correct/total_predicted,recall=total_correct/total_gold,f1=2*total_correct/(total_predicted+total_gold))
    for k,v in measured.items():assert abs(v-selection['metrics']['primary'][k])<1e-12,(k,v,selection['metrics']['primary'][k])
    for v in dist.values():v['micro_recall']=v['exact_correct_links']/v['gold_links'] if v['gold_links'] else None
    result=dict(status='DESCRIPTIVE_DEV_ANALYSIS_COMPLETE',authorship_scope='Runner-author descriptive analysis; primary metrics already separately checked. Not a new independent test or mechanism finding.',created_utc=datetime.now(timezone.utc).isoformat(),selection=dict(arm='full',seed=17,epoch=epoch,threshold=threshold,selected_on='DEV exact-link microF1'),data_scope=dict(dev_events=len(events),source_urls=len({e['source_url'] for e in events}),queries=len(queries),positive_queries=positive,null_queries=null),category_rule_order=[
        'First separate gold-empty and gold-positive queries. For gold-empty,empty prediction is correct abstention;any nonempty prediction is a false positive.',
        'For positive queries,exact equality of gold and prediction Counters is success,including repeated same-span entries.',
        'Otherwise an empty prediction is a complete miss.',
        'Otherwise classify as other-role-span-only only if there is no exact target-span hit and EVERY predicted distinct span exactly equals an annotated span for a DIFFERENT role of the same event,excluding spans also in the target gold.',
        'Otherwise classify as partial-overlap/boundary-like only if there is no exact target-span hit and EVERY predicted span overlaps at least one target gold span. This includes overlong/short spans;overlap alone does not prove pure boundary error.',
        'All remaining positive errors are other,including incomplete multi-value answers,extra/mixed spans,wrong multiplicity,and unrelated spans. Categories are mutually exclusive by this priority.'
      ],counts=counts,positive_error_counts={k:v for k,v in counts.items() if k.startswith('positive_') and k!='positive_exact_multiset'},other_positive_error_subcategories=dict(other_reasons),null_false_positive_with_another_role_gold_span=null_false_otherrole,role_confusion_like_pairs=[dict(queried_role=a,predicted_span_gold_role=b,count=n) for (a,b),n in roleconfusion_pairs.most_common(15)],sentence_distance_gold_link_recall=dist,reconstructed_full_primary=measured,examples=examples,query_records=rows,input_sha256={str(path.resolve()):sha(path) for path in (summary_path,predpath,querypath,eventpath,Path(__file__))},limits=[
        'DEV was used to select checkpoint and threshold. Counts are descriptive and not independent held-out generalization.',
        'Other-role exact matching is an observable error pattern,not proof that a particular internal role representation caused the error.',
        'Partial overlap can arise from semantic errors,oversized spans or annotation-boundary conventions. Call it boundary-like,not definitively only a boundary mistake.',
        'Gold spans can legitimately share text across roles;exclusive-other-role condition prevents calling a valid target span a role confusion.',
        'Sentence-distance microrecall uses gold link multiplicities,not query counts;no uncertainty or causal inference is claimed.'
      ])
    path=ROOT/'results/dev_error_analysis.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(dict(status=result['status'],counts=counts,other_positive_error_subcategories=dict(other_reasons),distance=dist,primary=measured),ensure_ascii=False))


if __name__=='__main__':main()
