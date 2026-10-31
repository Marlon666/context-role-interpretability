"""Regenerate readable benchmark tables from exported numeric evidence, without model inference."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parents[1]

def evidence(rel):
    return json.loads((ROOT/'evidence/workspace'/rel).read_text(encoding='utf-8'))['data']

def pct(x): return f'{100*x:.2f}%'
def interval(x): return f'[{100*x[0]:.2f}, {100*x[1]:.2f}]'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    out=['# Measured benchmarks\n',
         'Snapshot: 31 October 2026. Values below are regenerated from exported evidence. Percentages and percentage-point intervals are displayed to two decimals; JSON/CSV preserves the original precision. An implementation-audit PASS is distinct from a scientific success criterion.\n',
         '## 1. Complete RAMS TEST task\n',
         'All 871 events, 3,261 role queries and 2,023 gold links are included. Micro-F1 requires an exact span and role. Epochs and thresholds were selected on DEV before the original TEST forwards.\n']
    task=evidence('research_rams_roles/results/confirmation_test/task_analysis.json')
    pop=task['populations']['all_official']
    rows=[]
    for arm in ('full','roleblind','frozen_encoder'):
        m=pop['three_fixed_seed_means'][arm]
        rows.append([arm]+[pct(pop['models'][f'{arm}_s{s}']['f1']) for s in (17,29,43)]+[pct(m['mean_f1']),interval(m['example_bootstrap_ci95'])])
    out += [table(['Training arm','Seed 17','Seed 29','Seed 43','Mean F1','95% source-bootstrap interval'],rows)+'\n',
            'Intervals condition on these three trained models, rather than representing a population of training seeds. The role-blind arm retains ontology capacity as an output prior. The frozen-encoder head is a weak matched-budget baseline, not an optimized probe.\n',
            'Thirty-seven TEST events contain an exact normalized 25-word phrase also found in TRAIN/DEV. This is not automatically label leakage. Excluding them leaves mean full-model F1 about 46.03%; intervention gates still pass. Full-task gold-link recall is about 50.37% for same-sentence arguments and 13.11% for cross-sentence arguments relative to the event trigger. This is descriptive, not a causal proof about sentence distance.\n',
            '[Counts and per-seed CSV](../benchmarks/rams_full_task.csv) · [Task analysis and error breakdown](../evidence/workspace/research_rams_roles/results/confirmation_test/task_analysis.json) · [Independent verification](../evidence/workspace/research_rams_roles/results/confirmation_test/verification_test_task.json)\n',
            '## 2. Same-story internal role switching\n',
            'At block 2, selected on DEV, replace role-query states while retaining the same story/event. There are 1,496 eligible directed TEST comparisons from 236 source URLs. The conditional subset requires both original questions to be answered correctly.\n']
    rows=[]
    for seed in (17,29,43):
        s=evidence(f'research_rams_roles/results/causal_confirmation/seed_{seed}/summary.json')
        l=next(x for x in s['layers'] if x['layer']==2)
        rows.append([seed,l['both_correct']['count'],pct(l['both_correct']['means']['query_B_rate']),pct(l['all_eligible']['means']['query_B_rate']),s['native_claim_passed']])
    out += [table(['Seed','Both-correct cases','Conditional B success','All-eligible B success','Preset native gates pass'],rows)+'\n',
            'The context-position control has much smaller activation changes than the query intervention, so it does not establish that query positions are uniquely important. High early-layer effects do not imply absence of role information elsewhere or later.\n',
            '[Independent native confirmation audit](../evidence/workspace/research_rams_roles/results/causal_confirmation/independent_verification.json)\n',
            '## 3. Cross-story internal role switching\n',
            'Primary TEST comparisons use opposite answer order between replacement and recipient stories. All seeds use 1,456 eligible directions from 233 recipient source URLs. Replacement stories come from a fixed TRAIN bank seen during learning. Recipient stories and parameters remain unchanged.\n']
    rows=[]
    for seed in (17,29,43):
        x=evidence(f'research_rams_roles/results/cross_story_confirmation/seed_{seed}/summary.json')['layers']['2']['opposite_order']
        a=x['all_eligible'];b=x['recipient_both_correct']
        rows.append([seed,f"{b['count']}/1456 ({pct(b['count']/1456)})",pct(b['metrics']['cross_B_rate']),pct(a['metrics']['cross_B_rate']),pct(a['conditions']['natural_b']['B_exact']),pct(a['metrics']['random_B_rate']),interval(a['conditional_ci95']['cross_minus_random_B'])])
    out += [table(['Seed','Both-correct coverage','Conditional B success','All B success','Natural B success','Random B success','B-minus-random 95% CI (points)'],rows)+'\n',
            '**The 96–98% result applies only to the both-correct subset.** All-case intervention accuracy is close to natural role-B accuracy. All three seeds pass the predefined cross-story gates, including after phrase-overlap exclusions. This is controlled transfer, not an accuracy-improvement result.\n',
            'Same-order versus opposite-order matched comparisons do not show a clear difference; an interval including zero is not proof of equivalence. Lexical role identity, answer type, event schema, fixed-bank selection, and whole-vector mixing remain alternative explanations.\n',
            '[All metrics, controls and denominators](../benchmarks/rams_cross_story.json) · [Three-seed decisions](../evidence/workspace/research_rams_roles/results/cross_story_confirmation/summary.json)\n',
            '## 4. What happens when the natural target answer is wrong?\n',
            '**Post-hoc exploratory analysis.** Restrict to nonempty, incorrect natural B outputs, then compare the entire output multiset. Empty outputs are excluded from this denominator and analyzed separately in the evidence.\n']
    wrong=evidence('research_rams_roles/results/wrong_answer_analysis/concise_summary.json')['reports']
    rows=[]
    for seed in (17,29,43):
        x=wrong[f'cross_story_test_seed_{seed}']['opposite_order']['all_sentences']
        e=x['nonempty_B_error_reproduction'];r=x['nonempty_B_error_repair']
        rows.append([seed,x['nonempty_B_error_directions'],f"{int(e['numerator_sum'])}/{e['denominator_directed_cases']} ({pct(e['mean'])})",pct(r['mean']),interval(e['ci95'])])
    out += [table(['Seed','Natural nonempty errors','Same wrong answer reproduced','Corrected instead','Reproduction 95% CI'],rows)+'\n',
            'Interpretation: the state replacement often makes the model behave as if asked B, including reproducing B\'s errors. It does not repair missing task competence. A separate audit sampled 1,008 raw output Counters and matched the recorded analysis.\n',
            '[Full error report](../evidence/workspace/research_rams_roles/results/wrong_answer_analysis/concise_summary.json) · [Raw-sample audit](../evidence/workspace/research_rams_roles/results/wrong_answer_analysis/raw_sample_verification.json)\n',
            '## 5. Remove information from the replacement input\n',
            '**DEV-only, seed 17, fixed block 2.** N uses the natural replacement input. P retains the role/event/trigger prefix but masks the story. R retains only CLS, role framing/words and the prefix separator. The recipient always keeps the full story. There are 1,762 eligible directions; the fixed both-correct subset has 320 directions from 94 source URLs.\n']
    lex=json.loads((ROOT/'benchmarks/rams_lexical_control.json').read_text(encoding='utf-8'))
    rows=[]
    for mode in ('N','P','R'):
        m=lex['metrics'][mode]
        rows.append([mode,pct(m['all_cross_B']),pct(m['fixed_subset_cross_B']),pct(m['fixed_subset_same_A']),interval(m['B_difference_from_N_ci95']),interval(m['A_difference_from_N_ci95']),'Reference' if mode=='N' else 'FAIL'])
    out += [table(['Replacement','All B success','Fixed-subset B success','Fixed-subset A retention','B change CI (points)','A change CI (points)','Joint preservation'],rows)+'\n',
            'The preset rule requires **both** lower confidence bounds to be above -5 percentage points. P fails despite a B point difference of only -3.125 points; uncertainty crosses the bound. R loses 10 points in conditional B success. Both still exceed random controls. Masking changes attention normalization and creates unusual inputs, so neither failure proves that the removed story facts are necessary.\n',
            '[Metrics and decisions](../benchmarks/rams_lexical_control.json) · [Independent audit: implementation PASS, scientific controls FAIL](../evidence/workspace/research_rams_roles/results/lexical_control_dev/independent_verification.json)\n',
            '## 6. Historical external retention benchmark\n',
            'The Qwen3-4B synthetic-role training study additionally evaluated DREAM: 2,041 questions from 1,287 dialogues. This tests reading-comprehension retention, not empathy or internal role semantics. It must not be compared numerically with RAMS F1.\n']
    dream=evidence('research_design2/external/dream/results/summary.json')
    rows=[]
    for name,m in dream['models'].items():
        rows.append([name,pct(m['accuracy']['estimate']),interval(m['accuracy']['ci95'])])
    out += [table(['Model/adapter','DREAM accuracy','95% dialogue-bootstrap CI'],rows)+'\n',
            'All four trained arms passed the study\'s confidence-qualified retention gate. The separate selective mechanism claims did not pass. See [the historical study summary](../evidence/workspace/research_design2/results/summary.json) and [DREAM evidence](../evidence/workspace/research_design2/external/dream/results/summary.json).\n',
            '## What is not yet a result\n',
            'Unseen-wording role transfer, a second backbone, unseen replacement-story banks, and a practical general error-repair method have not been demonstrated. The prepared literature reproduction was not run. See [research history](experiment-history.md) and [the next study](roadmap-and-collaboration.md).\n']
    (ROOT/'docs/benchmarks.md').write_text('\n'.join(out),encoding='utf-8')
    print('Rendered docs/benchmarks.md from exported evidence.')

if __name__=='__main__': main()
