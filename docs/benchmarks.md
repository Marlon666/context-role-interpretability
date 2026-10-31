# Measured benchmarks

Snapshot: 31 October 2026. Values below are regenerated from exported evidence. Percentages and percentage-point intervals are displayed to two decimals; JSON/CSV preserves the original precision. An implementation-audit PASS is distinct from a scientific success criterion.

## 1. Complete RAMS TEST task

All 871 events, 3,261 role queries and 2,023 gold links are included. Micro-F1 requires an exact span and role. Epochs and thresholds were selected on DEV before the original TEST forwards.

| Training arm | Seed 17 | Seed 29 | Seed 43 | Mean F1 | 95% source-bootstrap interval |
| --- | --- | --- | --- | --- | --- |
| full | 45.69% | 45.79% | 45.21% | 45.56% | [43.41, 47.70] |
| roleblind | 22.83% | 21.76% | 22.62% | 22.41% | [20.91, 23.96] |
| frozen_encoder | 1.03% | 1.37% | 1.56% | 1.32% | [0.63, 2.18] |

Intervals condition on these three trained models, rather than representing a population of training seeds. The role-blind arm retains ontology capacity as an output prior. The frozen-encoder head is a weak matched-budget baseline, not an optimized probe.

Thirty-seven TEST events contain an exact normalized 25-word phrase also found in TRAIN/DEV. This is not automatically label leakage. Excluding them leaves mean full-model F1 about 46.03%; intervention gates still pass. Full-task gold-link recall is about 50.37% for same-sentence arguments and 13.11% for cross-sentence arguments relative to the event trigger. This is descriptive, not a causal proof about sentence distance.

[Counts and per-seed CSV](../benchmarks/rams_full_task.csv) · [Task analysis and error breakdown](../evidence/workspace/research_rams_roles/results/confirmation_test/task_analysis.json) · [Independent verification](../evidence/workspace/research_rams_roles/results/confirmation_test/verification_test_task.json)

## 2. Same-story internal role switching

At block 2, selected on DEV, replace role-query states while retaining the same story/event. There are 1,496 eligible directed TEST comparisons from 236 source URLs. The conditional subset requires both original questions to be answered correctly.

| Seed | Both-correct cases | Conditional B success | All-eligible B success | Preset native gates pass |
| --- | --- | --- | --- | --- |
| 17 | 278 | 99.28% | 41.38% | True |
| 29 | 308 | 98.70% | 43.18% | True |
| 43 | 260 | 95.77% | 38.97% | True |

The context-position control has much smaller activation changes than the query intervention, so it does not establish that query positions are uniquely important. High early-layer effects do not imply absence of role information elsewhere or later.

[Independent native confirmation audit](../evidence/workspace/research_rams_roles/results/causal_confirmation/independent_verification.json)

## 3. Cross-story internal role switching

Primary TEST comparisons use opposite answer order between replacement and recipient stories. All seeds use 1,456 eligible directions from 233 recipient source URLs. Replacement stories come from a fixed TRAIN bank seen during learning. Recipient stories and parameters remain unchanged.

| Seed | Both-correct coverage | Conditional B success | All B success | Natural B success | Random B success | B-minus-random 95% CI (points) |
| --- | --- | --- | --- | --- | --- | --- |
| 17 | 276/1456 (18.96%) | 98.19% | 41.28% | 41.00% | 1.82% | [35.61, 43.46] |
| 29 | 300/1456 (20.60%) | 97.67% | 43.20% | 43.61% | 2.27% | [36.91, 45.09] |
| 43 | 258/1456 (17.72%) | 96.12% | 40.04% | 39.63% | 2.75% | [33.75, 40.88] |

**The 96–98% result applies only to the both-correct subset.** All-case intervention accuracy is close to natural role-B accuracy. All three seeds pass the predefined cross-story gates, including after phrase-overlap exclusions. This is controlled transfer, not an accuracy-improvement result.

Same-order versus opposite-order matched comparisons do not show a clear difference; an interval including zero is not proof of equivalence. Lexical role identity, answer type, event schema, fixed-bank selection, and whole-vector mixing remain alternative explanations.

[All metrics, controls and denominators](../benchmarks/rams_cross_story.json) · [Three-seed decisions](../evidence/workspace/research_rams_roles/results/cross_story_confirmation/summary.json)

## 4. What happens when the natural target answer is wrong?

**Post-hoc exploratory analysis.** Restrict to nonempty, incorrect natural B outputs, then compare the entire output multiset. Empty outputs are excluded from this denominator and analyzed separately in the evidence.

| Seed | Natural nonempty errors | Same wrong answer reproduced | Corrected instead | Reproduction 95% CI |
| --- | --- | --- | --- | --- |
| 17 | 482 | 447/482 (92.74%) | 2.28% | [90.23, 95.14] |
| 29 | 550 | 506/550 (92.00%) | 2.91% | [89.08, 94.42] |
| 43 | 472 | 422/472 (89.41%) | 3.60% | [85.23, 93.00] |

Interpretation: the state replacement often makes the model behave as if asked B, including reproducing B's errors. It does not repair missing task competence. A separate audit sampled 1,008 raw output Counters and matched the recorded analysis.

[Full error report](../evidence/workspace/research_rams_roles/results/wrong_answer_analysis/concise_summary.json) · [Raw-sample audit](../evidence/workspace/research_rams_roles/results/wrong_answer_analysis/raw_sample_verification.json)

## 5. Remove information from the replacement input

**DEV-only, seed 17, fixed block 2.** N uses the natural replacement input. P retains the role/event/trigger prefix but masks the story. R retains only CLS, role framing/words and the prefix separator. The recipient always keeps the full story. There are 1,762 eligible directions; the fixed both-correct subset has 320 directions from 94 source URLs.

| Replacement | All B success | Fixed-subset B success | Fixed-subset A retention | B change CI (points) | A change CI (points) | Joint preservation |
| --- | --- | --- | --- | --- | --- | --- |
| N | 41.66% | 96.56% | 98.12% | [0.00, 0.00] | [0.00, 0.00] | Reference |
| P | 40.24% | 93.44% | 95.62% | [-5.29, -1.01] | [-5.07, -0.32] | FAIL |
| R | 38.14% | 86.56% | 93.75% | [-13.39, -6.49] | [-7.31, -1.49] | FAIL |

The preset rule requires **both** lower confidence bounds to be above -5 percentage points. P fails despite a B point difference of only -3.125 points; uncertainty crosses the bound. R loses 10 points in conditional B success. Both still exceed random controls. Masking changes attention normalization and creates unusual inputs, so neither failure proves that the removed story facts are necessary.

[Metrics and decisions](../benchmarks/rams_lexical_control.json) · [Independent audit: implementation PASS, scientific controls FAIL](../evidence/workspace/research_rams_roles/results/lexical_control_dev/independent_verification.json)

## 6. Historical external retention benchmark

The Qwen3-4B synthetic-role training study additionally evaluated DREAM: 2,041 questions from 1,287 dialogues. This tests reading-comprehension retention, not empathy or internal role semantics. It must not be compared numerically with RAMS F1.

| Model/adapter | DREAM accuracy | 95% dialogue-bootstrap CI |
| --- | --- | --- |
| base | 90.74% | [89.47, 91.95] |
| main_only_s17 | 90.94% | [89.69, 92.16] |
| generic_s17 | 90.94% | [89.70, 92.17] |
| order_s17 | 90.98% | [89.76, 92.23] |
| source_s17 | 90.89% | [89.63, 92.11] |
| main_only_s29 | 90.69% | [89.45, 91.93] |
| generic_s29 | 90.84% | [89.59, 92.07] |
| order_s29 | 90.98% | [89.76, 92.20] |
| source_s29 | 91.82% | [90.61, 93.00] |

All four trained arms passed the study's confidence-qualified retention gate. The separate selective mechanism claims did not pass. See [the historical study summary](../evidence/workspace/research_design2/results/summary.json) and [DREAM evidence](../evidence/workspace/research_design2/external/dream/results/summary.json).

## What is not yet a result

Unseen-wording role transfer, a second backbone, unseen replacement-story banks, and a practical general error-repair method have not been demonstrated. The prepared literature reproduction was not run. See [research history](experiment-history.md) and [the next study](roadmap-and-collaboration.md).
