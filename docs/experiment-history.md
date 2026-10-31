# Experiment history: completed, unsuccessful, and unrun

This is a research sequence, not a leaderboard. Stages use different tasks and populations; their scores are not directly comparable. Original English scientific code is archived; selected aggregate evidence is indexed by its original path and hash in [the export manifest](../manifests/export_provenance.json).

| Stage / source directory | Data and question | Outcome and current interpretation |
|---|---|---|
| `empathy-context-pilot` | EPITOME: classify strong Interpretations expression; synthetic context/response swaps | Initial training, probing, and patching completed. The construct is expression labeling, not factual understanding. |
| `empathy-context-pilot/d1_followup` and `mechanistic_v2` | Follow-up context swaps and matched mechanistic checks | Completed exploratory follow-ups. Later task redesign supersedes broad semantic claims; their decisions remain available. |
| Workspace root, `attribution_results` | Synthetic supportive/factual questions and reporter/experiencer attribution with an open generative model | Some behavioral and patching signals passed. Support/style specificity did not. Generation-rule coverage was only 54.2%, failing the scoring gate. Whole-state patches did not isolate a semantic variable. |
| `repair` | Prompt changes and temporary internal changes to reduce synthetic attribution errors | Completed a range of candidate repairs and format/error audits. Useful exploration, but not evidence of a generalizable learned mechanism or repair method. |
| `role_mechanism` | Read role information from a generative model, then intervene at the selected state/subspace | Readout tests passed; causal tests failed. Baseline owner accuracy was 1,039/1,080 and reporter accuracy 1,079/1,080. The tested interventions provided essentially no improvement. Readability of a signal does not imply the model uses that signal at that site. |
| `research_design2` | Qwen3-4B LoRA training on synthetic role questions; main/source tasks and external DREAM retention | Substantive training completed for two seeds. Auxiliary source-task training supported prevention of interference; selective causal mechanism/repair claims failed. Synthetic attribution is not empathy; external DREAM is a retention check, not a role-understanding score. |
| `research_context_training` | EPITOME label prediction plus context/response correspondence learning | The planned success routes failed. The mean main-task gain was about 0.084 percentage points with uncertainty spanning zero; correspondence did not beat the lexical baseline. A late context-value change addresses one route, not all context use. |
| `research_context_fusion` | Add an explicit context branch and train label/pairing objectives | Preset success routes failed. Response-only F1 was about 86.12%, versus 85.79% for context CE and 85.12% with the auxiliary pairing objective. An effect through a hand-built branch is not discovery of a native circuit. |
| `research_context_learning` | Overfit a small pairing set and test whether representations contain source-pair information | A 64-quartet set reached 100% TRAIN but only about 56–57% DEV. A separate source-pair MLP learned more, but source provenance is not factual consistency or empathy. |
| `research_context_transfer` | Transfer a learned source-pair feature into empathy-label prediction | Twelve models completed. All planned scientific routes failed. Retained-feature F1 was 85.2853% versus 85.2814% response-only, with unchanged predicted labels. Historical-baseline noninferiority was not established. Tiny changes in a feature/output are not evidence of semantic forgetting. |
| `research_reverse_screen` | Reverse synthetic queries to look for directional preservation | Rejected. Base inverse-source accuracy was 72.53%; it did not meet the 80% prerequisite, and both seeds lost much more than the allowed five percentage points. This was exploratory reused-DEV screening. |
| `research_reproduction` | A literature-based positive-control reproduction and possible bridge back to context use | Data preparation/audit completed; model experiment **not run**. It contributes no performance result. |
| `research_rams_roles` | Real-news event roles, supervised extraction, native and cross-story activation replacement | Current selected topic. Task learning and controlled role switching replicate across three seeds. Error reproduction is high; automatic repair and abstract semantic-role understanding remain unsupported. |

## Original empathy target

The cleaned EPITOME set used 3,016 examples: label 0: 1,584; label 1: 114; label 2: 1,318. Binary prediction treated level 2 as positive and levels 0/1 as negative (1,318 vs 1,698). TRAIN/validation/TEST sizes were 2,113/451/452. These are human annotations of **strong interpretative empathy expression**. An F1 near 85% does not mean 85% understanding of people.

## Why the direction changed

The early work had two problems: a mismatch between the empathy label and the proposed factual-understanding claim, and weak/selectively unsuccessful causal results. Later engineered context branches made some manipulations easier to measure, but did not establish a native mechanism. RAMS supplies explicit gold roles and spans and allows meaningful full-model training plus intervention analysis.

## What to learn from failures

1. A readable internal signal can be unused by the tested computation, or the intervention can target the wrong site. The failed generative-model readout interventions do not establish absence of role representations.
2. Context-pair classification can solve provenance without improving the task of interest. Pairing accuracy alone is not a criterion for semantic understanding.
3. An auxiliary loss can change representations without a meaningful label-prediction improvement. Report both task behavior and functional effects.
4. Successful switching can transfer errors. “Controllable” and “correct” are different properties.
5. A failed out-of-distribution mask does not prove the masked facts are necessary. This motivates a more natural wording-generalization study.

The next study is proposed in [the roadmap](roadmap-and-collaboration.md). No unsuccessful criterion will be retroactively weakened to label a result successful.
