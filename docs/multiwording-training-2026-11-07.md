# Multi-wording training on RAMS, November 7, 2026

All six models started from the original pretrained DistilBERT. Canonical-only and mixed-wording training shared initial weights within each seed, stories, batch order and optimizer updates. Every focal question in the mixed arm was presented in all three training forms exactly once across three epochs. [Chinese stage report](../reports/cs230-multiwording-training-2026-11-07.pdf)

The evaluation used 2,532 queries and 1,275 gold spans from 627 news sources across eight roles, including null questions. The primary endpoint averages exact-span micro-F1 separately for two held-out wording families and three fixed models. All 16 complete evaluation expressions were reserved before training. Words and stems may recur across expressions. AI review of the inventory covered event roles and tokenizer lengths. Human equivalence review remains open.

| Held-out wording | Queries | Canonical-only training F1 | Mixed training F1 | Difference, 95% source-cluster interval |
| --- | ---: | ---: | ---: | --- |
| eight roles | 2532 | 23.57 | 34.72 | 11.15 [9.59, 12.68] |
| recipient | 450 | 24.45 | 23.69 | -0.76 [-2.84, 1.37] |
| place | 1246 | 22.13 | 40.91 | 18.79 [15.98, 21.63] |
| other six | 836 | 23.99 | 32.52 | 8.53 [6.05, 11.02] |

On the original wording, F1 changed by 0.04 points with a 95% interval of [-0.83, 0.89]. The prespecified practical gain criterion required an unseen gain of at least 3 points and a positive lower bound. The retention criterion required a canonical lower bound above -2 points. Gain criterion: True. Retention criterion: True. [Per-family, seed and role results](../archive/workspace/research_multiwording/evaluation/summary.json)

## Recipient and place depend on the wording family

| Role and held-out family | Standard | Mixed | Difference, 95% interval |
| --- | ---: | ---: | --- |
| recipient, description | 24.49 | 35.75 | 11.26 [8.06, 14.68] |
| recipient, question | 24.41 | 11.63 | -12.78 [-16.04, -9.46] |
| place, description | 29.31 | 40.48 | 11.16 [8.75, 13.68] |
| place, question | 14.94 | 41.35 | 26.41 [22.66, 30.10] |

The recipient description shares two words with the training expression 'the receiving party'. The place question resembles its training phrase 'where it happened'. Both full strings were held out. Differences among these fixed forms can reflect lexical overlap, question structure, and role semantics.

## Block 2 cross-story intervention

All 536 directed comparisons used source-disjoint training donors. Recipient and donor stories had the same event/role pairing, disjoint answer surface forms and opposite answer order. On the five-token held-out descriptions, patching the donor B state caused an exact gold B response in 20.15% of cases under canonical-only training and 33.08% under mixed training. The difference was 12.94 percentage points, 95% interval [10.66, 15.31]. Natural B competence, same-role A control, four per-token norm-matched random controls, fixed subsets and error reproduction are reported for both families and each model. [Intervention results](../archive/workspace/research_multiwording/cross_story/summary.json) and [direct-answer comparison](../archive/workspace/research_multiwording/cross_story/fidelity.json)

The improvement in patched accuracy minus the improvement in direct B accuracy was -1.18 points, 95% interval [-2.51, 0.12]. On the canonical-both-correct subset, 0/3 mixed-training seeds met all support, specificity and preservation criteria. These comparisons pertain to the description family.

## Provenance and replay

The salted news-source split assigned 5,873 official TRAIN events to fitting and 1,456 to the holdout. Six training runs used 4,119 AdamW updates each, a fixed final checkpoint and threshold zero. No official TEST forwards were used. The supplemental overlap analysis removes holdout stories sharing any contiguous 25-word phrase with fitting stories. [Independent count reconciliation](../archive/workspace/research_multiwording/natural_reconciliation.json) and [training audit](../archive/workspace/research_multiwording/training/audit.json)

Start from the complete historical RAMS prepared assets and local pretrained snapshot described in the [artifact map](artifacts-and-data.md). Copy the scientific scripts and the two protocols into a fresh sibling of the original research_rams_roles and research_role_wording directories. Large weights, held-out news, raw logits and per-query descriptions remain on the research machine. Commands below run from that sibling directory with the tested RAMS dependencies and a CUDA GPU.

```sh
python train_multi.py --split --train
python audit_training.py
python audit_multi.py --split
python cross_multi.py --prepare
python evaluate_multi.py --prepare --run --analyze
python audit_multi.py --natural
# Run the last two commands when the positive natural-gain trigger is met.
python cross_multi.py --run --analyze
python cross_fidelity.py
```

The cross-story preparation freezes the pair selection before held-out inference. The cross-story run reads the positive natural-gain trigger. The PDF and original aggregate files have [content hashes](../manifests/multiwording-training-2026-11-07.json).
