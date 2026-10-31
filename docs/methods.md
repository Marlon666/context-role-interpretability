# Methods

## Data and task

We use the official [RAMS 1.0c release](https://nlp.jhu.edu/rams/), with 139 event types and 65 canonical roles. Gold event triggers and event types are supplied. The model receives the story and a requested ontology role, and predicts zero, one, or two argument spans. It does **not** receive gold entity spans as candidate answers. This is not end-to-end trigger discovery.

| Official split | Events | Role queries | Model windows | Gold links |
|---|---:|---:|---:|---:|
| TRAIN | 7,329 | 27,370 | 27,453 | 17,026 |
| DEV | 924 | 3,439 | 3,446 | 2,188 |
| TEST | 871 | 3,261 | 3,277 | 2,023 |

All ontology-legal roles are queried, including roles without an annotated answer. An empty annotation means no annotated filler in the provided window, not that no real-world referent exists. Duplicate link entries are preserved with multisets (`Counter`), including two slots with the same span.

The input has a fixed 64-token prefix containing role, event type, and trigger text, followed by up to 447 context subtokens and a separator. Longer passages use deterministic word-aligned windows. The 128-subtoken setting is the **window start step**, not the overlap. Every gold span must be fully represented in at least one window. Valid answer endpoints are original word boundaries within one sentence.

## Supervised learning

The model is a six-block `distilbert-base-uncased` encoder with a newly initialized linear head from hidden size 768 to four logits per token: start/end for two unordered spans. The loss evaluates both assignments of the two gold spans to the two slots, keeps each span's start/end together, and takes the smaller sum of four cross-entropies divided by four. Missing answers use the CLS position.

This adapts question-based extraction from [EEQA](https://aclanthology.org/2020.emnlp-main.49/) and unordered span assignment from [PAIE](https://aclanthology.org/2022.acl-long.466/). It is neither an exact reproduction of those systems nor a new learning algorithm.

| Setting | Value |
|---|---|
| Seeds | 17, 29, 43 |
| Arms per seed | Full fine-tuning; role-blind full fine-tuning; frozen encoder with trainable head |
| Budget per arm | 3 epochs, 5,148 optimizer updates |
| Batch size | 16 |
| Optimizer | AdamW; encoder/head learning rate 3e-5; weight decay 0.01 |
| Schedule | 10% linear warmup, then linear decay |
| Gradient clipping | Norm 1.0 |
| Numeric mode | BF16 training, FP32 evaluation, TF32 disabled |
| Selection | Epoch and null threshold selected on complete DEV; thresholds -3 through 3 |

The frozen encoder is a matched-budget baseline, not an optimized probe. Role-blind inputs remove all role-specific IDs, masks, lengths, and position shifts; ontology capacity remains a decoding prior. Role-blind supervision can give conflicting targets for identical story inputs, so its weakness is an expected sanity check rather than a novel finding.

## Interventions and controls

For the same-story experiment, the story and event are fixed; only the asked role differs. Eligible pairs have distinct roles with one nonoverlapping gold answer each, compatible active role positions and masks, and a common visible window. We test both directions.

The role-query state after transformer block 2 was selected using DEV. Layer 0 means the embedding output; layer 6 is the last block. The late-layer curve does not establish that late layers lack role information: information may already have moved into other positions.

For cross-story experiments, the replacement story is selected deterministically from TRAIN, matching event type, role pair, slot capacity, and active positions while differing in source, text, and answer strings. Selection does not use model correctness. The primary comparison reverses the order of the two answer spans between stories; same-order pairs are diagnostic.

Controls include unmodified role A and B, self replacement, a same-role state from the same replacement story, and four random changes matched to the norm of the difference between role-A and role-B replacement states. The same-story context-position control has much smaller changes; it is not a fair test that query positions are uniquely important.

## Metrics and inference

- **Task F1:** exact event/role/span micro-F1, including all events and null roles; multiset intersection defines true positives. Predictions are reconciled with the official scorer.
- **Target-answer success:** fraction of eligible directed comparisons whose complete predicted span multiset equals the recipient's gold answer for role B.
- **Both-correct subset:** the unmodified model answers A and B correctly before intervention. Report its count and coverage; never use its success rate as full-task accuracy.
- **A retention:** same-role replacement retains the gold A answer.
- **Wrong-answer fidelity:** among nonempty, incorrect unmodified B outputs, the intervention produces exactly that same incorrect output. Empty errors are separate.
- **Repair:** among those nonempty B errors, the intervention instead produces the correct B output.

Confidence intervals cluster comparisons by original source URL. They are conditional on the measured trained models and fixed replacement-story bank; they do not establish variation over all possible training seeds or new donor banks. Existing TEST results are now observed and must not be treated as an untouched future selection set.
