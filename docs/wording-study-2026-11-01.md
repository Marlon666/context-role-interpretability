# Role wording and state restoration in RAMS

The November 1, 2026 exploratory experiment evaluated the three previously trained DistilBERT models on RAMS development stories. The Chinese report was written on November 1 and archived on GitHub on November 7. [Six-page review report](../reports/cs230-role-wording-progress-2026-11-01.pdf)

Each of eight canonical role labels was replaced by a single-token alternative at the same position, preserving the full attention mask. The 1,605 queries cover 399 news sources and 830 annotated spans, including questions with no answer. The wording inventory was fixed before inference and awaits independent human equivalence review.

| Condition on the same questions | Three-seed mean exact span and role F1, 0-100 |
| --- | ---: |
| Canonical role label | 45.29 |
| Alternative role label | 31.22 |
| Alternative input with its canonical role state restored after block 2 | 45.44 |
| Alternative input with a norm-matched random change at that site | 31.01 |

The paired loss from changing the word was 14.07 points (95% source-bootstrap interval 11.47 to 16.84). Excluding the two prespecified alternatives with broader or narrower senses still gave a 14.31-point loss. The largest observed drop was for recipient to receiver, from 44.86 to 7.94. Place to location went from 48.09 to 46.65. Intervals condition on the three fixed models, the wording inventory and the fixed donor bank.

Across 392 eligible directed cross-story comparisons from 113 sources, alias-B patches hit the target answer on 21.9-30.1% of cases, versus 37.5-43.9% for canonical-B patches. Same-role alias patches hit B on 0.3-0.8%, and the four matched random controls averaged 1.2-1.8%. Under canonical wording, both original questions were correct in 54-74 directions per seed. On that subset, switching with the alias reached 57.6-62.2%. The prespecified preservation and conditional-support criteria failed. [Full results by seed, role and denominator](../archive/workspace/research_role_wording/results/summary.json)

After the observed loss, a separate same-story layer sweep was fixed. Replacing the alias's role state with the known canonical role state after block 2 gained 14.22 F1 points (95% interval 11.64 to 16.96). Replacing all other positions at that layer gave 31.45 F1. After block 4 the corresponding scores were 35.81 and 41.86. This intervention measures sufficiency for restoring performance under the tested wording change. Its inputs include the correct canonical wording and its result is conditional on that reference. [Layer sweep and paired intervals](../archive/workspace/research_role_wording/restoration/summary.json)

## Evidence and replay

The [source archive](../archive/workspace/research_role_wording) contains five original scientific scripts, the two protocols, and the two result and verification pairs. The [publication manifest](../manifests/role-wording-2026-11-01.json) records their original SHA-256 digests and the three checkpoint digests. The verifiers redecoded 14,445 natural prediction sets, 14,112 cross-story sets and 57,780 restoration sets using a separately implemented span scorer. All 4,815 canonical predictions agreed with the historical selected-model outputs. The same AI performed these checks. [Wording verification](../archive/workspace/research_role_wording/results/verification.json) and [restoration verification](../archive/workspace/research_role_wording/restoration/verification.json)

For a new local replay, copy the five scripts and two protocols into a fresh sibling of the complete historical `research_rams_roles` directory. The original prepared RAMS arrays, model weights, tokenizer, selected-checkpoint manifest, archived candidates and cross-story pairs are required. The historical model paths must resolve in that workspace. Run the following from the fresh directory using Python 3.12, PyTorch 2.8.0+cu128 and Transformers 4.57.1 with a CUDA GPU. The preparation commands create new locks and output paths. The repository archive provides code and aggregate evidence. The large replay inputs are held on the research machine.

```sh
python run_wording.py --prepare --run
python analyze_wording.py
python verify_wording.py
python run_restoration.py --prepare --run
python analyze_restoration.py
```

## Planned comparison

Train canonical-only and multi-wording arms from the same pretrained initialization for each seed, using identical stories and optimizer steps. Have two readers check forms against the event definition, then hold out a whole wording family and separate news sources before training. The proposed primary comparison is eight-role exact F1 on held-out wording. The roadmap proposes a gain of at least 3 points with a paired lower confidence bound above zero, and a canonical-F1 difference with lower bound above -2 points. If natural competence and case coverage support it, repeat the fixed block-2 intervention to test whether cross-story transfer also changes. [Study roadmap](roadmap-and-collaboration.md)
