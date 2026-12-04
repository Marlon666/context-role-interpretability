# Final experiments for the December 4 report

The task is to identify the exact text span that fills an event role in a news article. DistilBERT and BERT-Small each trained on RAMS under two conditions. Within each seed pair, the conditions used identical examples, batch order and 4,119 updates. They differed in the wording used to ask for each role.

| Evaluation | Result | Scope |
|---|---|---|
| DistilBERT on eight RAMS roles | 23.34 to 34.75 exact-span F1, a gain of **11.41 points** [8.95, 13.74] | 1,393 TEST queries, 378 sources, three paired seeds, two held-out prompt forms |
| BERT-Small on the same eight RAMS roles | Unseen-wording F1 rose from 18.59 to 28.21, a gain of **9.62 points** [7.42, 11.89]. Original-wording F1 changed by **−0.20 points** [−1.47, 1.06], meeting the prespecified retention threshold. | Six newly trained checkpoints, the same three paired seeds and 1,393 filtered TEST queries. The between-encoder difference in unseen-wording gains was −1.78 points [−4.03, 0.43]. |
| Both RAMS prompt forms correct, DistilBERT | On answer-bearing queries, joint correctness rose from 11.74% to 21.60%, a gain of **9.86 percentage points** [7.27, 12.51]. | 676 answer-bearing queries across eight roles. Each prompt must recover every annotated span with its correct multiplicity. The other 717 queries have empty annotations. |
| WikiEvents transfer without adaptation | After mixed-wording training, joint correctness under both prompts increased by **14.47 percentage points** [6.63, 22.97] for DistilBERT and **+12.27** [7.52, 17.12] for BERT-Small. | 182 answer-bearing event–role queries from 33 documents. Place accounted for 120 queries. Excluding place, both intervals included zero. |
| Role frequency | Without place, **+4.44** [2.22, 6.77]. With equal weight on each of eight roles, **+6.48** [4.38, 8.60] | Secondary analysis of the same frozen predictions |
| Original wording, DistilBERT | **−0.82** [−2.05, 0.42] F1 points | The lower bound missed the prespecified −2.00-point retention threshold |
| Recipient F1 by prompt format | Mixed training improved description F1 by **11.01** points for DistilBERT and **6.56** for BERT-Small. Direct questions lost **10.65** and **7.42** points, respectively. | Same 254 RAMS recipient questions in both formats, including questions with empty annotations. |
| Recipient omissions | The question-minus-description change in omission rate was **45.74 percentage points** greater under mixed training [38.48, 52.85] | 172 questions with an annotated recipient |
| Why the decoder omitted recipients | In the mixed models, moving from descriptions to direct questions shifted the mean best-span margin from +2.11 to −1.88 for DistilBERT and from +2.34 to −2.08 for BERT-Small. | On 172 answer-bearing recipient questions, zero separated the best span from an empty prediction. The exploratory margin check reproduced all 4,128 decisions across encoders, training regimes, prompts and seeds. |
| All-role DEV model controls | Mean selected exact-span F1 was **46.03** with the trainable encoder and role input, **22.36** with role information removed, and **1.30** with the encoder frozen. | Three matched seeds. The same DEV split was used to select the checkpoint and decoding threshold. |
| Six-role vocabulary test | Familiar-alias gain exceeded unseen-term gain by **7.51 F1 points** [4.22, 10.76] | 438 queries, 205 sources, two new instruction frames |
| Layer-2 donor sensitivity | Across two additional donors, exact target hits were **20.56–21.96%** across A/B model groups. The average matched-word advantage for patching over direct answering was **+1.15 percentage points** [−0.27, 2.69] across all three donor choices | 214 common transfer directions, 87 evaluated sources. The matched-word comparison uses 128 focal directions and separately trained A/B models |
| Six-block transfer profile | At block 3, transferring the target role raised exact target-hit rates by **18.02 percentage points** [12.68, 23.77] over matched random changes and **17.55 points** [11.74, 23.68] over same-role transfer. | 214 directions from 87 TEST sources, three donor articles per direction, six A/B checkpoints. Donors, prompts and checkpoints were held fixed across blocks. |
| Familiar role words across six blocks | At block 3, the matched-word advantage averaged 5.59 percentage points after transfer and 4.33 points under direct prompting. The paired difference was **+1.25 points** [−0.05, 2.70]. | 128 place/recipient directions from 75 RAMS sources, three donors per direction, six frozen A/B models. The interval includes zero. |
| Human-label continuation | **−0.76 F1 points** [−1.80, +0.25] compared with the same four updates using the original labels | 29 prompts from 11 high-agreement training articles. Evaluation uses the original RAMS test labels |

Intervals use paired resampling of source articles and condition on the fixed training runs and prompts. The two prespecified block-3 contrasts use 97.5% intervals to adjust for multiple comparisons. Other intervals shown are 95%. The RAMS TEST corpus had been inspected in earlier project stages. WikiEvents contributed no training examples and was evaluated with fixed RAMS prompts and checkpoints. The donor analysis reuses 19 article sources appearing in the planned 48-article human audit. Transferring role states can still redirect an answer after block 3 in these models. Where the familiar-wording advantage arises remains open.

## Reproduce the reported numbers

- [Role-frequency analysis and anonymous article counts](role_balance/README.md) runs on CPU using Python and NumPy. The independent checker resamples whole articles again and verifies the published contrasts.
- [Donor sensitivity protocol](donor-sensitivity/protocol.json), [results](donor-sensitivity/results.json) and [independent audit](donor-sensitivity/audit.json) give the A/B checkpoints' results on the same directions using three donor choices. The code package contains the runner, scoring code and input requirements.
- [Human review status and pilot](human-review-status.txt) reports the initial agreement, training ablations and outstanding human decisions, in aggregate. Both reviewers returned the 28-article training-set review. The project's five disputed articles await joint adjudication, and the two independent reviews of 48 test articles await return.
- Unpack the [code package](cs230-final-code.zip) to reproduce the reported comparisons from anonymous counts on CPU. From the package root, run the commands below with Python and NumPy.

  ```sh
  python research_final_validation/paired_answers/analyze.py
  python research_final_validation/paired_answers/verify.py
  python research_final_validation/errors/decoder_margin/inspect_decoder.py
  python research_final_validation/dev_controls/recompute.py
  python research_final_validation/mechanism/layer_profile_20261204/recompute.py
  python research_final_validation/encoder_replication_20261204/verify.py
  python research_final_validation/external_transfer_20261204/verify.py --encoder distilbert
  python research_final_validation/external_transfer_20261204/verify.py --encoder bert_small
  python research_final_validation/mechanism/cue_by_layer_20261204/verify.py
  ```

- The [December 4 English report for author review](cs230-final-report-working-draft.pdf) and its [editable Overleaf source](cs230-final-report-overleaf.zip) include the team’s interpretation, contributions and AI disclosure in the course template. Both authors approved the earlier, shorter contribution statement. Muzi Li supplied and confirmed the expanded account in Section 7 and confirmed his own tool use and verification. Yuanxin Ma’s review of the expanded wording, her individual tool and verification disclosures, and final author review remain pending.
