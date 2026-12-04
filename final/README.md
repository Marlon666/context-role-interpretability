# Final experiments for the December 4 report

The task is to identify the exact text span that fills an event role in a news article. Two DistilBERT training conditions saw the same examples and received the same number of parameter updates. They differed in the wording used to ask for each role.

| Evaluation | Result | Scope |
|---|---|---|
| Eight-role replication | 23.34 to 34.75 exact-span F1, a gain of **11.41 points** [8.95, 13.74] | 1,393 TEST queries, 378 sources, three paired seeds, two held-out prompt forms |
| Role frequency | Without place, **+4.44** [2.22, 6.77]. With equal weight on each of eight roles, **+6.48** [4.38, 8.60] | Secondary analysis of the same frozen predictions |
| Original wording | **−0.82** [−2.05, 0.42] F1 points | The lower bound missed the prespecified −2.00-point retention threshold |
| Recipient omissions | The question-minus-description change in omission rate was **45.74 percentage points** greater under mixed training [38.48, 52.85] | 172 questions with an annotated recipient |
| Six-role vocabulary test | Familiar-alias gain exceeded unseen-term gain by **7.51 F1 points** [4.22, 10.76] | 438 queries, 205 sources, two new instruction frames |
| Layer-2 donor sensitivity | Across two additional donors, exact target hits were **20.56–21.96%** across A/B model groups. The average matched-word advantage for patching over direct answering was **+1.15 percentage points** [−0.27, 2.69] across all three donor choices | 214 common transfer directions, 87 evaluated sources. The matched-word comparison uses 128 focal directions and separately trained A/B models |
| Human-label continuation | **−0.76 F1 points** [−1.80, +0.25] compared with the same four updates using the original labels | 29 prompts from 11 high-agreement training articles. Evaluation uses the original RAMS test labels |

All intervals in this table are article-paired 95% intervals conditioning on the fixed training runs and prompts. The TEST corpus had been inspected in earlier project stages. The donor analysis reuses 19 article sources appearing in the planned 48-article human audit.

## Reproduce the reported numbers

- [Role-frequency analysis and anonymous article counts](role_balance/README.md) runs on CPU using Python and NumPy. The independent checker resamples whole articles again and verifies the published contrasts.
- [Donor sensitivity protocol](donor-sensitivity/protocol.json), [results](donor-sensitivity/results.json) and [independent audit](donor-sensitivity/audit.json) give the A/B checkpoints' results on the same directions using three donor choices. The code package contains the runner, scoring code and input requirements.
- [Human review status and pilot](human-review-status.txt) reports the initial agreement, training ablations and outstanding human decisions, in aggregate. Both reviewers returned the 28-article training-set review. The project's five disputed articles await joint adjudication, and the two independent reviews of 48 test articles await return.
- [Code package](cs230-final-code.zip) contains the analysis and training sources, CPU checks and reproduction instructions. Read its root README before running GPU experiments.
- The [December 4 English report for author review](cs230-final-report-working-draft.pdf) and its [editable Overleaf source](cs230-final-report-overleaf.zip) include the team’s interpretation, contributions and AI disclosure in the course template. Before submission, the authors still need to confirm whether they used any additional AI tools and which parts of the work they personally verified.
