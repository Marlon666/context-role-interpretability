# Additional-donor sensitivity, December 1, 2026

The role-state intervention remains selective across two additional donor articles. The small excess of the trained-word advantage under intervention has an interval spanning zero on this common cohort. This follow-up supplies within-corpus sensitivity evidence for the final report.

We locked annotation-based donor selection before new inference. Of the previous 252 directed trials, 214 trials from 87 scored article URLs had two eligible donor URLs beyond the original donor. The same 214 trials receive all three donors. The new donors match the event type, roles and capacity, have opposite answer order, different text, and disjoint answer strings. A fixed SHA256 ordering chooses them from the existing fitting bank. Six frozen A/B checkpoints and the block-2 intervention are reused. A was trained on recipient/location and B on receiver/site.

For the original five-token descriptions, the original-donor target hit rates on this subset were 21.50% [16.37, 27.00] for A and 20.25% [15.15, 25.65] for B. The two added donors give the following results. Brackets are paired source-bootstrap 95% intervals. Control differences are percentage points.

| Additional donor | Model | Target hit rate, % | Minus same-role control | Minus random control |
|---|---|---|---|---|
| 1 | A | 21.96 [16.52, 27.83] | +20.40 [14.10, 26.70] | +20.02 [14.24, 26.01] |
| 1 | B | 21.50 [16.34, 26.90] | +19.78 [13.58, 25.73] | +20.40 [14.53, 26.25] |
| 2 | A | 21.34 [15.95, 27.16] | +20.09 [14.10, 26.22] | +19.35 [13.56, 25.37] |
| 2 | B | 20.56 [15.28, 26.08] | +18.85 [12.58, 25.00] | +19.39 [13.41, 25.37] |

The secondary two-token cue analysis covers 128 directions, 47 for recipient and 81 for place. The matched-word advantage averages each identical-word model contrast, then the fixed seeds and the two roles equally. Direct questioning gives +4.33 points [-0.50, 8.70] for every donor bank.

| Donor bank | Matched-word advantage under patching | Patching advantage minus direct-question advantage |
|---|---|---|
| Original | +6.10 [2.33, 9.62] | +1.77 [-0.18, 4.06] |
| Additional 1 | +5.56 [1.28, 9.57] | +1.22 [-0.42, 3.05] |
| Additional 2 | +4.79 [-0.27, 9.49] | +0.46 [-1.05, 1.96] |
| Mean of all three | +5.48 [1.15, 9.47] | +1.15 [-0.27, 2.69] |

The earlier 153-direction estimate was +1.97 points [0.28, 3.89]. Restricting to this common donor-eligible subset already gives an original-donor interval spanning zero. Cohort restriction and donor choice both matter when interpreting the earlier estimate. The results support a causal influence of role-prefix states on answer selection. Localizing training benefits to block 2 remains unresolved.

All intervals use 5,000 paired resamples of scored article URLs. The three-donor mean averages within each direction before resampling. Uncertainty conditions on these cues, seeds, fitting donors and reused RAMS corpus. The additional donors were seen during model training. The original-donor rerun reproduced 22,560 stored output conditions exactly. All 67,680 new output conditions passed two span decoders and the hook checks. A separate implementation checked 642 directed donor choices and 36 point estimates, and repeated the cue intervals using 10,000 independently sampled URL resamples. See `results.json` and `audit.json`.

## Relationship to the 48-item review

The mechanism experiment uses historical RAMS TEST material. After inference and verification, an identity-only check found 12 shared event IDs, 19 shared article URLs and 12 shared target queries with the 48-item review. There are 46 mechanism directions from those shared URLs. The previous full 252-direction cohort shares 16 events, 22 URLs and 16 target queries, with 64 directions from shared URLs. Selection and scoring used no human review answers or review-cohort identities. `overlap.json` contains only aggregate overlap counts and provenance hashes. These mechanism results have physical corpus overlap with the human-review cohort.

## Reproduction and dependencies

From the existing project root, using the project's Python research environment, run these commands. The measured environment used Python 3.12, PyTorch 2.8.0+cu128, Transformers 4.57.1 and a local RTX 5090. Inference uses FP32 with dropout and TF32 disabled. Completed runs validate their hashes and reuse saved outputs.

```powershell
python -B research_final_validation/mechanism/donor_sensitivity_20261201/run.py prepare run summarize
python -B research_final_validation/mechanism/donor_sensitivity_20261201/verify.py
```

The scripts reuse the surrounding project's modules and directory layout. Required local assets are the archived RAMS TRAIN/TEST encoded arrays and query/row records, fitting split, donor annotation bank, previous locked transfer case list, six November 10 A/B checkpoints, their training completion records, configured pretrained DistilBERT snapshot, and November 11 mechanism predictions. `lock.json` lists the exact relative input paths and expected hashes. `run.py` imports `../run.py`, and the summary reuses `../analyze.py`. The independent verifier reads span records and annotations directly. A fresh reproduction must first reconstruct those earlier project assets and then run in an empty copy of this follow-up's output directory. Core model inference and verification require no human-review files.

The optional aggregate overlap check additionally needs local coordinator metadata containing item IDs, query IDs, event IDs and canonical source URLs. It runs after all model checks. Human answers are unused.

```powershell
python -B research_final_validation/mechanism/donor_sensitivity_20261201/verify.py --overlap-manifest research_final_validation/wording_review/heldout48/coordinator.local.json
```

## Submission files

The public submission can include `run.py`, `verify.py`, `protocol.json`, `README.md`, `results.json`, `audit.json`, `overlap.json` and `lock.json`. The lock contains relative paths, checksums, aggregate counts and the original public wording token IDs. These files contain no news passages, human answers, or individual identifiers from the 48-item review. The `cases_*.jsonl` and `predictions/` files are local reproduction inputs/outputs containing event-level IDs, source URLs or gold/predicted offsets. Keep them with the local research assets. Weights, RAMS source/caches and the 48-item coordinator key are separate dependencies. The documented aggregate overlap check can be reproduced by a coordinator who has that local key.
