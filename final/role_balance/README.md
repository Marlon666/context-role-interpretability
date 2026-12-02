# How much does the result depend on the frequency of place questions?

Place accounts for 701 of the 1,393 evaluated questions. This secondary check changes the aggregation while holding the articles, trained models, decoding and prompts fixed. Each cell uses exact-match span F1 for two unseen prompt families and three paired seeds.

| Population or weighting | Questions | Standard F1 | Mixed F1 | Gain (article-paired 95% interval) |
|---|---:|---:|---:|---:|
| All eight roles, pooled | 1,393 | 23.34 | 34.75 | +11.41 [9.00, 13.82] |
| Seven roles, place excluded | 692 | 24.11 | 28.55 | +4.44 [2.22, 6.77] |
| Eight roles, equal weight per role | 1,393 | 25.55 | 32.04 | +6.48 [4.38, 8.60] |

Without place, paired gains were +0.46, +9.44 and +3.42 F1 points. Role-balanced gains were +7.14, +8.43 and +3.89. The effect survives both weighting choices on this evaluation set. Small roles are noisy (13 manufacturer questions), and fixed-seed article intervals do not quantify variation across future training runs. For the originally reported +11.41 estimate, retain its original [8.95, 13.74] interval. The interval above uses a new Monte Carlo seed. Exploratory per-role results in `results.json` have unadjusted intervals.

## Reproduction

With Python 3 and NumPy, from this directory:

~~~sh
python analyze.py
python verify.py
~~~

`cluster_counts.json.gz` provides anonymous per-article counts. Its axes are article, role, training group, seed, prompt, and count type (matched, predicted, gold). The role, training group, seed and prompt order is recorded in `protocol.json`. `questions` provides article-by-role question totals. Archive contents include no excerpts, URLs, gold spans or human decisions. The same 378 article clusters are resampled jointly for each comparison. The independent 5,000-draw check reproduced all three estimates; its largest interval endpoint difference was 0.12 F1 points after rounding.

To rebuild these sufficient statistics from the original 18 prediction files, use `python analyze.py --predictions PATH_TO_RESEARCH_MILESTONE_REPLICATION`. The builder checks question identity, gold spans, source membership, and exact-match counts across the six fixed models and three prompt families. This analysis reuses the historical TEST cohort and uses no human judgments.
