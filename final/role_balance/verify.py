"""Independently check score aggregation, pairing and interval stability from the released counts."""
import gzip
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
data = json.loads(gzip.decompress((HERE / "cluster_counts.json.gz").read_bytes()))
counts = np.asarray(data["counts"], dtype=np.int32)
queries = np.asarray(data["questions"], dtype=np.int32)
report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["populations"]
assert (queries.sum(), queries[:, 0].sum(), len(queries)) == (1393, 701, 378)


def gains(count):
    # One seed-pair difference at a time. The two novel prompt forms carry equal weight.
    hit, prediction, gold = count[..., 0], count[..., 1], count[..., 2]
    denom = prediction + gold
    score = np.divide(200.0 * hit, denom, out=np.zeros_like(hit, dtype=float), where=denom > 0)
    return (score[..., 1, :, :2] - score[..., 0, :, :2]).mean(axis=(-2, -1))


def evaluate(totals):
    return np.stack((gains(totals.sum(axis=-5)), gains(totals[..., 1:, :, :, :, :].sum(axis=-5)),
                     gains(totals).mean(axis=-1)), axis=-1)


names = ["all_pooled", "without_place", "equal_role_weight"]
point = evaluate(counts.sum(axis=0))
np.testing.assert_allclose(point, [report[n]["unseen"]["gain_f1_points"] for n in names], atol=1e-10)
assert round(float(point[0]), 2) == 11.41
expected_ci = np.array([report[n]["unseen"]["paired_article_ci95"] for n in names])
rng = np.random.default_rng(490231)
replicates = []
for _ in range(100):
    # Direct article-index resampling independent of the primary multinomial implementation.
    selected = rng.integers(len(counts), size=(50, len(counts)))
    weights = np.array([np.bincount(row, minlength=len(counts)) for row in selected])
    totals = (weights @ counts.reshape(len(counts), -1)).reshape((50,) + counts.shape[1:])
    replicates.extend(evaluate(totals))
ci = np.quantile(replicates, [.025, .975], axis=0).T
print("Secondary interval check (independent random draws, in F1 points):")
for name, target, interval in zip(names, expected_ci, ci):
    print(f"  {name}: {interval.round(2).tolist()} (max endpoint difference {max(abs(interval - target)):.3f})")
# Tolerance addresses Monte Carlo sampling only and is expressed in F1 points.
np.testing.assert_allclose(ci, expected_ci, rtol=0, atol=0.35)
