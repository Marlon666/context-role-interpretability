"""Recompute article-paired F1 from aggregate counts, or rebuild counts from raw predictions."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
ROLES, ARMS, SEEDS, FRAMES = (PLAN[key] for key in ("roles", "arms", "seeds", "frames"))


def extract(directory):
    # The public archive contains only sufficient statistics per anonymous article and role.
    by_article = defaultdict(lambda: np.zeros((8, 2, 3, 3, 3), dtype=np.int32))
    article_questions = defaultdict(lambda: np.zeros(8, dtype=np.int32))
    reference = {}
    for ai, arm in enumerate(ARMS):
        for si, seed in enumerate(SEEDS):
            for fi, frame in enumerate(FRAMES):
                seen = set()
                path = directory / f"{arm}_s{seed}" / f"{frame}.jsonl"
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    qid, source = row["id"], row["source"]
                    role = ROLES.index(row["role"])
                    pred = Counter(map(tuple, row["pred"]))
                    gold = Counter(map(tuple, row["gold"]))
                    fingerprint = (source, role, sorted(gold.items()))
                    if qid in seen:
                        raise ValueError(f"Duplicate question in {path.name}")
                    seen.add(qid)
                    if (ai, si, fi) == (0, 0, 0):
                        reference[qid] = fingerprint
                        article_questions[source][role] += 1
                    elif reference.get(qid) != fingerprint:
                        raise ValueError(f"Unpaired question or different gold in {path.name}")
                    counts = [sum((pred & gold).values()), sum(pred.values()), sum(gold.values())]
                    if counts != [row["correct"], row["predicted"], row["gold_count"]]:
                        raise ValueError(f"Stored counts disagree with spans in {path.name}")
                    by_article[source][role, ai, si, fi] += counts
                if seen != reference.keys():
                    raise ValueError(f"Different question set in {path}")
    sources = sorted(by_article)
    return np.stack([by_article[s] for s in sources]), np.stack([article_questions[s] for s in sources])


def f1(counts):
    numerator = 200.0 * counts[..., 0]
    denominator = counts[..., 1] + counts[..., 2]
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def measures(totals):
    # Output axes: draw, population, arm, seed, frame.
    individual = f1(totals)
    return np.concatenate([f1(totals.sum(axis=1, keepdims=True)),
                           f1(totals[:, 1:].sum(axis=1, keepdims=True)),
                           individual.mean(axis=1, keepdims=True), individual], axis=1)


def calculate(counts, questions):
    if counts.shape != (378, 8, 2, 3, 3, 3) or questions.shape != (378, 8) or questions.sum() != 1393:
        raise ValueError("Unexpected input cohort or axes")
    if np.any(counts < 0) or np.any(counts[..., 0] > np.minimum(counts[..., 1], counts[..., 2])):
        raise ValueError("Invalid span counts")
    if not np.all(counts[..., 2] == counts[:, :, :1, :1, :1, 2]):
        raise ValueError("The reference gold counts must be identical in each paired run")
    point = measures(counts.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    probabilities = np.full(len(counts), 1 / len(counts))
    unseen_samples, original_samples = [], []
    flat = counts.reshape(len(counts), -1).astype(float)
    for _ in range(100):
        weights = rng.multinomial(len(counts), probabilities, size=50)
        values = measures((weights @ flat).reshape((50,) + counts.shape[1:]))
        gap = values[:, :, 1] - values[:, :, 0]
        unseen_samples.extend(gap[..., :2].mean(axis=(-1, -2)))
        original_samples.extend(gap[..., 2].mean(axis=-1))
    names = ["all_pooled", "without_place", "equal_role_weight"] + ROLES
    sizes = [questions.sum(), questions[:, 1:].sum(), questions.sum(), *questions.sum(axis=0)]
    results = {}
    for idx, (name, size) in enumerate(zip(names, sizes)):
        item = {"questions": int(size)}
        for label, scores, draws in [
            ("unseen", point[idx, :, :, :2].mean(axis=-1), unseen_samples),
            ("original", point[idx, :, :, 2], original_samples),
        ]:
            means = scores.mean(axis=1)
            item[label] = {"standard_f1": means[0], "mixed_f1": means[1],
                           "gain_f1_points": means[1] - means[0],
                           "paired_article_ci95": np.quantile(np.asarray(draws)[:, idx], [.025, .975]).tolist(),
                           "paired_seed_gains": (scores[1] - scores[0]).tolist()}
        results[name] = item
    return {"article_clusters": len(counts), "queries": int(questions.sum()),
            "draws": len(unseen_samples), "populations": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Directory of frozen prediction files to rebuild sufficient statistics")
    parser.add_argument("--counts", type=Path, default=HERE / "cluster_counts.json.gz")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    if args.predictions:
        counts, questions = extract(args.predictions)
        archive = json.dumps({"counts": counts.tolist(), "questions": questions.tolist()}, separators=(",", ":"))
        args.counts.write_bytes(gzip.compress(archive.encode("utf-8"), mtime=0))
    else:
        values = json.loads(gzip.decompress(args.counts.read_bytes()))
        counts, questions = (np.asarray(values[key], dtype=np.int32) for key in ("counts", "questions"))
    results = calculate(counts, questions)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name in ("all_pooled", "without_place", "equal_role_weight"):
        item = results["populations"][name]["unseen"]
        print(f"{name}: {item['gain_f1_points']:+.2f} {np.round(item['paired_article_ci95'], 2)}")


if __name__ == "__main__":
    main()
