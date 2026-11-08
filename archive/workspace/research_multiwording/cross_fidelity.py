"""Paired decomposition of held-out wording cross-story success on all eligible cases.

Planned after the pair lock and before evaluation of the trained models. The
success-rate difference and exact agreement address distinct questions. Both
are conditional on the fixed recipient/donor pairing and three checkpoints.
"""

import numpy as np

from cross_multi import ARMS, HERE, OUT, bootstrap_design, estimate, read_json, read_records, sha256, write_json


def main():
    main_summary = OUT / "summary.json"
    verification = read_json(OUT / "verification.json")
    assert verification["status"] == "PASS" and verification["summary_sha256"] == sha256(main_summary)
    cases = read_records(OUT / "cases.jsonl")
    groups = [p["source"] for p in cases]
    seeds = read_json(HERE / "protocol.json")["training"]["seeds"]
    design = bootstrap_design(groups)
    vectors = {}
    expected = [p["id"] for p in cases]
    for arm in ARMS:
        vectors[arm] = {}
        for seed in seeds:
            records = read_records(OUT / f"{arm}_s{seed}" / "predictions.jsonl")
            assert [p["id"] for p in records] == expected
            direct = [p["description"]["natural_B"] for p in records]
            switched = [p["description"]["cross_B"] for p in records]
            direct_hit = np.array([spans == [p["gold_b"]] for spans, p in zip(direct, cases)], dtype=float)
            switch_hit = np.array([spans == [p["gold_b"]] for spans, p in zip(switched, cases)], dtype=float)
            agreement = np.array([a == b for a, b in zip(direct, switched)], dtype=float)
            vectors[arm][seed] = {
                "direct_natural_B": direct_hit,
                "cross_B_hits_B": switch_hit,
                "cross_minus_direct": switch_hit - direct_hit,
                "exact_output_agreement": agreement,
                "only_direct_correct": direct_hit * (1-switch_hit),
                "only_cross_correct": switch_hit * (1-direct_hit),
            }
            assert np.array_equal(
                vectors[arm][seed]["cross_minus_direct"],
                vectors[arm][seed]["only_cross_correct"] - vectors[arm][seed]["only_direct_correct"],
            )
    metrics = tuple(vectors["mixed"][seeds[0]].keys())
    summary = {"scope":"all eligible directions, within held-out description family", "cases":len(cases), "sources":len(set(groups)), "bootstrap":"5000 paired recipient-news-source resamples, averaged over three fixed models, conditional on the fixed donor bank", "source_result_sha256":sha256(main_summary), "arms":{}, "mixed_minus_canonical_training":{}}
    for arm in ARMS:
        summary["arms"][arm] = {}
        for metric in metrics:
            rows = np.stack([vectors[arm][seed][metric] for seed in seeds])
            summary["arms"][arm][metric] = {"three_fixed_seed_mean":estimate(rows.mean(axis=0),design), "per_seed":{str(seed):estimate(rows[j],design) for j,seed in enumerate(seeds)}}
    for metric in metrics:
        paired = np.stack([vectors["mixed"][seed][metric] - vectors["canonical"][seed][metric] for seed in seeds])
        summary["mixed_minus_canonical_training"][metric] = {"three_fixed_seed_mean":estimate(paired.mean(axis=0),design), "per_seed":{str(seed):estimate(paired[j],design) for j,seed in enumerate(seeds)}}
    changes = summary["mixed_minus_canonical_training"]
    cross_change = changes["cross_B_hits_B"]["three_fixed_seed_mean"]["value"]
    direct_change = changes["direct_natural_B"]["three_fixed_seed_mean"]["value"]
    excess_change = changes["cross_minus_direct"]["three_fixed_seed_mean"]["value"]
    assert np.isclose(cross_change, direct_change + excess_change)
    write_json(OUT / "fidelity.json", summary)
    for key in ("cross_B_hits_B","direct_natural_B","cross_minus_direct","exact_output_agreement"):
        print(key,changes[key]["three_fixed_seed_mean"])


if __name__ == "__main__":
    main()
