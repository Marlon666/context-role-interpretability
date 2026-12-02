"""Rescore persisted span lists without importing the experiment's analyzer."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BANKS = ("original", "additional_1", "additional_2")
ARMS = ("A", "B")
SEEDS = (17, 29, 43)


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(overlap_manifest=None):
    results = read(HERE / "results.json")
    case_lists = {bank: records(HERE / f"cases_{bank}.jsonl") for bank in BANKS}
    cases = case_lists["original"]
    original_index = {c["id"]: c for c in records(ROOT / "research_milestone_transfer/cases.jsonl")}
    donor_index = {d["id"]: d for d in records(ROOT / "research_rams_roles/cross_story_annotation_bank_train.jsonl")}
    recipient_index = {r["id"]: r for r in records(ROOT / "research_rams_roles/results/cross_story_confirmation/eligible_recipients.jsonl")}
    fit_rows = set(read(ROOT / "research_multiwording/split.json")["train_row_indices"])
    eligibility_checks = 0
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)) == results["coverage"]["included_directions"]
    for alternatives in zip(*(case_lists[b] for b in BANKS)):
        assert alternatives[0] == original_index[alternatives[0]["id"]]
        assert len({c["id"] for c in alternatives}) == 1
        assert len({c["donor_source"] for c in alternatives}) == 3
        assert all(c["source"] != c["donor_source"] for c in alternatives)
        for case in alternatives:
            donor = donor_index[case["donor_id"]]
            recipient = recipient_index[case["id"].rsplit("::", 1)[0]]
            assert set(donor["row_indices"]) <= fit_rows
            assert donor["event_type"] == recipient["event_type"] == case["event_type"]
            assert donor["roles"] == recipient["roles"]
            assert donor["capacity"] == recipient["capacity"] == case["capacity"]
            assert donor["role_positions"] == recipient["role_positions"]
            assert donor["order"] == -recipient["order"]
            assert set(donor["surfaces"]).isdisjoint(recipient["surfaces"])
            assert donor["text_digest"] != recipient["text_digest"]
            assert case["donor_a"] == donor["row_indices"][donor["roles"].index(case["role_a"])]
            assert case["donor_b"] == donor["row_indices"][donor["roles"].index(case["role_b"])]
            eligibility_checks += 1
    focal = {role: [c for c in cases if c["role_b"] == role] for role in ("recipient", "place")}
    arrays = defaultdict(dict)
    description = defaultdict(list)
    replay = 0
    for arm in ARMS:
        for seed in SEEDS:
            folder = HERE / "predictions" / f"{arm}_s{seed}"
            stamp = read(folder / "completion.json")
            assert stamp["lock_sha256"] == sha(HERE / "lock.json")
            assert all(sha(folder / file) == digest for file, digest in stamp["outputs"].items())
            for bank in BANKS:
                rows = records(folder / f"{bank}_description.jsonl")
                assert [r["id"] for r in rows] == ids
                values = []
                for row, case in zip(rows, cases):
                    gold = [case["gold_b"]]
                    values.append([row["cross_B"] == gold, row["same_A"] == gold,
                                   np.mean([row[f"random_{s}"] == gold for s in (103, 211, 307, 401)]),
                                   row["natural_B"] == gold])
                description[arm, bank].append(np.array(values, dtype=float))
                for role, cohort in focal.items():
                    for cue in ARMS:
                        label = f"{role}_{cue}"
                        rows = records(folder / f"{bank}_{label}.jsonl")
                        assert [r["id"] for r in rows] == [c["id"] for c in cohort]
                        arrays[arm, seed, bank, role][cue] = np.array(
                            [[r["cross_B"] == [c["gold_b"]], r["natural_B"] == [c["gold_b"]]]
                             for r, c in zip(rows, cohort)], dtype=float)
                if bank == "original":
                    for label in ("description", "recipient_A", "recipient_B", "place_A", "place_B"):
                        current = records(folder / f"original_{label}.jsonl")
                        old_path = HERE.parent / "predictions" / f"{arm}_s{seed}" / f"{label}.jsonl"
                        old = {r["id"]: r for r in records(old_path)}
                        assert all(row == old[row["id"]] for row in current)
                        replay += len(current) * 8
    description_keys = ("cross_B_hits_B", "same_A_hits_B", "random_hits_B", "natural_B_correct")
    verified_points = 0
    for arm in ARMS:
        for bank in BANKS:
            mean = np.mean(description[arm, bank], axis=(0, 1))
            for key, value in zip(description_keys, mean):
                assert abs(value - results["description"][bank][arm][key]["value"]) < 1e-12
                verified_points += 1
    urls = sorted({c["source"] for cohort in focal.values() for c in cohort})
    url_index = {url: i for i, url in enumerate(urls)}
    counts = np.zeros((len(urls), 2))
    totals = {bank: np.zeros((len(urls), 2, 3)) for bank in BANKS}
    seed_results = {}
    for ri, (role, cohort) in enumerate(focal.items()):
        for c in cohort:
            counts[url_index[c["source"]], ri] += 1
        for bank in BANKS:
            for seed in SEEDS:
                signed = sum((1 if arm == cue else -1) * arrays[arm, seed, bank, role][cue]
                             for arm in ARMS for cue in ARMS) / 2
                seed_results[bank, seed, role] = signed.mean(axis=0)
                for c, values in zip(cohort, signed):
                    totals[bank][url_index[c["source"]], ri] += np.array([*values, values[0] - values[1]]) / len(SEEDS)
    totals["three_donor_mean"] = np.mean([totals[b] for b in BANKS], axis=0)
    samples = np.random.default_rng(20261202).integers(0, len(urls), (10000, len(urls)))
    denominators = counts[samples].sum(axis=1)
    assert (denominators > 0).all()
    independent = {}
    metrics = ("cross_B_hits_B", "natural_B_correct", "patch_minus_direct_advantage")
    for bank, total in totals.items():
        point = (total.sum(axis=0) / counts.sum(axis=0)[:, None]).mean(axis=0)
        draws = (total[samples].sum(axis=1) / denominators[:, :, None]).mean(axis=1)
        intervals = np.quantile(draws, [.025, .975], axis=0).T
        independent[bank] = {}
        for metric, value, interval in zip(metrics, point, intervals):
            assert abs(value - results["two_token_cue_advantage"][bank][metric]["value"]) < 1e-12
            verified_points += 1
            independent[bank][metric] = dict(value=float(value), ci95=interval.tolist())
    per_seed = {bank: {str(seed): float(np.mean([seed_results[bank, seed, role][0] - seed_results[bank, seed, role][1]
                                              for role in focal])) for seed in SEEDS} for bank in BANKS}
    audit = dict(status="PASS", independently_verified_points=verified_points, old_output_conditions_replayed=replay,
                 independently_checked_directed_donors=eligibility_checks,
                 independent_10000_source_bootstrap=independent, per_seed_excess=per_seed,
                 results_sha256=sha(HERE / "results.json"),
                 verifier_sha256=sha(Path(__file__)))
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    print({k: audit[k] for k in ("status", "independently_verified_points", "old_output_conditions_replayed")})
    if overlap_manifest is not None:
        # This optional identity-only read occurs after all model outcomes are verified.
        human_path = Path(overlap_manifest)
        human = read(human_path)
        heldout_queries = {r["queryId"] for r in human["items"]}
        heldout_docs = {r["docKey"] for r in human["items"]}
        heldout_sources = {r["normalizedSource"] for r in human["items"]}
        overlap = {}
        old_cases = records(ROOT / "research_milestone_transfer/cases.jsonl")
        for label, cohort in (("prior_252", old_cases), ("locked_214", cases)):
            docs = {c["id"].split("::")[0].removeprefix("test:") for c in cohort}
            target_queries = {c["id"].split("::")[0].removeprefix("test:") + "::role=" + c["role_b"] for c in cohort}
            sources = {c["source"] for c in cohort}
            overlap[label] = dict(shared_doc_keys=len(docs & heldout_docs), shared_article_urls=len(sources & heldout_sources),
                                  shared_target_queries=len(target_queries & heldout_queries),
                                  directions_from_shared_urls=sum(c["source"] in heldout_sources for c in cohort))
        metadata = dict(identity_only_post_run_overlap_with_48=overlap, input_sha256=sha(human_path),
                        experiment_lock_sha256=sha(HERE / "lock.json"), results_sha256=sha(HERE / "results.json"),
                        use="Post-run disclosure only. No human answers used and no model results reselected.")
        (HERE / "overlap.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
        print(overlap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlap-manifest", type=Path, help="Optional local 48-item coordinator metadata, for aggregate overlap disclosure only.")
    main(parser.parse_args().overlap_manifest)
