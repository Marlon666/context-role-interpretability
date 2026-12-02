"""Annotation-selected additional-donor sensitivity of the frozen block-2 assay."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent
spec = importlib.util.spec_from_file_location("previous_mechanism", PREVIOUS / "run.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
cross = previous.cross
from cross_story_coverage import key as matching_key
from audit_multi import source_key

JSON, RECORDS, SHA = cross.read_json, cross.read_records, cross.sha256
BANKS = ("original", "additional_1", "additional_2")
SEEDS, ARMS, FOCAL = previous.SEEDS, previous.ARMS, previous.FOCAL


def prepare():
    original = RECORDS(previous.CASE_FILE)
    recipients = {r["id"]: r for r in RECORDS(previous.RAMS / "results/cross_story_confirmation/eligible_recipients.jsonl")}
    fit = set(JSON(previous.MULTI / "split.json")["train_row_indices"])
    donor_file = previous.RAMS / "cross_story_annotation_bank_train.jsonl"
    donor_index = defaultdict(list)
    for donor in RECORDS(donor_file):
        if set(donor["row_indices"]) <= fit:
            donor_index[matching_key(donor)].append(donor)
    selected = {bank: [] for bank in BANKS}
    counts = Counter()
    for case in original:
        recipient_id = case["id"].rsplit("::", 1)[0]
        recipient = recipients[recipient_id]
        pool = [d for d in donor_index[matching_key(recipient)]
                if source_key(d["source_url"]) not in (case["source"], case["donor_source"])
                and d["text_digest"] != recipient["text_digest"]
                and set(d["surfaces"]).isdisjoint(recipient["surfaces"])
                and d["order"] == -recipient["order"]]
        def rank(donor):
            value = "additional-donors-20261201|" + recipient_id + "|" + donor["id"]
            return hashlib.sha256(value.encode()).hexdigest(), donor["id"]
        alternatives, sources = [], set()
        for donor in sorted(pool, key=rank):
            source = source_key(donor["source_url"])
            if source not in sources:
                alternatives.append(donor)
                sources.add(source)
        counts[str(min(len(alternatives), 3))] += 1
        if len(alternatives) < 2:
            continue
        selected["original"].append(case)
        for bank, donor in zip(BANKS[1:], alternatives[:2]):
            a, b = donor["roles"].index(case["role_a"]), donor["roles"].index(case["role_b"])
            selected[bank].append(dict(case, donor_id=donor["id"], donor_source=source_key(donor["source_url"]),
                                       donor_a=donor["row_indices"][a], donor_b=donor["row_indices"][b]))
    assert len(selected["original"]) > 0
    prior_lock = JSON(PREVIOUS / "lock.json")
    inputs = dict(prior_lock["files"])
    inputs.update({p.relative_to(ROOT).as_posix(): SHA(p) for p in [
        Path(__file__), HERE / "protocol.json", PREVIOUS / "lock.json", donor_file]})
    for file, digest in inputs.items():
        assert SHA(ROOT / file) == digest, file
    for bank in BANKS:
        path = HERE / f"cases_{bank}.jsonl"
        if path.exists():
            assert RECORDS(path) == selected[bank]
        else:
            cross.write_records(path, selected[bank])
        assert [c["id"] for c in selected[bank]] == [c["id"] for c in selected["original"]]
    sources = {c["source"] for c in selected["original"]}
    assert all(sources.isdisjoint(c["donor_source"] for c in selected[bank]) for bank in BANKS)
    coverage = dict(original_directions=len(original), included_directions=len(selected["original"]),
                    included_sources=len(sources), additional_article_availability=dict(counts),
                    target_roles=dict(Counter(c["role_b"] for c in selected["original"])),
                    donor_sources={bank: len({c["donor_source"] for c in selected[bank]}) for bank in BANKS})
    lock = dict(inputs=inputs, checkpoints=prior_lock["checkpoints"], coverage=coverage,
                case_files={bank: SHA(HERE / f"cases_{bank}.jsonl") for bank in BANKS},
                description_tokens=JSON(previous.PREVIOUS / "lock.json")["tokens"])
    path = HERE / "lock.json"
    if path.exists():
        assert JSON(path) == lock
    else:
        cross.write_json(path, lock)
    print(coverage, flush=True)


def run():
    import torch
    from safetensors.torch import load_file
    from training_runner import SpanModel, state_hash
    from causal_runner import decoded
    from verify_wording import decode as independent_decode

    lock = JSON(HERE / "lock.json")
    assert all(SHA(ROOT / path) == digest for path, digest in lock["inputs"].items())
    assert all(SHA(HERE / f"cases_{bank}.jsonl") == digest for bank, digest in lock["case_files"].items())
    lock_hash = SHA(HERE / "lock.json")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    test = previous.transfer.load_inputs(previous.transfer.DIRECTORY, "test")
    train = previous.transfer.load_inputs(previous.RAMS / "data", "train")
    shift = len(test["rows"])
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            out = HERE / "predictions" / name
            completion = out / "completion.json"
            if completion.exists():
                saved = JSON(completion)
                assert saved["lock_sha256"] == lock_hash
                assert all(SHA(out / p) == h for p, h in saved["outputs"].items())
                continue
            cp = previous.EXPOSURE / "checkpoints" / f"{name}.safetensors"
            assert SHA(cp) == lock["checkpoints"][name]
            model = SpanModel(JSON(previous.RAMS / "protocol.json")["models"]["pretrained_path"])
            model.load_state_dict(load_file(str(cp)))
            model.cuda().eval()
            checks, outputs, decodes, replay = Counter(), {}, 0, 0
            with torch.inference_mode():
                for bank in BANKS:
                    cases = RECORDS(HERE / f"cases_{bank}.jsonl")
                    for label, directions, tokens, noise in previous.batches(cases, lock["description_tokens"]):
                        cache = cross.natural_cache(model, test, [c[k] for c in directions for k in ("row_a", "row_b")], tokens)
                        donors = cross.natural_cache(model, train, [c[k] for c in directions for k in ("donor_a", "donor_b")], tokens)
                        cache.update({shift + i: row for i, row in donors.items()})
                        records = []
                        for start in range(0, len(directions), cross.BATCH_SIZE):
                            batch = [dict(c, donor_a=c["donor_a"] + shift, donor_b=c["donor_b"] + shift)
                                     for c in directions[start:start + cross.BATCH_SIZE]]
                            z, norms, random_norms, errors = cross.run_batch(model, test, batch, cache, noise, tokens)
                            assert np.isfinite(z).all() and np.allclose(random_norms, norms[None], rtol=1e-5, atol=1e-5)
                            for key, error in errors.items():
                                checks[key] = max(checks[key], error)
                            for j, case in enumerate(batch):
                                record = {"id": case["id"]}
                                for i, condition in enumerate(cross.CONDITIONS):
                                    spans = sorted(decoded(z[i, j], test, case, 0))
                                    assert spans == independent_decode(z[i, j], test["arrays"], case["row_a"], case["capacity"], 0)
                                    record[condition] = spans
                                    decodes += 1
                                records.append(record)
                        if bank == "original":
                            old_file = PREVIOUS / "predictions" / name / f"{label}.jsonl"
                            old_stamp = JSON(old_file.parent / "completion.json")
                            assert SHA(old_file) == old_stamp["outputs"][old_file.name]
                            old = {r["id"]: r for r in RECORDS(old_file)}
                            assert all(r == old[r["id"]] for r in records)
                            replay += len(records) * len(cross.CONDITIONS)
                        else:
                            native = RECORDS(out / f"original_{label}.jsonl")
                            assert all(r[cond] == old[cond] for r, old in zip(records, native)
                                       for cond in ("natural_A", "natural_B"))
                        file = out / f"{bank}_{label}.jsonl"
                        cross.write_records(file, records)
                        outputs[file.name] = SHA(file)
                    print(name, bank, "complete", flush=True)
            assert state_hash(model) == JSON(previous.EXPOSURE / "training" / name / "completion.json")["final_state_sha256"]
            cross.write_json(completion, dict(lock_sha256=lock_hash, checkpoint=lock["checkpoints"][name], outputs=outputs,
                                              dual_decodes=decodes, old_prediction_replays=replay, max_hook_errors=dict(checks)))
            del model
            torch.cuda.empty_cache()


def summarize():
    sys.path.insert(0, str(PREVIOUS))
    from analyze import SourceBootstrap, entry
    # Use the predeclared seed for this follow-up while retaining the checked estimator.
    cases = RECORDS(HERE / "cases_original.jsonl")
    focal = {role: [c for c in cases if c["role_b"] == role] for role in FOCAL}
    populations = {"description": cases, "focal": [c for c in cases if c["role_b"] in FOCAL]}
    bootstrap = {}
    for label, population in populations.items():
        design = SourceBootstrap(population)
        n = len(design.lookup)
        design.weights = np.random.default_rng(20261201).multinomial(n, np.full(n, 1 / n), size=5000)
        bootstrap[label] = design
    vectors, cue_vectors = {}, {}
    total_checks = Counter()
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}_s{seed}"
            out = HERE / "predictions" / name
            stamp = JSON(out / "completion.json")
            assert stamp["lock_sha256"] == SHA(HERE / "lock.json")
            assert all(SHA(out / p) == h for p, h in stamp["outputs"].items())
            total_checks.update({k: stamp[k] for k in ("dual_decodes", "old_prediction_replays")})
            for bank in BANKS:
                vectors[arm, seed, bank] = cross.indicator_vectors(RECORDS(out / f"{bank}_description.jsonl"), cases)
                for role in FOCAL:
                    for cue in ARMS:
                        cue_vectors[arm, seed, bank, role, cue] = cross.indicator_vectors(RECORDS(out / f"{bank}_{role}_{cue}.jsonl"), focal[role])
    metrics = ("cross_B_hits_B", "same_A_hits_B", "random_hits_B", "natural_B_correct", "cross_minus_same_control", "cross_minus_random_control")
    groups = {bank: [bank] for bank in BANKS}
    groups["three_donor_mean"] = list(BANKS)
    summaries, cue_summaries = {}, {}
    for label, banks in groups.items():
        summaries[label] = {}
        for arm in ARMS:
            mean = {k: np.mean([vectors[arm, s, bank][k] for s in SEEDS for bank in banks], axis=0) for k in metrics}
            summaries[label][arm] = {k: entry(*bootstrap["description"].scores(v, cases)) for k, v in mean.items()}
        estimates = defaultdict(list)
        for role in FOCAL:
            cells = {(arm, cue): {k: np.mean([cue_vectors[arm, s, bank, role, cue][k] for s in SEEDS for bank in banks], axis=0)
                                 for k in metrics} for arm in ARMS for cue in ARMS}
            contrasts = {k: .5 * (cells["A", "A"][k] - cells["B", "A"][k] + cells["B", "B"][k] - cells["A", "B"][k]) for k in metrics}
            contrasts["patch_minus_direct_advantage"] = contrasts["cross_B_hits_B"] - contrasts["natural_B_correct"]
            for k, v in contrasts.items():
                estimates[k].append(bootstrap["focal"].scores(v, focal[role]))
        cue_summaries[label] = {k: entry(np.mean([x[0] for x in vv]), np.mean([x[1] for x in vv], axis=0)) for k, vv in estimates.items()}
    cross.write_json(HERE / "results.json", dict(coverage=JSON(HERE / "lock.json")["coverage"],
        description=summaries, two_token_cue_advantage=cue_summaries, checks=dict(total_checks),
        all_new_banks_specificity_lower_bounds_positive=all(summaries[bank][arm][metric]["ci95"][0] > 0
          for bank in BANKS[1:] for arm in ARMS for metric in ("cross_minus_same_control", "cross_minus_random_control"))))
    print("analysis complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", nargs="+", choices=("prepare", "run", "summarize"))
    for step in parser.parse_args().steps:
        {"prepare": prepare, "run": run, "summarize": summarize}[step]()
