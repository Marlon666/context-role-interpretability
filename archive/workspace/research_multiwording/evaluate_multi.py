"""Evaluate a locked role-wording training comparison on a held-out source split.

GPU inference is separate from the paired source bootstrap and CPU raw-logit audit.
The original two-slot extractor and exact, duplicate-aware span decoder are reused.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "research_rams_roles"
HISTORICAL = HERE.parent / "research_role_wording"
OUT = HERE / "evaluation"
ARMS = ("canonical", "mixed")
SEEDS = (17, 29, 43)
ROLES = ("place", "recipient", "origin", "money", "employee", "manufacturer", "instrument", "passenger")
THRESHOLD = 0.0
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261107


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def holdout_data():
    """Keep all windows of every eligible holdout query and record the original indices."""
    sys.path.insert(0, str(OLD))
    from cross_story_runner import canonical_url
    from training_runner import load_data

    split = read_json(HERE / "split.json")
    data = load_data("train")
    eligible = set(split["holdout_row_indices"])
    train_rows = set(split["train_row_indices"])
    assert eligible and train_rows and not eligible.intersection(train_rows)
    train_sources = {canonical_url(data["queries"][data["rows"][r]["query_index"]]["source_url"]) for r in train_rows}
    holdout_sources = {canonical_url(data["queries"][data["rows"][r]["query_index"]]["source_url"]) for r in eligible}
    assert not train_sources.intersection(holdout_sources)

    queries, rows, original = [], [], []
    for original_query_index, q in enumerate(data["queries"]):
        windows = q["window_rows"]
        if q["role"] not in ROLES or not eligible.intersection(windows):
            continue
        assert set(windows).issubset(eligible), "A held-out query was split across partitions"
        new_indices = list(range(len(rows), len(rows) + len(windows)))
        index = len(queries)
        queries.append(dict(q, window_rows=new_indices, source=canonical_url(q["source_url"]),
                            original_query_index=original_query_index))
        rows.extend(dict(data["rows"][r], query_index=index, original_row=r) for r in windows)
        original.extend(windows)
    assert {q["role"] for q in queries} == set(ROLES)
    needed = ("input_ids", "input_mask", "start_word", "end_word", "word_sentence")
    arrays = {name: data["arrays"][name][original].copy() for name in needed}
    return {"arrays": arrays, "rows": rows, "queries": queries, "original": original}


def confidence(draws):
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def f1(counts):
    numerator = 2.0 * counts[..., 0]
    denominator = counts[..., 1] + counts[..., 2]
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)


def stat(value, draws):
    return {"value": float(value), "ci95": confidence(draws)}


def summarize_group(predictions, families, roles):
    """Pair every arm, family and seed on the exact same sampled news sources."""
    reference = predictions[SEEDS[0], ARMS[0], "canonical"]
    selected = [i for i, row in enumerate(reference) if row["role"] in roles]
    sources = sorted({reference[i]["source"] for i in selected})
    source_index = {name: j for j, name in enumerate(sources)}
    query_source = np.array([source_index[reference[i]["source"]] for i in selected])
    random = np.random.default_rng(BOOTSTRAP_SEED)
    weights = random.multinomial(len(sources), np.full(len(sources), 1 / len(sources)), size=BOOTSTRAPS)

    available_families = ["canonical"] + list(families)
    values, draws, counts = {}, {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            for family in available_families:
                key = (seed, arm, family)
                records = predictions[key]
                per_query = np.array([[records[i]["correct"], records[i]["predicted"], records[i]["gold_count"]]
                                      for i in selected], dtype=np.float64)
                totals = np.zeros((len(sources), 3))
                np.add.at(totals, query_source, per_query)
                raw = totals.sum(axis=0)
                counts[key] = {"correct": int(raw[0]), "predicted": int(raw[1]), "gold": int(raw[2])}
                values[key] = float(f1(raw))
                draws[key] = f1(weights @ totals)
            key = (seed, arm, "unseen_mean")
            values[key] = float(np.mean([values[seed, arm, f] for f in families]))
            draws[key] = np.mean([draws[seed, arm, f] for f in families], axis=0)

    def arm_difference(seeds, family):
        xs = [values[s, "mixed", family] - values[s, "canonical", family] for s in seeds]
        ds = [draws[s, "mixed", family] - draws[s, "canonical", family] for s in seeds]
        return stat(np.mean(xs), np.mean(ds, axis=0))

    per_seed = {}
    report_families = available_families + ["unseen_mean"]
    for seed in SEEDS:
        seed_result = {}
        for fam in report_families:
            conditions = {}
            for arm in ARMS:
                key = (seed, arm, fam)
                conditions[arm] = {"f1": stat(values[key], draws[key])}
                if key in counts:
                    conditions[arm].update(counts[key])
            seed_result[fam] = dict(conditions, mixed_minus_canonical=arm_difference([seed], fam))
        per_seed[str(seed)] = seed_result

    mean = {}
    for fam in report_families:
        mean[fam] = {arm: stat(np.mean([values[s, arm, fam] for s in SEEDS]),
                               np.mean([draws[s, arm, fam] for s in SEEDS], axis=0)) for arm in ARMS}
        mean[fam]["mixed_minus_canonical"] = arm_difference(SEEDS, fam)
    interaction = [(values[s, "mixed", "unseen_mean"] - values[s, "canonical", "unseen_mean"])
                   - (values[s, "mixed", "canonical"] - values[s, "canonical", "canonical"]) for s in SEEDS]
    interaction_draws = [(draws[s, "mixed", "unseen_mean"] - draws[s, "canonical", "unseen_mean"])
                         - (draws[s, "mixed", "canonical"] - draws[s, "canonical", "canonical"]) for s in SEEDS]
    return {"queries": len(selected), "sources": len(sources),
            "gold_spans": sum(reference[i]["gold_count"] for i in selected),
            "per_seed": per_seed, "mean": mean,
            "unseen_gain_minus_canonical_gain": stat(np.mean(interaction), np.mean(interaction_draws, axis=0))}


def analysis():
    prep = read_json(OUT / "preparation.json")
    families = prep["unseen_families"]
    conditions = ["canonical"] + families
    predictions = {}
    manifests = {}
    reference = None
    for seed in SEEDS:
        for arm in ARMS:
            directory = OUT / f"{arm}_s{seed}"
            completion = read_json(directory / "completion.json")
            assert completion["preparation_sha256"] == digest(OUT / "preparation.json")
            for name, expected in completion["outputs"].items():
                assert digest(directory / name) == expected, name
            manifests[f"{arm}_s{seed}"] = digest(directory / "completion.json")
            for family in conditions:
                records = read_lines(directory / f"{family}.jsonl")
                keys = [(r["id"], r["source"], r["role"], r["gold"]) for r in records]
                if reference is None:
                    reference = keys
                assert keys == reference and len(keys) == prep["queries"]
                for r in records:
                    hit = sum((Counter(map(tuple, r["gold"])) & Counter(map(tuple, r["pred"]))).values())
                    assert hit == r["correct"] and len(r["gold"]) == r["gold_count"] and len(r["pred"]) == r["predicted"]
                predictions[seed, arm, family] = records

    groups = {"eight_roles": list(ROLES), "other_six": [r for r in ROLES if r not in ("place", "recipient")]}
    groups.update({r: [r] for r in ROLES})
    results = {name: summarize_group(predictions, families, roles) for name, roles in groups.items()}
    primary = results["eight_roles"]["mean"]
    new_gain = primary["unseen_mean"]["mixed_minus_canonical"]
    retained = primary["canonical"]["mixed_minus_canonical"]
    summary = {
        "metric": "Exact duplicate-aware span and role micro-F1 expressed as a fraction; equal-weight unseen-family F1 average and mean across three fixed trained seeds.",
        "cluster": "Canonical recipient source URL. Same 5000 draws for all conditions and seeds within each group.",
        "bootstrap_seed": BOOTSTRAP_SEED, "unseen_families": families, "groups": results,
        "criteria": {"positive_mean_triggers_causal": new_gain["value"] > 0,
                     "positive_unseen_effect": new_gain["value"] > 0 and new_gain["ci95"][0] > 0,
                     "unseen_gain_at_least_3_points_with_positive_interval": new_gain["value"] >= 0.03 and new_gain["ci95"][0] > 0,
                     "canonical_retention_lower_bound_above_minus_2_points": retained["ci95"][0] > -0.02},
        "per_checkpoint_manifests": manifests,
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps({"eight_roles": primary, "criteria": summary["criteria"]}, indent=2), flush=True)


def reconstruct_predictions(logits, data):
    """Use the prior brute-force Cartesian span decoder and rebuild multiwindow selection."""
    sys.path.insert(0, str(HISTORICAL))
    from verify_wording import brute_candidates

    out = []
    for q in data["queries"]:
        occurrences = {}
        for row in q["window_rows"]:
            this_window = defaultdict(list)
            for candidate in brute_candidates(logits[row], data["arrays"], row):
                this_window[candidate["span"]].append(candidate)
            wi = data["rows"][row]["window_index"]
            for span, items in this_window.items():
                for rank, item in enumerate(items):
                    key = (*span, rank)
                    choice = (-item["score"], *span, item["slot"], rank, wi)
                    occurrences[key] = min(choice, occurrences.get(key, choice))
        chosen = [list(c[1:3]) for c in sorted(occurrences.values()) if -c[0] > THRESHOLD]
        out.append(sorted(chosen[:q["capacity"]]))
    return out


def source_hashes():
    paths = {
        "evaluation_script": Path(__file__), "split": HERE / "split.json",
        "wording": HERE / "wording.json", "protocol": HERE / "protocol.json",
        "model_and_decoder": OLD / "training_runner.py", "source_url_normalization": OLD / "cross_story_runner.py",
        "brute_decoder": HISTORICAL / "verify_wording.py", "input_field": HERE / "train_multi.py",
    }
    for file in ("rows_train.jsonl", "queries_train.jsonl", "encoded_train.npz", "events_train.jsonl"):
        paths[file] = OLD / "data" / file
    return {label: digest(path) for label, path in paths.items()}


def prepare(data):
    from transformers import AutoTokenizer
    from train_multi import apply_role_field

    wording = read_json(HERE / "wording.json")
    protocol = read_json(HERE / "protocol.json")
    assert protocol["training"]["threshold"] == THRESHOLD
    assert tuple(protocol["training"]["seeds"]) == SEEDS and tuple(protocol["training"]["arms"]) == ARMS
    assert set(wording["roles"]) == set(ROLES)
    tokenizer = AutoTokenizer.from_pretrained(read_json(OLD / "protocol.json")["models"]["pretrained_path"],
                                               local_files_only=True, use_fast=True)
    families = wording["family_order"]
    assert families == ["description", "question"]
    tokens = {f: {} for f in families}
    all_train_tokens, all_heldout_tokens = set(), set()
    for role, forms in wording["roles"].items():
        train = {tuple(tokenizer.encode(text, add_special_tokens=False)) for text in forms["train"]}
        all_train_tokens.update(train)
        for f, text in zip(families, forms["heldout"], strict=True):
            pieces = tokenizer.encode(text, add_special_tokens=False)
            assert 1 <= len(pieces) <= 8 and tokenizer.unk_token_id not in pieces
            assert tuple(pieces) not in train
            tokens[f][role] = pieces
            all_heldout_tokens.add(tuple(pieces))
    assert all_heldout_tokens.isdisjoint(all_train_tokens)
    assert len(all_heldout_tokens) == len(families) * len(ROLES)
    ids = data["arrays"]["input_ids"]
    masks = data["arrays"]["input_mask"]
    for f in families:
        pieces = [tokens[f][r["role"]] for r in data["rows"]]
        form_ids, form_mask = apply_role_field(ids.copy(), masks.copy(), pieces, tokenizer.pad_token_id)
        assert np.array_equal(form_ids[:, :3], ids[:, :3]) and np.array_equal(form_ids[:, 11:], ids[:, 11:])
        assert np.array_equal(form_mask[:, :3], masks[:, :3]) and np.array_equal(form_mask[:, 11:], masks[:, 11:])
        assert np.array_equal(form_mask[:, 3:11].sum(axis=1), [len(x) for x in pieces])
    counters = {}
    for role in ROLES:
        rr = [q for q in data["queries"] if q["role"] == role]
        counters[role] = {"queries": len(rr), "gold": sum(len(q["gold_spans"]) for q in rr),
                          "sources": len({q["source"] for q in rr})}
    lock = {
        "input_hashes": source_hashes(), "unseen_families": families, "tokens": tokens,
        "queries": len(data["queries"]), "windows": len(data["rows"]),
        "gold": sum(len(q["gold_spans"]) for q in data["queries"]),
        "sources": len({q["source"] for q in data["queries"]}), "roles": counters,
        "threshold": THRESHOLD, "bootstrap_repetitions": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
    }
    target = OUT / "preparation.json"
    if target.exists():
        assert read_json(target) == lock, "The saved evaluation lock differs from this preparation"
    else:
        write_json(target, lock)
    print(json.dumps({k: lock[k] for k in ("queries", "windows", "gold", "sources", "roles")}), flush=True)


def natural_predictions(model, data, pieces, directory, family):
    import torch
    from train_multi import apply_role_field
    from training_runner import aggregate_candidates, selected_links, window_candidates

    arrays = data["arrays"]
    ids = arrays["input_ids"]
    masks = arrays["input_mask"]
    if pieces is not None:
        ids, masks = apply_role_field(ids.copy(), masks.copy(), [pieces[r["role"]] for r in data["rows"]])
    blocks = []
    with torch.inference_mode():
        for begin in range(0, len(ids), 16):
            rr = slice(begin, begin + 16)
            batch_ids = torch.as_tensor(ids[rr], device="cuda", dtype=torch.long)
            batch_mask = torch.as_tensor(masks[rr], device="cuda", dtype=torch.long)
            blocks.append(model(batch_ids, batch_mask).float().cpu().numpy())
    logits = np.concatenate(blocks)
    assert np.isfinite(logits).all() and logits.shape == (*ids.shape, 4)
    np.savez_compressed(directory / f"{family}.npz", logits=logits, original_row_indices=data["original"])
    windows = window_candidates(logits, data)
    candidates = aggregate_candidates(windows, data["queries"])
    _, kept = selected_links(candidates, data["queries"], THRESHOLD)
    # Full enumeration guards against accidental errors in filtering, sorting or query/window remapping.
    brute = reconstruct_predictions(logits, data)
    temp = directory / f"{family}.tmp.jsonl"
    with temp.open("w", encoding="utf8") as stream:
        for q, pred, independent in zip(data["queries"], kept, brute, strict=True):
            spans = sorted([c["start_word"], c["end_word"]] for c in pred)
            assert independent == spans, (q["id"], spans, independent)
            gold = sorted(q["gold_spans"])
            correct = sum((Counter(map(tuple, spans)) & Counter(map(tuple, gold))).values())
            row = {k: q[k] for k in ("id", "role", "source", "source_url", "original_query_index", "event_type")}
            row.update(gold=gold, pred=spans, correct=correct, gold_count=len(gold),
                       predicted=len(spans), exact=spans == gold)
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    temp.replace(directory / f"{family}.jsonl")


def run(data, seed, arm, prep):
    import torch
    from safetensors.torch import load_file
    from training_runner import SpanModel, state_hash

    directory = OUT / f"{arm}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    path = HERE / "checkpoints" / f"{arm}_s{seed}.safetensors"
    learned = read_json(HERE / "training" / f"{arm}_s{seed}" / "completion.json")
    weights_hash = digest(path)
    assert learned["checkpoint_sha256"] == weights_hash and learned["seed"] == seed and learned["arm"] == arm
    for key in ("split", "protocol", "wording"):
        assert learned["input_hashes"][key] == prep["input_hashes"][key]
    lock_hash = digest(OUT / "preparation.json")
    done = directory / "completion.json"
    if done.exists():
        record = read_json(done)
        assert record["checkpoint_sha256"] == weights_hash and record["preparation_sha256"] == lock_hash
        assert all(digest(directory / k) == v for k, v in record["outputs"].items())
        return
    pretrained = read_json(OLD / "protocol.json")["models"]["pretrained_path"]
    model = SpanModel(pretrained)
    model.load_state_dict(load_file(str(path)))
    assert state_hash(model) == learned["final_state_sha256"]
    model = model.cuda().eval()
    started = time.time()
    for family in ["canonical"] + prep["unseen_families"]:
        natural_predictions(model, data, prep["tokens"].get(family), directory, family)
        print(json.dumps({"seed": seed, "arm": arm, "scored_and_redecoded": family}), flush=True)
    assert state_hash(model) == learned["final_state_sha256"]
    files = [f for f in directory.iterdir() if f.suffix in (".jsonl", ".npz")]
    write_json(done, {"status": "PASS", "seed": seed, "arm": arm,
                      "threshold": THRESHOLD, "precision": "FP32; TF32 disabled",
                      "checkpoint_sha256": weights_hash, "preparation_sha256": lock_hash,
                      "unchanged_model_sha256": learned["final_state_sha256"],
                      "started": started, "completed": time.time(),
                      "brute_force_predictions_verified": len(data["queries"]) * (1 + len(prep["unseen_families"])),
                      "outputs": {f.name: digest(f) for f in sorted(files)}})
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.prepare or args.run:
        heldout = holdout_data()
        if args.prepare:
            prepare(heldout)
        if args.run:
            preparation = read_json(OUT / "preparation.json")
            assert source_hashes() == preparation["input_hashes"]
            assert len(heldout["queries"]) == preparation["queries"]
            for s in ([args.seed] if args.seed else SEEDS):
                for a in ([args.arm] if args.arm else ARMS):
                    run(heldout, s, a, preparation)
    if args.analyze:
        analysis()
