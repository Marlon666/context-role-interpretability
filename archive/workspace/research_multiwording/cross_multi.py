"""Conditional block-2 cross-story assay on a newly held-out portion of RAMS TRAIN.

Prepare pairs from annotations, then run only after the prespecified natural
performance trigger. Source rows retain their original official TRAIN indices.
The model arms, recipient stories, donor bank and case ordering are paired.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "research_rams_roles"
WORDING = HERE.parent / "research_role_wording"
sys.path[:0] = [str(OLD), str(WORDING)]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from cross_story_coverage import analyze as match_donors

OUT = HERE / "cross_story"
ARMS = ("canonical", "mixed")
FAMILIES = ("canonical", "description")
RANDOM_SEEDS = (103, 211, 307, 401)
CONDITIONS = ("natural_A", "natural_B", "cross_B", "same_A") + tuple(
    f"random_{seed}" for seed in RANDOM_SEEDS
)
BATCH_SIZE = 16
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261107


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_records(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def load_tokens(inventory, tokenizer):
    canonical = {}
    description = {}
    index = inventory["family_order"].index("description")
    for role, forms in inventory["roles"].items():
        canonical[role] = tokenizer.encode(role, add_special_tokens=False)
        description[role] = tokenizer.encode(forms["heldout"][index], add_special_tokens=False)
        assert forms["train"][0] == role
        assert len(canonical[role]) == 1
        assert len(description[role]) == 5 and tokenizer.unk_token_id not in description[role]
    assert len(set(map(tuple, description.values()))) == len(description)
    return {"canonical": canonical, "description": description}


def prepare():
    """Reuse the annotation-only eligible bank and check it against original rows."""
    from cross_story_runner import canonical_url, check_pair
    from training_runner import load_data
    from transformers import AutoTokenizer

    split_path = HERE / "split.json"
    protocol_path = HERE / "protocol.json"
    inventory_path = HERE / "wording.json"
    spec = read_json(protocol_path)
    bank_path = OLD / "cross_story_annotation_bank_train.jsonl"
    split = read_json(split_path)
    fit = set(split["train_row_indices"])
    hold = set(split["holdout_row_indices"])
    assert not (fit & hold)
    data = load_data("train")
    assert len(fit) + len(hold) == len(data["rows"])

    tokenizer = AutoTokenizer.from_pretrained(
        read_json(OLD / "protocol.json")["models"]["pretrained_path"], local_files_only=True
    )
    tokens = load_tokens(read_json(inventory_path), tokenizer)
    candidates = [r for r in read_records(bank_path) if set(r["roles"]) <= set(tokens["canonical"])]
    donor_bank = []
    recipients = []
    for record in candidates:
        pair_rows = set(record["row_indices"])
        check_pair(record, data)
        for row, role in zip(record["row_indices"], record["roles"]):
            assert data["arrays"]["input_ids"][row, 3] == tokens["canonical"][role][0]
            assert data["arrays"]["input_mask"][row, 3:11].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
        if pair_rows <= fit:
            donor_bank.append(record)
        else:
            assert pair_rows <= hold
            recipients.append(record)
    fit_sources = {canonical_url(r["source_url"]) for r in donor_bank}
    hold_sources = {canonical_url(r["source_url"]) for r in recipients}
    assert fit_sources.isdisjoint(hold_sources)
    _, matches = match_donors(recipients, donor_bank, enforce_distinct_surfaces=True)
    recipient_map = {r["id"]: r for r in recipients}
    donor_map = {r["id"]: r for r in donor_bank}
    cases = []
    for match in matches:
        if match["stratum"] != "opposite_order":
            continue
        recipient = recipient_map[match["recipient_id"]]
        donor = donor_map[match["donor_id"]]
        assert recipient["order"] == -donor["order"]
        assert recipient["text_digest"] != donor["text_digest"]
        assert set(recipient["surfaces"]).isdisjoint(donor["surfaces"])
        assert all(recipient[k] == donor[k] for k in ("event_type", "roles", "capacity", "role_positions"))
        for a, b in ((0, 1), (1, 0)):
            role_a, role_b = recipient["roles"][a], recipient["roles"][b]
            cases.append({
                "id": recipient["id"] + "::" + role_a + "=>" + role_b,
                "source": canonical_url(recipient["source_url"]),
                "donor_source": canonical_url(donor["source_url"]),
                "donor_id": donor["id"], "event_type": recipient["event_type"],
                "role_a": role_a, "role_b": role_b, "capacity": recipient["capacity"],
                "row_a": recipient["row_indices"][a], "row_b": recipient["row_indices"][b],
                "donor_a": donor["row_indices"][a], "donor_b": donor["row_indices"][b],
                "gold_a": recipient["gold_spans"][a], "gold_b": recipient["gold_spans"][b],
            })
    assert len({c["id"] for c in cases}) == len(cases)
    case_file = OUT / "cases.jsonl"
    lock_file = OUT / "preparation.json"
    files = [protocol_path, inventory_path, split_path, bank_path, Path(__file__), OLD / "causal_runner.py", OLD / "cross_story_coverage.py", OLD / "cross_story_runner.py", WORDING / "verify_wording.py", OLD / "training_runner.py", HERE / "train_multi.py"]
    files.extend((OLD / "data" / name) for name in ("encoded_train.npz", "queries_train.jsonl", "rows_train.jsonl", "events_train.jsonl"))
    hashes = {str(f.relative_to(HERE.parent)): sha256(f) for f in files}
    coverage = {
        "eligible_directions": len(cases), "base_unordered_holdout": len(recipients),
        "candidate_train_pairs": len(donor_bank), "recipient_sources": len({p["source"] for p in cases}),
        "donor_sources": len({p["donor_source"] for p in cases}),
        "event_types": len({p["event_type"] for p in cases}),
        "targets_by_role": Counter(p["role_b"] for p in cases), "source_overlap": len(fit_sources & hold_sources),
    }
    if lock_file.exists():
        old = read_json(lock_file)
        assert old["input_hashes"] == hashes and old["cases_sha256"] == sha256(case_file)
        assert read_records(case_file) == cases
    else:
        write_records(case_file, cases)
        write_json(lock_file, {"created_epoch": time.time(), "spec": spec["cross_story"], "input_hashes": hashes, "tokens": tokens, "cases_sha256": sha256(case_file), "coverage": coverage, "uses_model_predictions": False})
    print(json.dumps(coverage), flush=True)


def validate_lock():
    lock = read_json(OUT / "preparation.json")
    for path, digest in lock["input_hashes"].items():
        assert sha256(HERE.parent / path) == digest, path
    assert lock["cases_sha256"] == sha256(OUT / "cases.jsonl")
    return lock


def model_inputs(data, rows, family_tokens):
    import torch
    from train_multi import apply_role_field

    arrays = data["arrays"]
    ids = arrays["input_ids"][rows].copy()
    mask = arrays["input_mask"][rows].copy()
    roles = [data["queries"][data["rows"][row]["query_index"]]["role"] for row in rows]
    pieces = [family_tokens[r] for r in roles]
    apply_role_field(ids, mask, pieces)
    assert np.array_equal(ids[:, :3], arrays["input_ids"][rows, :3])
    assert np.array_equal(ids[:, 11:], arrays["input_ids"][rows, 11:])
    assert np.array_equal(mask[:, 11:], arrays["input_mask"][rows, 11:])
    for j, p in enumerate(pieces):
        assert ids[j, 3:3+len(p)].tolist() == p and mask[j, 3:11].sum() == len(p)
    return {"input_ids": torch.as_tensor(ids, device="cuda", dtype=torch.long), "attention_mask": torch.as_tensor(mask, device="cuda", dtype=torch.long)}


def natural_cache(model, data, rows, family_tokens):
    result = {}
    rows = sorted(set(rows))
    width, = {len(p) for p in family_tokens.values()}
    for i in range(0, len(rows), BATCH_SIZE):
        block = rows[i:i+BATCH_SIZE]
        padded = block + [block[-1]] * (BATCH_SIZE-len(block))
        hidden = model.encoder(**model_inputs(data, padded, family_tokens), output_hidden_states=True, return_dict=True)
        logits = model.span_head(hidden.last_hidden_state)
        for j, row in enumerate(block):
            result[row] = {
                "logits": logits[j].cpu().numpy().copy(),
                "states": {layer: hidden.hidden_states[layer][j, 3:3+width].cpu().clone() for layer in (0, 2, 6)},
            }
    return result


def patch(model, inputs, layer, positions, values):
    from causal_runner import patch_output

    module = model.encoder.embeddings if layer == 0 else model.encoder.transformer.layer[layer-1]
    hook = module.register_forward_hook(lambda m, args, output: patch_output(output, positions, values))
    try:
        return model(**inputs)
    finally:
        hook.remove()


def run_batch(model, data, cases, cache, family, family_tokens):
    import torch
    from causal_runner import stable_seed

    n = len(cases)
    batch = cases + [cases[-1]] * (BATCH_SIZE - n)
    inputs = model_inputs(data, [p["row_a"] for p in batch], family_tokens)
    width = len(family_tokens[batch[0]["role_a"]])
    positions = [list(range(3, 3+width))] * BATCH_SIZE

    def states(which, layer):
        return torch.stack([cache[p[which]]["states"][layer] for p in batch]).cuda()

    def logits(which):
        return torch.as_tensor(np.stack([cache[p[which]]["logits"] for p in batch]), device="cuda")

    checks = {}
    def match(actual, reference, label):
        error = float((actual-reference).abs().max())
        if error > 1e-4:
            raise AssertionError((label, error))
        checks[label] = error

    natural_a, natural_b = logits("row_a"), logits("row_b")
    recipient_state = states("row_a", 2)
    donor_b = states("donor_b", 2)
    match(model(**inputs), natural_a, "cached_replay")
    match(patch(model, inputs, 2, positions, recipient_state), natural_a, "self")
    match(patch(model, inputs, 0, positions, states("donor_b", 0)), natural_b, "embedding_B")
    final = patch(model, inputs, 6, positions, states("donor_b", 6))
    allowed = torch.ones(final.shape[1], device="cuda", dtype=torch.bool)
    allowed[3:3+width] = False
    match(final[:, allowed], natural_a[:, allowed], "last_query")
    values = [natural_a, natural_b, patch(model, inputs, 2, positions, donor_b), patch(model, inputs, 2, positions, states("donor_a", 2))]
    norms = (donor_b - recipient_state).norm(dim=-1, keepdim=True)
    actual_norms = []
    for seed in RANDOM_SEEDS:
        directions = []
        for p in batch:
            rng = np.random.default_rng(stable_seed(p["id"], family, seed, "multiwording cross"))
            directions.append(rng.standard_normal((width, recipient_state.shape[-1]), dtype=np.float32))
        direction = torch.as_tensor(np.stack(directions), device="cuda")
        replacement = recipient_state + direction / direction.norm(dim=-1, keepdim=True) * norms
        actual = (replacement-recipient_state).norm(dim=-1, keepdim=True)
        assert torch.allclose(actual, norms, rtol=1e-5, atol=1e-5)
        actual_norms.append(actual[:n, :, 0].cpu().numpy())
        values.append(patch(model, inputs, 2, positions, replacement))
    match(model(**inputs), natural_a, "hook_removed")
    return np.stack([z[:n].cpu().numpy() for z in values]), norms[:n, :, 0].cpu().numpy(), np.stack(actual_norms), checks


def run(arm, seed):
    import torch
    from safetensors.torch import load_file
    from training_runner import SpanModel, load_data, state_hash

    lock = validate_lock()
    natural = read_json(HERE / "evaluation" / "summary.json")
    if not natural["criteria"]["positive_mean_triggers_causal"]:
        raise RuntimeError("Natural improvement criterion did not trigger the causal assay")
    checkpoint = HERE / "checkpoints" / f"{arm}_s{seed}.safetensors"
    out = OUT / f"{arm}_s{seed}"
    cp_hash = sha256(checkpoint)
    if (out / "completion.json").is_file():
        assert read_json(out / "completion.json")["checkpoint_sha256"] == cp_hash
        print(f"Already complete {arm} s{seed}", flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = SpanModel(read_json(OLD / "protocol.json")["models"]["pretrained_path"])
    model.load_state_dict(load_file(str(checkpoint)))
    model.cuda().eval()
    before = state_hash(model)
    metadata = {"arm": arm, "seed": seed, "checkpoint_sha256": cp_hash, "state_sha256": before, "preparation_sha256": sha256(OUT / "preparation.json"), "natural_summary_sha256": sha256(HERE / "evaluation" / "summary.json"), "conditions": CONDITIONS, "batch_size": BATCH_SIZE, "precision": "FP32", "threshold": 0}
    execution = out / "execution.json"
    if execution.is_file():
        assert read_json(execution) == json.loads(json.dumps(metadata))
    else:
        write_json(execution, metadata)
    data = load_data("train")
    cases = read_records(OUT / "cases.jsonl")
    all_rows = [p[k] for p in cases for k in ("row_a", "row_b", "donor_a", "donor_b")]
    raw_hashes = {}
    errors = []
    with torch.inference_mode():
        for family in FAMILIES:
            family_tokens = lock["tokens"][family]
            cache = natural_cache(model, data, all_rows, family_tokens)
            for begin in range(0, len(cases), BATCH_SIZE):
                batch = cases[begin:begin+BATCH_SIZE]
                raw = out / f"{family}_{begin:05}.npz"
                record = raw.with_suffix(".json")
                if record.is_file():
                    saved = read_json(record)
                    assert saved["sha256"] == sha256(raw)
                else:
                    z, norms, random_norms, checks = run_batch(model, data, batch, cache, family, family_tokens)
                    temp = raw.with_suffix(".partial")
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream, logits=z, norms=norms, random_norms=random_norms, indices=np.arange(begin, begin+len(batch)))
                    temp.replace(raw)
                    saved = {"sha256": sha256(raw), "checks": checks}
                    write_json(record, saved)
                raw_hashes[raw.name] = saved["sha256"]
                errors.extend(saved["checks"].values())
            print(json.dumps({"arm": arm, "seed": seed, "family": family, "cases": len(cases)}), flush=True)
    assert state_hash(model) == before
    write_json(out / "completion.json", {"checkpoint_sha256": cp_hash, "state_sha256": before, "max_sanity_error": max(errors), "raw_sha256": raw_hashes, "completed_epoch": time.time()})


def decode_checked(arm, seed, cases, data):
    from causal_runner import decoded
    from verify_wording import decode as brute_force

    out = OUT / f"{arm}_s{seed}"
    complete = read_json(out / "completion.json")
    result = {family: [] for family in FAMILIES}
    verified = 0
    for family in FAMILIES:
        for begin in range(0, len(cases), BATCH_SIZE):
            path = out / f"{family}_{begin:05}.npz"
            assert sha256(path) == complete["raw_sha256"][path.name]
            with np.load(path, allow_pickle=False) as batch:
                z = batch["logits"]
                indexes = batch["indices"]
                assert len(indexes) == min(BATCH_SIZE, len(cases)-begin)
                assert np.array_equal(indexes, np.arange(begin, begin+len(indexes)))
                assert z.shape == (len(CONDITIONS), len(indexes), 512, 4) and np.isfinite(z).all()
                assert np.allclose(batch["random_norms"], batch["norms"][None], rtol=1e-5, atol=1e-5)
                for j, idx in enumerate(indexes):
                    case = cases[idx]
                    pred = {}
                    for ci, cond in enumerate(CONDITIONS):
                        spans = sorted(decoded(z[ci, j], data, case, 0))
                        assert spans == brute_force(z[ci, j], data["arrays"], case["row_a"], case["capacity"], 0)
                        pred[cond] = spans
                        verified += 1
                    result[family].append(pred)
    write_records(out / "predictions.jsonl", [{"id": case["id"], **{family: result[family][i] for family in FAMILIES}} for i, case in enumerate(cases)])
    return result, verified


def bootstrap_design(groups):
    sources = sorted(set(groups))
    inverse = {source: i for i, source in enumerate(sources)}
    indexes = np.array([inverse[source] for source in groups])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(len(sources), np.full(len(sources), 1/len(sources)), size=BOOTSTRAPS)
    return indexes, weights


def estimate(values, design):
    indexes, weights = design
    numerators = np.bincount(indexes, weights=values, minlength=weights.shape[1])
    denominators = np.bincount(indexes, minlength=weights.shape[1])
    boot = (weights @ numerators) / (weights @ denominators)
    return {"value": float(np.mean(values)), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def indicator_vectors(records, cases):
    def hits(condition, target):
        return np.array([r[condition] == [c[target]] for c, r in zip(cases, records)], dtype=float)

    result = {"cross_B_hits_B": hits("cross_B", "gold_b"), "same_A_hits_B": hits("same_A", "gold_b"), "same_A_retains_A": hits("same_A", "gold_a"), "natural_A_correct": hits("natural_A", "gold_a"), "natural_B_correct": hits("natural_B", "gold_b")}
    result["random_hits_B"] = np.mean([hits(f"random_{s}", "gold_b") for s in RANDOM_SEEDS], axis=0)
    result["cross_minus_same_control"] = result["cross_B_hits_B"] - result["same_A_hits_B"]
    result["cross_minus_random_control"] = result["cross_B_hits_B"] - result["random_hits_B"]
    result["agrees_with_natural_B"] = np.array([r["cross_B"] == r["natural_B"] for r in records], dtype=float)
    result["both_correct"] = result["natural_A_correct"] * result["natural_B_correct"]
    return result


def analyze():
    from training_runner import load_data

    lock = validate_lock()
    cases = read_records(OUT / "cases.jsonl")
    spec = read_json(HERE / "protocol.json")
    seeds = spec["training"]["seeds"]
    data = load_data("train")
    groups = np.array([p["source"] for p in cases])
    targets = np.array([p["role_b"] for p in cases])
    all_cases = np.ones(len(cases), dtype=bool)
    scores = {}
    raw_records = {}
    checked = 0
    for arm in ARMS:
        for seed in seeds:
            records, count = decode_checked(arm, seed, cases, data)
            checked += count
            for family in FAMILIES:
                key = (arm, seed, family)
                raw_records[key] = records[family]
                scores[key] = indicator_vectors(records[family], cases)

    def describe(key, mask):
        selected = np.flatnonzero(mask)
        n = len(selected)
        result = {"cases": n, "sources": len(set(groups[mask])), "fraction_all": n/len(mask)}
        if n == 0:
            return result
        design = bootstrap_design(groups[mask])
        result["metrics"] = {name: estimate(v[mask], design) for name, v in scores[key].items() if name != "both_correct"}
        records = raw_records[key]
        wrong = [i for i in selected if records[i]["natural_B"] and records[i]["natural_B"] != [cases[i]["gold_b"]]]
        result["nonempty_natural_B_errors"] = {"n": len(wrong), "reproduced": sum(records[i]["cross_B"] == records[i]["natural_B"] for i in wrong), "repaired": sum(records[i]["cross_B"] == [cases[i]["gold_b"]] for i in wrong)}
        return result

    summary = {"design": lock["spec"], "coverage": lock["coverage"], "bootstrap": {"draws": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "unit": "recipient news source", "conditional_on": "fixed trained models and donor bank"}, "arms": {}, "training_differences": {}}
    for arm in ARMS:
        summary["arms"][arm] = {}
        for seed in seeds:
            base = (arm, seed, "canonical")
            held = (arm, seed, "description")
            canon_both = scores[base]["both_correct"].astype(bool)
            held_both = scores[held]["both_correct"].astype(bool)
            populations = {"all": all_cases, "canonical_both_correct": canon_both, "description_both_correct": held_both, "both_families_correct": canon_both & held_both}
            result = {}
            for name, mask in populations.items():
                ref = describe(base, mask)
                exp = describe(held, mask)
                row = {"canonical": ref, "description": exp}
                if mask.any():
                    design = bootstrap_design(groups[mask])
                    delta = {metric: estimate((scores[held][metric]-scores[base][metric])[mask], design) for metric in ("cross_B_hits_B", "same_A_retains_A")}
                    row["description_minus_canonical"] = delta
                    row["criteria"] = {
                        "meets_population_size": ref["cases"]>=100 and ref["sources"]>=30,
                        "switch_specificity": all(exp["metrics"][c]["value"]>=.2 and exp["metrics"][c]["ci95"][0]>0 for c in ("cross_minus_same_control", "cross_minus_random_control")),
                        "switch_and_preservation_noninferior": all(v["ci95"][0]>-.05 for v in delta.values()),
                    }
                result[name] = row
            summary["arms"][arm][str(seed)] = result

    for family in FAMILIES:
        training = {}
        for subset, mask in {"all": all_cases, "target_recipient": targets=="recipient", "target_place": targets=="place"}.items():
            design = bootstrap_design(groups[mask]); row = {"cases": int(mask.sum()), "sources": len(set(groups[mask])), "metrics": {}}
            for metric in ("cross_B_hits_B", "natural_B_correct", "same_A_retains_A", "cross_minus_same_control", "cross_minus_random_control"):
                by_seed = {str(seed): (scores["mixed",seed,family][metric]-scores["canonical",seed,family][metric])[mask] for seed in seeds}
                row["metrics"][metric] = {s:estimate(v, design) for s,v in by_seed.items()}
                row["metrics"][metric]["three_fixed_seed_mean"] = estimate(np.mean(list(by_seed.values()), axis=0), design)
            training[subset] = row
        common = {}
        for seed in seeds:
            mask = (scores["canonical",seed,family]["both_correct"]*scores["mixed",seed,family]["both_correct"]).astype(bool)
            row = {"cases":int(mask.sum()), "sources":len(set(groups[mask]))}
            if mask.any():
                row["mixed_minus_canonical_switch"] = estimate((scores["mixed",seed,family]["cross_B_hits_B"]-scores["canonical",seed,family]["cross_B_hits_B"])[mask], bootstrap_design(groups[mask]))
            common[str(seed)] = row
        training["both_arms_naturally_correct"] = common
        summary["training_differences"][family] = training
    headline = {"all": {}, "description_switch_mixed_minus_canonical_training": summary["training_differences"]["description"]["all"]["metrics"]["cross_B_hits_B"], "canonical_both_correct": {}}
    design = bootstrap_design(groups)
    for arm in ARMS:
        headline["all"][arm] = {}
        headline["canonical_both_correct"][arm] = {}
        for family in FAMILIES:
            headline["all"][arm][family] = {metric: estimate(np.mean([scores[arm, seed, family][metric] for seed in seeds], axis=0), design) for metric in ("natural_B_correct", "cross_B_hits_B", "same_A_hits_B", "same_A_retains_A", "random_hits_B")}
        for seed in seeds:
            subset = summary["arms"][arm][str(seed)]["canonical_both_correct"]
            headline["canonical_both_correct"][arm][str(seed)] = {key:subset["canonical"][key] for key in ("cases", "sources", "fraction_all")}
            headline["canonical_both_correct"][arm][str(seed)]["criteria"] = subset.get("criteria", {})
    summary["headline"] = headline
    expected_sets = len(ARMS)*len(seeds)*len(FAMILIES)*len(cases)*len(CONDITIONS)
    assert checked == expected_sets
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "verification.json", {"status":"PASS", "raw_sets_redecoded_with_two_decoders":checked, "expected_sets":expected_sets, "summary_sha256":sha256(OUT/"summary.json"), "weight_and_hook_checks":"passed in each finalized run", "reviewer":"AI; separate brute-force decoder from the prior wording audit"})
    print(json.dumps(summary["training_differences"]["description"]["all"]["metrics"]["cross_B_hits_B"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=(17,29,43))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    if args.run:
        for arm in ([args.arm] if args.arm else ARMS):
            for seed in ([args.seed] if args.seed else (17,29,43)):
                run(arm, seed)
    if args.analyze:
        analyze()
