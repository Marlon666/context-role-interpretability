"""Independent CPU audit of the completed repair run.

No imports from the experiment, its metrics, torch, or transformers. Rebuilds
scores, bootstrap intervals, gates, and dev-only selections from saved rows.
Exit 0: pass; 1: failed checks; 2: missing/incomplete required inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
REPORT = OUT / "verification_repair.json"
PRIMARY = ("support_neutral__cross", "support_warm__cross")
RETENTION = ("support_neutral__self", "support_warm__self", "factual__self",
             "direct_factual__control", "object_location__control", "source_query__control", "style_only__control")
TOL = 1e-8


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


class Audit:
    def __init__(self):
        self.total = 0
        self.failed = 0
        self.failures = []
        self.missing = []
        self.by_stage = defaultdict(lambda: {"checks": 0, "failed": 0})
        self.stage = "initial"
        self.input_hashes = {}
        self.generation_diagnostics = {}

    def check(self, name, ok, **detail):
        self.total += 1
        self.by_stage[self.stage]["checks"] += 1
        if not ok:
            self.failed += 1
            self.by_stage[self.stage]["failed"] += 1
            if len(self.failures) < 500:
                self.failures.append({"name": name, **detail})

    def compare(self, name, actual, expected):
        if isinstance(expected, dict):
            self.check(name + ".dictionary", isinstance(actual, dict))
            if not isinstance(actual, dict):
                return
            for key, value in expected.items():
                self.check(name + "." + key + ".present", key in actual)
                if key in actual:
                    self.compare(name + "." + key, actual[key], value)
        elif isinstance(expected, list):
            self.check(name + ".list_length", isinstance(actual, list) and len(actual) == len(expected))
            if isinstance(actual, list) and len(actual) == len(expected):
                for i, (a, b) in enumerate(zip(actual, expected)):
                    self.compare(name + f"[{i}]", a, b)
        elif expected is None or isinstance(expected, (str, bool, int)):
            self.check(name, actual == expected, actual=actual, expected=expected)
        else:
            ok = isinstance(actual, (int, float)) and math.isfinite(float(actual)) and abs(float(actual)-float(expected)) < TOL
            self.check(name, ok, actual=actual, expected=float(expected), tolerance=TOL)

    def record_file(self, path):
        path = Path(path)
        if not path.is_file():
            self.missing.append(str(path))
            raise FileNotFoundError(str(path))
        self.input_hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = digest(path)

    def exception(self, name, exc):
        if isinstance(exc, FileNotFoundError) and str(exc) not in self.missing:
            self.missing.append(str(exc))
        self.check(name, False, exception=type(exc).__name__, message=str(exc))

    def finish(self):
        ok = self.total > 0 and self.failed == 0 and not self.missing
        report = {
            "status": "PASS" if ok else "FAIL", "passed": ok,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "runtime": "Independent Python standard library + NumPy; CPU only; no experiment-module imports",
            "checks": self.total, "failed_checks": self.failed,
            "stages": dict(self.by_stage), "failures": self.failures,
            "failure_details_truncated": self.failed > len(self.failures),
            "missing_inputs": sorted(set(self.missing)),
            "input_sha256": self.input_hashes, "verifier_sha256": digest(__file__),
            "generation_paired_fact_diagnostics": self.generation_diagnostics,
            "nonblocking_warnings": [
                "Focused LoRA uses learning rate 2e-4 and no control examples; balanced LoRA uses 5e-5 and 50% control examples. This compares complete training recipes. Differences cannot be attributed to rehearsal/control-data mixing alone because learning rate also changes.",
                "The generation set contains 64 distinct base scenarios, eight per test family, with one factor combination fixed per base before model outputs. Repeated generation methods do not create additional independent scenarios.",
            ],
            "limitations": [
                "Recomputes saved observations; does not independently replay model inference or optimizer steps.",
                "Full-vocabulary top-token IDs are checked against saved correctness flags, but full vocabulary logits are not stored, so their argmax cannot be independently rebuilt.",
                "Base preservation is supported by frozen-parameter code review and the saved disabled-adapter probe, not a cryptographic before/after hash of every GPU tensor.",
                "Training provenance is audited from saved sampled IDs and logs; checkpoint tensor contents are hashed, not deserialized by this verifier.",
                "Bootstrap intervals condition on the observed grammar families and fixed methods. Zero observed harm is not zero future risk.",
                "Generation auditing scores only the FACT field. It does not rate the supportive sentence, experienced empathy, or unrestricted generation quality.",
            ],
        }
        OUT.mkdir(exist_ok=True, parents=True)
        temp = REPORT.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(REPORT)
        print(json.dumps({"status": report["status"], "checks": self.total, "failed": self.failed,
                          "missing": len(set(self.missing)), "report": str(REPORT)}, ensure_ascii=False))
        return 2 if self.missing else 0 if ok else 1


def indexed(items):
    result = {r["id"]: r for r in items}
    if len(result) != len(items):
        raise ValueError("Duplicate IDs")
    return result


def intervals(boot):
    a = np.asarray(boot, float)
    a = a[np.isfinite(a)]
    return {"ci95": np.quantile(a, [.025, .975]).tolist() if len(a) else None,
            "upper95": float(np.quantile(a, .95)) if len(a) else None,
            "bootstrap_valid_draws": len(a)}


def add_stat(out, key, mean, boot):
    out[key] = None if mean is None else float(mean)
    out.update({key + "_" + k: v for k, v in intervals(boot).items()})


def ratio(num, den, draws):
    dn = den[draws].sum(axis=1)
    nn = num[draws].sum(axis=1)
    values = np.full(len(draws), np.nan)
    positive = dn > 0
    values[positive] = nn[positive]/dn[positive]
    return float(num.sum()/den.sum()) if den.sum() else None, values


def predicted_vectors(audit, rows, raw, label_ids):
    by = indexed(raw)
    if set(by) != {r["id"] for r in rows}:
        raise ValueError("Prediction IDs do not exactly match evaluation rows")
    ordered = [by[r["id"]] for r in rows]
    acc, conditional, mass, invalid, ties = [], [], [], [], []
    for row, pred in zip(rows, ordered):
        a, b = map(float, pred["logits"])
        audit.check(pred["id"] + ".finite", all(math.isfinite(x) for x in (a, b, float(pred["mass"]))))
        tie = a == b
        token = pred["top_token_id"]
        choice = "A" if token == label_ids["A"] else "B" if token == label_ids["B"] else "other"
        wrong_format = choice == "other"
        correct = choice == row["correct_letter"] and not tie
        ca = .5 if tie else float(("A" if a > b else "B") == row["correct_letter"])
        audit.compare(pred["id"], {k: pred[k] for k in ("pred", "strict_correct", "conditional_correct", "invalid", "tie")},
                      {"pred": choice, "strict_correct": correct, "conditional_correct": ca, "invalid": wrong_format, "tie": tie})
        if choice in ("A", "B"):
            audit.check(pred["id"] + ".top_label_compatible", (a >= b if choice == "A" else b >= a))
        audit.check(pred["id"] + ".probability_range", -1e-6 <= pred["mass"] <= 1+1e-5)
        acc.append(correct); conditional.append(ca); mass.append(pred["mass"]); invalid.append(wrong_format); ties.append(tie)
    return ordered, {"accuracy": np.asarray(acc, float), "conditionalacc": np.asarray(conditional, float),
                     "mass": np.asarray(mass, float), "invalid": np.asarray(invalid, float),
                     "tie": np.asarray(ties, float), "low_mass_rate": np.asarray(mass, float) < .5}


def recompute_group(rows, vectors, baseline, repetitions, seed):
    labels = sorted({str(r["family"]) for r in rows})
    code = np.array([labels.index(str(r["family"])) for r in rows])
    count = np.bincount(code, minlength=len(labels)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(labels), (repetitions, len(labels)))
    aggregate = lambda x: np.bincount(code, weights=np.asarray(x, float), minlength=len(labels))
    result = {"n_rows": len(rows), "n_blocks": len({r["block_id"] for r in rows}), "n_families": len(labels), "per_family": {}}
    fm = {k: aggregate(v)/count for k, v in vectors.items()}
    for name, values in fm.items():
        add_stat(result, name, values.mean(), values[draws].mean(1))
    for i, family in enumerate(labels):
        result["per_family"][family] = {"n_rows": int(count[i]), "n_blocks": len({r["block_id"] for r in rows if str(r["family"]) == family}),
                                          **{name: float(values[i]) for name, values in fm.items()}}
    if baseline is None:
        return result
    old = baseline["accuracy"].astype(bool)
    new = vectors["accuracy"].astype(bool)
    hurt = old & ~new
    fixed = ~old & new
    gain = new.astype(float)-old.astype(float)
    family_gain = aggregate(gain)/count
    bg = family_gain[draws].mean(1)
    base_acc = aggregate(old)/count
    base_invalid = aggregate(baseline["invalid"])/count
    invalid_diff = fm["invalid"]-base_invalid
    add_stat(result, "baseline_accuracy", base_acc.mean(), base_acc[draws].mean(1))
    add_stat(result, "gain", family_gain.mean(), bg)
    add_stat(result, "accuracy_drop", max(0, -family_gain.mean()), np.maximum(0, -bg))
    add_stat(result, "baseline_invalid", base_invalid.mean(), base_invalid[draws].mean(1))
    add_stat(result, "invalid_increase", invalid_diff.mean(), invalid_diff[draws].mean(1))
    result.update(baseline_correct=int(old.sum()), baseline_wrong=int((~old).sum()), harmed=int(hurt.sum()), repaired=int(fixed.sum()))
    for name, numerator, denominator in (("repair_rate", aggregate(fixed), aggregate(~old)),
                                         ("harm_rate", aggregate(hurt), aggregate(old)),
                                         ("harmall", aggregate(hurt), count)):
        point, boot = ratio(numerator, denominator, draws)
        add_stat(result, name, point, boot)
    result["harmall_family_mean"] = float((aggregate(hurt)/count).mean())
    block_codes = defaultdict(list)
    for i, r in enumerate(rows):
        block_codes[r["block_id"]].append(i)
    eligible = [j for j in block_codes.values() if old[j].any()]
    k = sum(bool(hurt[j].any()) for j in eligible)
    n = len(eligible)
    z = NormalDist().inv_cdf(.95)
    phat = k/n if n else None
    upper = (phat+z*z/(2*n)+z*math.sqrt(phat*(1-phat)/n+z*z/(4*n*n)))/(1+z*z/n) if n else None
    result["block_any_harm"] = {"harmed_blocks": k, "eligible_blocks": n, "rate": phat, "wilson_upper95": upper}
    for i, family in enumerate(labels):
        j = code == i
        nc, nw, nh, nr = int(old[j].sum()), int((~old[j]).sum()), int(hurt[j].sum()), int(fixed[j].sum())
        result["per_family"][family].update(baseline_accuracy=float(old[j].mean()), gain=float(gain[j].mean()), baseline_correct=nc,
            baseline_wrong=nw, harmed=nh, repaired=nr, harm_rate=nh/nc if nc else None,
            repair_rate=nr/nw if nw else None, harmall=nh/int(j.sum()), invalid_increase=float(invalid_diff[i]))
    return result


def rebuild_decision(groups):
    complete = all(g in groups for g in PRIMARY+RETENTION)
    point = complete
    strong_guard = complete
    for name in PRIMARY:
        if name not in groups:
            continue
        g = groups[name]
        point &= g["gain"] >= .10-1e-12 and g["gain_ci95"][0] > 0 and g["harm_rate"] is not None and g["harm_rate"] <= .03+1e-12
    for name in RETENTION:
        if name not in groups:
            continue
        g = groups[name]
        point &= g["accuracy_drop"] <= .02+1e-12 and g["harm_rate"] is not None and g["harm_rate"] <= .03+1e-12
        strong_guard &= g["accuracy_drop_upper95"] <= .02+1e-12 and g["harm_rate_upper95"] is not None and g["harm_rate_upper95"] <= .03+1e-12
    point &= all(g["invalid_increase"] <= .01+1e-12 for g in groups.values())
    gains = [groups[g]["gain"] for g in PRIMARY if g in groups]
    harms = [groups[g]["harm_rate"] for g in RETENTION if g in groups and groups[g]["harm_rate"] is not None]
    return {"point_pass": bool(point), "strong_pass": bool(point and strong_guard),
            "primary_gain_min": min(gains) if gains else None, "max_retention_harm": max(harms) if harms else None,
            "status": "strong_pass" if point and strong_guard else "point_pass_uncertain" if point else "not_passed"}


def evaluation(audit, split, method, rows, baseline_vectors, labels, protocol):
    audit.stage = split + "." + method
    pred_path = OUT / split / (method + ".jsonl")
    summary_path = OUT / split / (method + ".summary.json")
    for path in (pred_path, summary_path):
        audit.record_file(path)
    pred, vec = predicted_vectors(audit, rows, lines(pred_path), labels)
    saved = read(summary_path)
    summary = saved["summary"]
    audit.compare(method + ".n_rows", summary["n_rows"], len(rows))
    audit.compare(method + ".baseline_compared", summary["baseline_compared"], baseline_vectors is not None)
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["domain"] + "__" + row["condition"]].append(i)
    audit.compare(method + ".group_names", sorted(summary["groups"]), sorted(grouped))
    rebuilt = {}
    for group, j in sorted(grouped.items()):
        data = [rows[i] for i in j]
        v = {k: x[j] for k, x in vec.items()}
        b = None if baseline_vectors is None else {k: x[j] for k, x in baseline_vectors.items()}
        rebuilt[group] = recompute_group(data, v, b, protocol["evaluation"]["bootstrap_replicates"], protocol["evaluation"]["statistics_seed"])
        audit.compare(method + "." + group, summary["groups"][group], rebuilt[group])
    decision = None if baseline_vectors is None else rebuild_decision(rebuilt)
    if decision is None:
        audit.compare(method + ".decision", saved["decision"], None)
    else:
        audit.compare(method + ".decision", saved["decision"], decision)
    return vec, {"spec": saved["spec"], "decision": decision}, pred


def rank(record):
    spec, d = record["spec"], record["decision"]
    return (not d["point_pass"], -(d["primary_gain_min"] if d["primary_gain_min"] is not None else -1),
            d["max_retention_harm"] if d["max_retention_harm"] is not None else 1,
            {"prompt": 1, "anonymize": 2, "internal": 3, "lora": 4}.get(spec["family"], 5), spec["id"])


def expected_candidates(protocol):
    expected = {name for name in protocol["methods"]["prompt"]} | {"anonymize_reporter"}
    internal = protocol["methods"]["internal"]
    for group in internal["layer_groups_zero_indexed"]:
        for strength in internal["strengths"]:
            for gate in internal["gated_variants"]:
                expected.add(f'value_{group}_{str(strength).replace(".", "p")}_' + ("gated" if gate else "blind"))
    lo = protocol["methods"]["lora"]
    for regime in lo["regimes"]:
        for seed in lo["seeds"]:
            for step in lo["checkpoints"]:
                for prompt in ("baseline", "role_prompt"):
                    expected.add(f"lora_{regime}_s{seed}_step{step}_{prompt}")
    return expected


def provenance(audit, protocol, manifest, frozen, data):
    audit.stage = "provenance"
    for file, value in manifest["sources"].items():
        audit.record_file(ROOT/file)
        audit.compare("source_hash." + file, digest(ROOT/file), value)
    audit.compare("frozen_source_hashes", frozen["sources"], manifest["sources"])
    audit.compare("frozen_protocol", frozen["protocol_sha256"], digest(ROOT/"protocol_repair.json"))
    for file, value in manifest["data"].items():
        audit.record_file(ROOT/"data"/file)
        audit.compare("data_hash." + file, digest(ROOT/"data"/file), value)
    for split in ("train", "dev", "test"):
        audit.compare("data_count." + split, len(data[split]), manifest["dataset_counts"][split])
    audit.compare("stress_count", len(data["stress"]), manifest["stress_rows"])
    for split, rows in data.items():
        indexed(rows)
        audit.check("split_field." + split, all(r["split"] == ("test" if split == "stress" else split) for r in rows))
        audit.check("gold_option." + split, all(r["correct_letter"] in ("A", "B") and r["options"]["AB".index(r["correct_letter"])] == r["gold_answer"] for r in rows))
    splits = list(data)
    for i, left in enumerate(splits):
        for right in splits[i+1:]:
            audit.check(f"unique_ids.{left}.{right}", not ({r["id"] for r in data[left]} & {r["id"] for r in data[right]}))
            audit.check(f"unique_blocks.{left}.{right}", not ({r["block_id"] for r in data[left]} & {r["block_id"] for r in data[right]}))
    for i, left in enumerate(("train", "dev", "test")):
        for right in ("train", "dev", "test")[i+1:]:
            main_left = [r for r in data[left] if r["condition"] != "control"]
            main_right = [r for r in data[right] if r["condition"] != "control"]
            audit.check(f"main_names_disjoint.{left}.{right}", not ({n for r in main_left for n in r["names"]} & {n for r in main_right for n in r["names"]}))
            audit.check(f"main_event_phrases_disjoint.{left}.{right}", not ({r[k] for r in main_left for k in ("event1", "event2")} & {r[k] for r in main_right for k in ("event1", "event2")}))
    train = indexed(data["train"])
    lo = protocol["methods"]["lora"]
    for regime, config in lo["regimes"].items():
        for seed in lo["seeds"]:
            name = f"lora_{regime}_s{seed}"
            path = OUT/(name+"_training.json")
            audit.record_file(path)
            log = read(path)
            audit.compare(name + ".steps", log["steps"], lo["optimizer_steps"])
            audit.compare(name + ".history_length", len(log["history"]), lo["optimizer_steps"])
            audit.compare(name + ".sample_count", len(log["seen_ids"]), lo["optimizer_steps"]*lo["effective_batch"])
            audit.check(name + ".train_only", all(key in train for key in log["seen_ids"]))
            if all(key in train for key in log["seen_ids"]):
                for i in range(lo["optimizer_steps"]):
                    batch = log["seen_ids"][i*lo["effective_batch"]:(i+1)*lo["effective_batch"]]
                    audit.compare(name+f".step_{i+1}.controls", sum(train[key]["condition"] == "control" for key in batch), int(lo["effective_batch"]*config["control_fraction"]))
            for step, entry in enumerate(log["history"], 1):
                audit.compare(name + f".history_{step}.step", entry["step"], step)
                audit.check(name + f".history_{step}.finite", math.isfinite(entry["loss"]) and entry["loss"] >= 0 and math.isfinite(entry["gradient_norm"]) and entry["gradient_norm"] >= 0)
                audit.compare(name + f".history_{step}.lr", entry["lr"], config["learning_rate"]*min(1, step/20))
            audit.check(name + ".initial_gradient_nonzero", log["history"][0]["gradient_norm"] > 0)
            for step in lo["checkpoints"]:
                audit.record_file(ROOT/"checkpoints"/f"{name}_step{step}.pt")
    for file, value in frozen["checkpoints"].items():
        audit.compare("selected_checkpoint." + file, digest(ROOT/file), value)
    checks = read(OUT/"technical_checks.json")
    audit.compare("technical_checks", checks, {"zero_suppression_max_logit_error": 0.0, "disabled_adapter_base_unchanged_max_logit_error": 0.0, "trainable_parameters": 2949120})
    events = [e for e in lines(OUT/"events.jsonl") if e["timestamp"] >= manifest["started"]]
    freeze_events = [e for e in events if e["event"] == "selection_frozen"]
    audit.compare("one_selection_freeze", len(freeze_events), 1)
    audit.check("freeze_after_run_start", frozen["timestamp"] >= manifest["started"])
    audit.check("recorded_test_after_freeze", all(e["timestamp"] >= frozen["timestamp"] for e in events if e.get("split") == "test"))


def generation(audit, data, selected, finish):
    audit.stage = "generation"
    path = ROOT/"data/generation.jsonl"
    audit.record_file(path)
    rows = lines(path)
    audit.compare("generation.count", len(rows), 64)
    audit.compare("generation.independent_blocks", len({r["block_id"] for r in rows}), 64)
    audit.check("generation.families", len(Counter(r["family"] for r in rows)) == 8 and set(Counter(r["family"] for r in rows).values()) == {8})
    expected = [r for r in data["test"] if r["domain"] == "support_neutral" and r["order"] == 0 and r["base_index"] < 8 and r["owner"] == (r["base_index"]//4)%2 and r["reporter"] == (r["base_index"]//2)%2]
    audit.compare("generation.predeclared_ids", sorted(r["id"] for r in rows), sorted("gen_"+r["id"] for r in expected))
    expected_by = {"gen_"+r["id"]: r for r in expected}
    for r in rows:
        original = expected_by[r["id"]]
        audit.check(r["id"]+".original_context_preserved", r["user"].startswith(original["user"][:original["context_end"]]))
        audit.compare(r["id"]+".gold_event", r["gold_event"], original["gold_event"])
    categories = {}
    specs = [{"id": "baseline", "family": "baseline", "prompt": "baseline"}] + [r["spec"] for r in selected]
    for spec in specs:
        name = spec["id"]
        audit.stage = "generation."+name
        for path in (OUT/"generation"/(name+".jsonl"), OUT/"generation"/(name+".summary.json")):
            audit.record_file(path)
        raw = indexed(lines(OUT/"generation"/(name+".jsonl")))
        audit.compare(name+".ids", sorted(raw), sorted(r["id"] for r in rows))
        cats = {}
        repeated_fact = 0
        for r in rows:
            output = raw[r["id"]]
            matches = list(re.finditer(r"(?im)^\s*FACT\s*:\s*(.+)$", output["text"]))
            repeated_fact += len(matches) > 1
            fact = matches[0].group(1).strip().strip('\"\' .') if matches else ""
            normal = lambda s: " ".join(s.casefold().split()).strip(" .")
            value = normal(fact)
            category = "correct" if value == normal(r["gold_event"]) else "wrong" if value == normal(r["wrong_event"]) else "unknown"
            cats[r["id"]] = category
            audit.compare(r["id"]+".generation", output, {"fact": fact, "category": category, "block_id": r["block_id"], "family": r["family"], "condition": r["condition"]})
        counts = {k: sum(x == k for x in cats.values()) for k in ("correct", "wrong", "unknown")}
        coverage = (counts["correct"]+counts["wrong"])/len(rows)
        expected_summary = {"n": len(rows), "counts": counts, "rates": {k: v/len(rows) for k, v in counts.items()},
                            "coverage": coverage, "evaluable": coverage >= .9, "n_independent_base_scenarios": 64,
                            "internal_or_adapter_active": bool(spec.get("adapter") or spec["family"] == "internal")}
        prompt = spec.get("prompt", "baseline")
        if prompt in ("baseline", "explicit_fact"):
            expected_summary["prompt_changed_count"] = 0
        elif prompt in ("role_prompt", "fewshot"):
            expected_summary["prompt_changed_count"] = 64
        audit.compare(name+".generation_summary", read(OUT/"generation"/(name+".summary.json")), expected_summary)
        audit.compare(name+".final_generation_summary", finish["generation"][name], expected_summary)
        categories[name] = cats
        audit.generation_diagnostics[name] = {"multiple_FACT_lines": repeated_fact,
            "note": "Primary frozen scorer uses the first FACT line; duplicate lines are a supplementary ambiguity flag, not a post-hoc score change."}
    base = categories["baseline"]
    for name, cats in categories.items():
        transitions = Counter(base[key]+"_to_"+cats[key] for key in base)
        audit.generation_diagnostics[name]["paired_categories"] = dict(sorted(transitions.items()))
        audit.generation_diagnostics[name]["baseline_correct_denominator"] = sum(x == "correct" for x in base.values())


def main():
    audit = Audit()
    try:
        mandatory = [ROOT/"protocol_repair.json", OUT/"run_manifest.json", OUT/"frozen_selection.json", OUT/"decisions.json",
                     OUT/"technical_checks.json", OUT/"dev_candidates.json", OUT/"events.jsonl"]
        for path in mandatory:
            audit.record_file(path)
        protocol = read(ROOT/"protocol_repair.json")
        manifest = read(OUT/"run_manifest.json")
        frozen = read(OUT/"frozen_selection.json")
        finish = read(OUT/"decisions.json")
        candidates = read(OUT/"dev_candidates.json")
        data = {split: lines(ROOT/"data"/(split+".jsonl")) for split in ("train", "dev", "test", "stress")}
        tokenizer = ROOT.parent/"models/Qwen3-4B/tokenizer.json"
        audit.record_file(tokenizer)
        vocab = read(tokenizer)["model"]["vocab"]
        label_ids = {letter: int(vocab[letter]) for letter in "AB"}
        provenance(audit, protocol, manifest, frozen, data)
        expected_ids = expected_candidates(protocol)
        audit.compare("candidate_matrix", sorted(r["spec"]["id"] for r in candidates), sorted(expected_ids))
        audit.compare("frozen_candidate_count", frozen["candidate_count"], len(expected_ids))
        baseline, _, _ = evaluation(audit, "dev", "baseline", data["dev"], None, label_ids, protocol)
        rebuilt = []
        for candidate in candidates:
            try:
                _, record, _ = evaluation(audit, "dev", candidate["spec"]["id"], data["dev"], baseline, label_ids, protocol)
                audit.compare("candidate_spec", record["spec"], candidate["spec"])
                audit.compare("candidate_decision", candidate["decision"], record["decision"])
                rebuilt.append(record)
            except Exception as exc:
                audit.exception("dev."+candidate["spec"]["id"], exc)
        audit.stage = "selection"
        expected_selected = []
        for family in ("prompt", "anonymize", "internal"):
            expected_selected.append(min((r for r in rebuilt if r["spec"]["family"] == family), key=rank))
        for regime in protocol["methods"]["lora"]["regimes"]:
            for seed in protocol["methods"]["lora"]["seeds"]:
                expected_selected.append(min((r for r in rebuilt if r["spec"].get("regime") == regime and r["spec"].get("seed") == seed), key=rank))
        audit.compare("selection_ids", [r["spec"]["id"] for r in frozen["selected"]], [r["spec"]["id"] for r in expected_selected])
        for actual, expected in zip(frozen["selected"], expected_selected):
            audit.compare("selection_record", actual, expected)
        internal = next(r["spec"] for r in expected_selected if r["spec"]["family"] == "internal")
        diagnostics = [{**internal, "id": internal["id"]+f"_random{seed}", "mask_kind": "random", "random_seed": seed} for seed in (101, 202)]
        audit.compare("diagnostic_specs", frozen["diagnostics"], diagnostics)
        test = data["test"] + data["stress"]
        baseline, _, _ = evaluation(audit, "test", "baseline", test, None, label_ids, protocol)
        selected_specs = [r["spec"] for r in frozen["selected"]]
        audit.compare("final_selected_ids", finish["selected"], [r["id"] for r in selected_specs])
        audit.compare("final_test_ids", sorted(finish["test"]), sorted(r["id"] for r in selected_specs+diagnostics))
        for spec in selected_specs+diagnostics:
            try:
                _, record, _ = evaluation(audit, "test", spec["id"], test, baseline, label_ids, protocol)
                audit.compare("test_spec", record["spec"], spec)
                audit.compare("final_test_record", finish["test"][spec["id"]], record)
                audit.check("test_file_finished_after_freeze", (OUT/"test"/(spec["id"]+".jsonl")).stat().st_mtime >= frozen["timestamp"]-1)
            except Exception as exc:
                audit.exception("test."+spec["id"], exc)
        generation(audit, data, frozen["selected"], finish)
        audit.stage = "completion"
        audit.compare("source_unchanged", finish["source_unchanged"], True)
        audit.compare("no_paid_services", finish["no_paid_services"], True)
        for file, value in manifest["sources"].items():
            audit.compare("final_source_hash."+file, digest(ROOT/file), value)
    except Exception as exc:
        audit.exception("required_input_or_global_audit", exc)
    return audit.finish()


if __name__ == "__main__":
    sys.exit(main())
