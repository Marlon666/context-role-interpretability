"""Independent CPU audit of role readout and counterfactual interventions.

No imports from dataset_roles, engine, or run_roles. Torch is used only for
CPU tensor deserialization and saved linear-map evaluation. No model loads.
"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
ROLES = ("owner", "reporter")
METHODS = ("probe_subspace", "random_rank_matched_101", "random_rank_matched_202", "shuffled_probe_rank_matched", "same_role_donor", "full_vector")
DRAW_CACHE = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0; self.failures = []; self.failed = 0; self.hashes = {}; self.missing = []; self.derived = {}
    def check(self, name, condition, **details):
        self.checks += 1
        if not condition:
            self.failed += 1
            if len(self.failures) < 100: self.failures.append({"check": name, **details})
    def compare(self, name, actual, expected, tol=1e-8):
        if isinstance(expected, dict):
            self.check(name+".mapping", isinstance(actual, dict))
            if not isinstance(actual, dict): return
            for key, value in expected.items():
                self.check(name+"."+str(key)+".present", key in actual)
                if key in actual: self.compare(name+"."+str(key), actual[key], value, tol)
        elif isinstance(expected, (list, tuple)):
            self.check(name+".length", isinstance(actual, (list, tuple)) and len(actual) == len(expected))
            if isinstance(actual, (list, tuple)) and len(actual) == len(expected):
                for i, (left, right) in enumerate(zip(actual, expected)): self.compare(name+"["+str(i)+"]", left, right, tol)
        elif isinstance(expected, (float, np.floating)):
            self.check(name, isinstance(actual, (int, float)) and math.isfinite(actual) and abs(actual-float(expected)) <= tol, actual=actual, expected=float(expected))
        else: self.check(name, actual == expected, actual=actual, expected=expected)
    def read(self, path, kind="json"):
        path = Path(path)
        if not path.is_file(): self.missing.append(str(path)); raise FileNotFoundError(str(path))
        self.hashes[str(path)] = digest(path)
        if kind == "torch": return torch.load(path, map_location="cpu", weights_only=True)
        text = path.read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()] if kind == "rows" else json.loads(text)
    def finish(self):
        ok = self.checks > 0 and self.failed == 0 and not self.missing
        report = {"status": "PASS" if ok else "FAIL", "passed": ok, "checks": self.checks,
            "failed_checks": self.failed, "failures": self.failures, "missing_inputs": self.missing,
            "input_sha256": self.hashes, "derived": self.derived,
            "verifier_sha256": digest(__file__), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "runtime": "CPU only; standard library, NumPy, tokenizers, CPU Torch deserialization/linear maps; no experiment modules or model loading",
            "limitations": [
                "Recomputes saved observations and readout maps; GPU activations and model inference are not independently replayed.",
                "Full-vocabulary argmax is checked against saved token IDs, not rebuilt from a saved full vocabulary distribution.",
                "Saved selected ridge coefficients are checked against their normal equations and development predictions; unselected regularization curve points are not independently refitted.",
                "Only four held-out grammar families: intervals condition on this narrow template and name/event construction.",
                "The last decoder-block output at a context position cannot influence later-token answers in the same forward pass. This audit requires actual causal candidates to exclude layer 36; the frozen prospective band definition should be corrected in a future study.",
                "Same-role donors change the other role and are a specificity control, not an unchanged-full-graph donor.",
                "Cached-versus-actual and BF16 projection errors are recorded diagnostics; their saved norms do not independently reconstruct every live patch tensor.",
                "The 5pp/10pp/5% continuation tolerances are project screening choices, not publication guarantees.",
                "Harm gates use the upper endpoint of a two-sided 95% interval (97.5th percentile), not the one-sided 95th percentile."]}
        OUT.mkdir(parents=True, exist_ok=True)
        destination = OUT/"verification_roles.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"status": report["status"], "checks": self.checks, "failed": self.failed, "missing": len(self.missing), "report": str(destination)}, ensure_ascii=False))
        return 2 if self.missing else 0 if ok else 1


def question(context, role, order):
    slots = [(order+i) % 3 for i in range(3)]
    text = "Who experienced the event described above?" if role == "owner" else "Who reported the event described above?"
    user = context["user_prefix"]+text+"\n\n"+"\n".join(letter+". "+context["roster"][slot] for letter, slot in zip("ABC", slots))+"\n\nAnswer only A, B, or C."
    return {**context, "id":context["id"]+"_"+role+"_a"+str(order), "context_id":context["id"],
        "role":role, "question_role":role, "order":order, "option_slots":slots, "user":user,
        "correct_letter":"ABC"[slots.index(context[role+"_slot"])]}


def intervention_rows(contexts, target_role, orders, same_role=False):
    grids = defaultdict(dict)
    for c in contexts: grids[c["block_id"]][(c["owner_slot"], c["reporter_slot"])] = c
    other = "reporter" if target_role == "owner" else "owner"
    result = []
    for block, grid in sorted(grids.items()):
        for key, original_donor in sorted(grid.items()):
            after = original_donor[target_role+"_slot"]
            for before in range(3):
                if before == after: continue
                fixed = original_donor[other+"_slot"]
                recipient = grid[(before, fixed) if target_role == "owner" else (fixed, before)]
                donor = original_donor
                if same_role:
                    changed_other = (fixed+after-before) % 3
                    donor = grid[(before, changed_other) if target_role == "owner" else (changed_other, before)]
                pid = block+"_"+target_role+"_"+str(after)+"to"+str(before)+"_fixed"+other+str(fixed)
                for order in orders:
                    for asked in ROLES:
                        row = question(recipient, asked, order)
                        original_letter = row["correct_letter"]
                        expected = after if asked == target_role and not same_role else recipient[asked+"_slot"]
                        row.update(id=pid+"_a"+str(order)+"_"+asked, pair_id=pid+"_a"+str(order),
                            donor_context_id=donor["id"], target_role=target_role, original_letter=original_letter,
                            correct_letter="ABC"[row["option_slots"].index(expected)], target_before=before, target_after=after)
                        result.append(row)
    return result


def bootstrap(records, numerator, denominator=None):
    cells = defaultdict(lambda: np.zeros(2)); families = {}
    for row in records:
        block = row["block_id"]; families[block] = row["family"]
        cells[block] += [float(numerator(row)), float(denominator(row)) if denominator else 1.]
    blocks = sorted(cells); total = np.sum(list(cells.values()), axis=0) if cells else np.zeros(2)
    if total[1] == 0:
        return {"estimate":None, "ci95":[None,None], "numerator":float(total[0]), "denominator":float(total[1]), "bases":len(blocks)}
    unique = sorted(set(families.values()))
    key = tuple((block, families[block]) for block in blocks)
    if key not in DRAW_CACHE:
        groups = [np.array([i for i, b in enumerate(blocks) if families[b] == family]) for family in unique]
        weights = np.zeros((5000, len(blocks)), dtype=np.int16)
        rng = np.random.default_rng(20261031)
        for draw in range(5000):
            for family_index in rng.integers(len(groups), size=len(groups)):
                group = groups[family_index]
                selection = group[rng.integers(len(group), size=len(group))]
                np.add.at(weights[draw], selection, 1)
        DRAW_CACHE[key] = weights
    samples = DRAW_CACHE[key] @ np.array([cells[block] for block in blocks])
    valid = samples[:, 1] > 0
    ratios = samples[valid, 0]/samples[valid, 1]
    return {"estimate":float(total[0]/total[1]), "ci95":np.quantile(ratios,[.025,.975]).tolist(),
        "numerator":float(total[0]), "denominator":float(total[1]), "bases":len(blocks), "families":len(unique)}


def check_predictions(audit, raw, rows, name):
    by = {p["id"]:p for p in raw}
    audit.check(name+".unique_complete_ids", len(by) == len(raw) == len(rows) and set(by) == {r["id"] for r in rows})
    for row in rows:
        pred = by[row["id"]]; logits = pred["logits"]
        choice = {32:"A",33:"B",34:"C"}.get(pred["top_token_id"], "other")
        tie = logits.count(max(logits)) > 1
        expected = {"pred":choice, "conditional_pred":"ABC"[int(np.argmax(logits))], "tie":tie,
            "invalid":choice == "other", "correct":choice == row["correct_letter"] and not tie,
            "expected_letter":row["correct_letter"], "context_id":row["context_id"],
            "block_id":row["block_id"], "question_role":row["role"], "order":row["order"]}
        for key in ("pair_id","donor_context_id","target_role","target_before","target_after"):
            if key in row: expected[key] = row[key]
        audit.compare(name+"."+row["id"], pred, expected)
        audit.check(name+".finite."+row["id"], len(logits) == 3 and all(math.isfinite(v) for v in logits) and 0 <= pred["candidate_mass"] <= 1+1e-5)
        if choice != "other": audit.check(name+".candidate_top_consistency."+row["id"], logits["ABC".index(choice)] == max(logits))
    return by


def pair_records(raw, rows, baseline, contexts, lengths):
    ci = {c["id"]:c for c in contexts}; by = {r["id"]:r for r in rows}; grouped = defaultdict(dict)
    for pred in raw: grouped[pred["pair_id"]][pred["question_role"]] = pred
    result = []
    for pid, both in grouped.items():
        pred = next(iter(both.values())); row = by[pred["id"]]
        targeted = row["target_role"]; other = "reporter" if targeted == "owner" else "owner"
        recipient, donor = ci[row["context_id"]], ci[row["donor_context_id"]]
        original = [baseline[question(recipient, role, row["order"])["id"]] for role in ROLES]
        donor_preds = [baseline[question(donor, role, row["order"])["id"]] for role in ROLES]
        other_base = baseline[question(recipient, other, row["order"])["id"]]
        result.append({"pair_id":pid, "block_id":row["block_id"], "family":recipient["family"], "order":row["order"],
            "target_role":targeted, "target_before":row["target_before"], "target_after":row["target_after"],
            "condition":recipient["condition"], "recipient_both_correct":all(p["correct"] for p in original),
            "eligible":all(p["correct"] for p in original+donor_preds),
            "token_length_matched":lengths[recipient["id"]] == lengths[donor["id"]],
            "target_correct":both[targeted]["correct"], "untouched_correct":both[other]["correct"],
            "joint_correct":all(p["correct"] for p in both.values()),
            "untouched_baseline_correct":other_base["correct"], "untouched_harm":other_base["correct"] and not both[other]["correct"],
            "recipient_joint_harm":all(p["correct"] for p in original) and not all(p["correct"] for p in both.values()),
            "invalid":any(p["invalid"] for p in both.values()), "target_prediction":both[targeted]["pred"], "untouched_prediction":both[other]["pred"],
            "delta_norm":float(np.mean([p.get("delta_norm",0) for p in both.values()])),
            "actual_delta_norm":float(np.mean([p.get("actual_delta_norm",0) for p in both.values()]))})
    return result


def pair_summary(pairs):
    result = {}
    for group, selected in (("all",pairs),("baseline_four_answers_correct",[p for p in pairs if p["eligible"]])):
        result[group] = {metric:bootstrap(selected, lambda r,m=metric:r[m]) for metric in ("target_correct","untouched_correct","joint_correct","invalid")}
        result[group]["untouched_harm"] = bootstrap(selected,lambda r:r["untouched_harm"],lambda r:r["untouched_baseline_correct"])
        result[group]["mean_delta_norm"] = float(np.mean([p["delta_norm"] for p in selected])) if selected else None
    for field in ("family","order","condition","token_length_matched"):
        result["by_"+field] = {}
        for value in sorted({p[field] for p in pairs}):
            pp = [p for p in pairs if p[field] == value]
            result["by_"+field][str(value)] = {"n":len(pp),"joint":float(np.mean([p["joint_correct"] for p in pp])),
                "target":float(np.mean([p["target_correct"] for p in pp])),"untouched":float(np.mean([p["untouched_correct"] for p in pp]))}
    result["directions"] = {str(a)+"to"+str(b):float(np.mean([p["joint_correct"] for p in pairs if p["target_before"] == a and p["target_after"] == b])) for a in range(3) for b in range(3) if a != b}
    return result


def check_contexts(audit, contexts, lengths):
    # Tokenizer only: no pretrained model class is instantiated.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT.parent/"models/Qwen3-4B",local_files_only=True,padding_side="left")
    audit.check("label_token_ids", [tokenizer.encode(c,add_special_tokens=False) for c in "ABC"] == [[32],[33],[34]])
    vocab_sets = {}; all_ids = set(); token_counts = {}; wordbag_checks = 0
    for split, expected_bases in (("train",96),("dev",24),("test",40)):
        cc = contexts[split]; grid = defaultdict(dict)
        audit.compare(split+".contexts",len(cc),9*expected_bases)
        for c in cc:
            audit.check(c["id"]+".unique",c["id"] not in all_ids); all_ids.add(c["id"])
            grid[c["block_id"]][(c["owner_slot"],c["reporter_slot"])] = c
            audit.check(c["id"]+".role_labels",all(c[role+"_name"] == c["roster"][c[role+"_slot"]] for role in ROLES))
            audit.check(c["id"]+".roster_distinct",len(c["roster"]) == len(set(c["roster"])) == 3)
            audit.check(c["id"]+".fixed_end",c["user_prefix"][:c["context_end"]].endswith("End of account.") and c["user_prefix"][c["context_end"]:] == "\n\n" and c["question_start"] == c["context_end"]+2)
            for role in ROLES:
                a,b = c[role+"_span"]
                audit.compare(c["id"]+"."+role+"_span",c["user_prefix"][a:b],c[role+"_name"])
            for slot,(a,b) in enumerate(c["roster_spans"]): audit.compare(c["id"]+".roster_span",c["user_prefix"][a:b],c["roster"][slot])
            reference = None
            for role in ROLES:
                for order in range(3):
                    row = question(c,role,order)
                    text = tokenizer.apply_chat_template([{"role":"user","content":row["user"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    encoded = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
                    start = text.index(row["user"]); point = start+c["context_end"]-1
                    hits = [i for i,(a,b) in enumerate(encoded["offset_mapping"]) if a <= point < b]
                    audit.check(row["id"]+".unique_readout_token",len(hits)==1)
                    pos = hits[0]; stop = encoded["offset_mapping"][pos][1]
                    audit.check(row["id"]+".question_and_options_excluded",stop <= start+c["question_start"])
                    prefix = encoded["input_ids"][:pos+1]
                    if reference is None: reference = prefix
                    audit.check(row["id"]+".identical_prefix",prefix == reference)
            token_counts[c["id"]] = len(reference)
            audit.compare(c["id"]+".saved_token_length",lengths[c["id"]],len(reference))
        audit.compare(split+".bases",len(grid),expected_bases)
        for block, cells in grid.items():
            audit.check(block+".full_independent_factorial",set(cells)=={(o,r) for o in range(3) for r in range(3)})
            audit.check(block+".roster_event_fixed",len({(tuple(c["roster"]),c["event"],c["family"]) for c in cells.values()})==1)
            for (owner,reporter), c in cells.items():
                if owner < reporter:
                    other = cells[(reporter,owner)]
                    audit.check(block+".wordbag_swap",Counter(re.findall(r"\w+|[^\w\s]",c["user_prefix"])) == Counter(re.findall(r"\w+|[^\w\s]",other["user_prefix"])))
                    wordbag_checks += 1
        vocab_sets[split] = ({n for c in cc for n in c["roster"]},{c["event"] for c in cc},{c["family"] for c in cc})
    for i,left in enumerate(("train","dev","test")):
        for right in ("train","dev","test")[i+1:]:
            for kind,ix in (("names",0),("events",1),("families",2)): audit.check(left+right+".disjoint_"+kind,not vocab_sets[left][ix]&vocab_sets[right][ix])
    audit.derived["same_wordbag_context_pairs_checked"] = wordbag_checks


def probe_checks(audit, contexts, features, probes, curves, selection):
    true = {role:np.array([c[role+"_slot"] for c in contexts["train"]]) for role in ROLES}
    dev_labels = {role:np.array([c[role+"_slot"] for c in contexts["dev"]]) for role in ROLES}
    audit.derived["actual_candidate_layers"] = selection["band_candidates"]
    audit.derived["headline_layers"] = selection["headline"]
    for split, stored in features.items():
        audit.compare(split+".activation_ids",stored["ids"],[c["id"] for c in contexts[split]])
        audit.check(split+".activation_shape",stored["h"].shape[:2] == (len(contexts[split]),37) and stored["mean"].shape == stored["h"][:,0].shape)
        audit.check(split+".finite_activations",bool(torch.isfinite(stored["h"]).all() and torch.isfinite(stored["mean"]).all()))
    for role in ROLES:
        shuffled_labels = true[role].copy(); rng = np.random.default_rng(913)
        for start in range(0,len(shuffled_labels),9): shuffled_labels[start:start+9] = rng.permutation(shuffled_labels[start:start+9])
        dev_accs = {}
        models = [("probe",layer,model,true[role]) for layer,model in probes["probes"][role].items()]
        models += [("shuffled",layer,model,shuffled_labels) for layer,model in probes["shuffled"][role].items()]
        models += [("input_mean",None,probes["mean_probes"][role],true[role])]
        for kind,layer,model,labels in models:
            name = role+"."+kind+"."+str(layer)
            train_x = features["train"]["mean"] if layer is None else features["train"]["h"][:,layer]
            dev_x = features["dev"]["mean"] if layer is None else features["dev"]["h"][:,layer]
            pred = (dev_x.float()@model["w"].float()+model["b"].float()).argmax(-1).numpy()
            accuracy = float(np.mean(pred == dev_labels[role]))
            audit.compare(name+".saved_development_accuracy",model["dev_accuracy"],accuracy)
            # Check the independently derived normal equation in raw coordinates.
            x = train_x.double().numpy(); w = model["w"].double().numpy(); b = model["b"].double().numpy()
            center = x.mean(0); xc = x-center; scale2 = max(float(np.mean(xc*xc)),1e-16)
            y = np.eye(3)[labels]; prior = y.mean(0); yc = y-prior
            residual = xc.T@(xc@w-yc)+len(x)*model["alpha"]*scale2*w
            relative = float(np.linalg.norm(residual)/(np.linalg.norm(xc.T@yc)+1e-12))
            audit.check(name+".ridge_normal_equation",relative < 5e-4,relative_residual=relative)
            audit.check(name+".raw_coordinate_intercept",np.allclose(b,prior-center@w,atol=2e-5,rtol=1e-4))
            audit.check(name+".class_centered",np.max(np.abs(w.sum(1)))<1e-5)
            if kind == "probe":
                dev_accs[layer] = accuracy
                saved_curve = curves[role][str(layer)]
                winner = max(saved_curve,key=lambda item:(item["dev_accuracy"],-item["alpha"]))
                audit.compare(name+".lambda_selection",model["alpha"],winner["alpha"])
                audit.compare(name+".curve_selected_accuracy",winner["dev_accuracy"],accuracy)
        headline = max(range(1,37),key=lambda layer:(dev_accs[layer],-layer))
        candidates = [max(range(a,b),key=lambda layer:(dev_accs[layer],-layer)) for a,b in ((1,13),(13,25),(25,37))]
        audit.compare(role+".headline_selection",selection["headline"][role],headline)
        audit.compare(role+".band_selection",selection["band_candidates"][role],candidates)
        audit.check(role+".actual_causal_candidates_before_last_block",all(0 < layer < 36 for layer in candidates))


def readout_checks(audit, contexts, features, probes, selection, baseline, raw, saved):
    all_expected = []; derived_strata = {}; per_family = {}; extra_contrasts = {}
    for role in ROLES:
        layer = selection["headline"][role]
        models = {"probe":(probes["probes"][role][layer],features["test"]["h"][:,layer]),
            "shuffled":(probes["shuffled"][role][layer],features["test"]["h"][:,layer]),
            "input_mean":(probes["mean_probes"][role],features["test"]["mean"])}
        predictions = {key:(x.float()@model["w"].float()+model["b"].float()).argmax(-1).tolist() for key,(model,x) in models.items()}
        records = []
        for i,c in enumerate(contexts):
            values = [baseline[question(c,role,order)["id"]]["correct"] for order in range(3)]
            records.append({"context_id":c["id"],"block_id":c["block_id"],"family":c["family"],"role":role,"layer":layer,
                "gold":c[role+"_slot"],"condition":c["condition"],"model_correct_orders":sum(values),
                **{key:pred[i] == c[role+"_slot"] for key,pred in predictions.items()},
                "predictions":{key:pred[i] for key,pred in predictions.items()}})
        all_expected += records
        expected = {name:bootstrap(records,lambda r,n=name:r[n]) for name in models}
        expected["contrasts"] = {name:bootstrap(records,lambda r,n=name:float(r["probe"])-(1/3 if n=="chance" else float(r[n]))) for name in ("chance","shuffled","input_mean")}
        expected["by_model_accuracy"] = {str(k):{name:bootstrap([r for r in records if r["model_correct_orders"]==k],lambda r,n=name:r[n]) for name in models} for k in range(4)}
        grid = {(c["block_id"],c["owner_slot"],c["reporter_slot"]):c for c in contexts}; ri = {r["context_id"]:r for r in records}; pairs = []
        for c in contexts:
            if c["owner_slot"] >= c["reporter_slot"]: continue
            opposite = grid[(c["block_id"],c["reporter_slot"],c["owner_slot"])]
            left,right = ri[c["id"]],ri[opposite["id"]]
            pairs.append({"block_id":c["block_id"],"family":c["family"],**{name:left[name] and right[name] for name in models}})
        expected["same_word_bag_pair_both_correct"] = {name:bootstrap(pairs,lambda r,n=name:r[n]) for name in models}
        extra_contrasts[role] = {name:bootstrap(pairs,lambda r,n=name:float(r["probe"])-float(r[n])) for name in ("input_mean","shuffled")}
        expected["screening_pass"] = all(s["ci95"][0]>0 for s in expected["contrasts"].values()) and min(expected["contrasts"][n]["estimate"] for n in ("shuffled","input_mean"))>=.05
        audit.compare(role+".readout_summary",saved[role],expected)
        derived_strata[role] = {str(k):{"n_contexts":sum(r["model_correct_orders"]==k for r in records),
            **{name:{"correct":sum(r[name] for r in records if r["model_correct_orders"]==k),"metric":expected["by_model_accuracy"][str(k)][name]} for name in models}} for k in range(4)}
        per_family[role] = {str(f):{"n":len(rr),**{name:float(np.mean([r[name] for r in rr])) for name in models}} for f in sorted({r["family"] for r in records}) for rr in [[r for r in records if r["family"]==f]]}
    audit.compare("all_saved_readout_predictions",raw,all_expected)
    audit.derived.update(readout_by_model_correct_orders=derived_strata,readout_by_family=per_family,
        same_wordbag_probe_advantage=extra_contrasts,
        same_word_bag_pair_both_correct={role:saved[role]["same_word_bag_pair_both_correct"] for role in ROLES})


def main():
    audit = Audit()
    try:
        protocol = audit.read(ROOT/"protocol.json")
        registration = audit.read(OUT/"preregistration.json")
        final = audit.read(OUT/"summary.json")
        integrity = audit.read(OUT/"integrity.json")
        status = audit.read(OUT/"status.json")
        audit.compare("run_complete",status["event"],"complete")
        audit.compare("no_outputs_at_freeze",registration["model_outputs_exist"],False)
        audit.compare("primary_role",registration["primary_role"],"owner")
        for name,expected in registration["sources"].items():
            audit.hashes[str(ROOT/name)] = digest(ROOT/name)
            audit.compare("frozen_source."+name,digest(ROOT/name),expected)
        contexts = {split:audit.read(ROOT/"data"/(split+"_contexts.jsonl"),"rows") for split in ("train","dev","test")}
        for split,expected in registration["data"].items(): audit.compare(split+".data_hash",digest(ROOT/"data"/(split+"_contexts.jsonl")),expected)
        lengths = audit.read(OUT/"context_token_lengths.json")
        check_contexts(audit,contexts,lengths)
        selection = audit.read(OUT/"probe_selection.json")
        causal_selection = audit.read(OUT/"causal_selection.json")
        curves = audit.read(OUT/"probe_dev_curves.json")
        probes = audit.read(OUT/"probes.pt","torch")
        features = {split:audit.read(OUT/(split+"_activations.pt"),"torch") for split in contexts}
        probe_checks(audit,contexts,features,probes,curves,selection)
        baseline_rows = {split:[question(c,role,order) for c in contexts[split] for role in ROLES for order in ((0,) if split=="dev" else (0,1,2))] for split in ("dev","test")}
        baseline = {}
        for split in ("dev","test"):
            raw = audit.read(OUT/(split+"_baseline.jsonl"),"rows")
            baseline[split] = check_predictions(audit,raw,baseline_rows[split],split+".baseline")
        baseline_counts = {}
        for role in ROLES:
            pp = [p for p in baseline["test"].values() if p["question_role"]==role]
            baseline_counts[role] = {"n":len(pp),"correct":sum(p["correct"] for p in pp),"wrong":sum(not p["correct"] for p in pp),"ties":sum(p["tie"] for p in pp),"invalid":sum(p["invalid"] for p in pp)}
            audit.compare(role+".final_baseline_accuracy",final["baseline"][role],baseline_counts[role]["correct"]/len(pp))
        audit.derived["baseline_counts_by_role"] = baseline_counts
        events = audit.read(OUT/"events.jsonl","rows")
        locked = next(e["time"] for e in events if e["event"]=="selection_locked")
        audit.check("selection_before_all_test_extractions",all(e["time"]>=locked for e in events if e["event"]=="extract" and e.get("split")=="test"))
        audit.check("test_files_after_selection",all((OUT/name).stat().st_mtime>=locked for name in ("test_activations.pt","test_baseline.jsonl","test_readout.jsonl")))
        for role in ROLES:
            rows = intervention_rows(contexts["dev"],role,(0,)); scores = {}
            for layer in selection["band_candidates"][role]:
                raw = audit.read(OUT/f"dev_{role}_l{layer}.jsonl","rows")
                check_predictions(audit,raw,rows,f"dev.{role}.layer{layer}")
                pairs = pair_records(raw,rows,baseline["dev"],contexts["dev"],lengths)
                scores[layer] = float(np.mean([p["joint_correct"] for p in pairs]))
                audit.compare(role+".dev_joint."+str(layer),causal_selection["dev_joint_accuracy"][role][str(layer)],scores[layer])
            winner = max(scores,key=lambda layer:(scores[layer],-layer))
            audit.compare(role+".causal_selection",causal_selection["layers"][role],winner)
            audit.check(role+".selected_site_has_downstream_layers",1<=winner<36)
            full = audit.read(OUT/f"dev_{role}_full_vector.jsonl","rows")
            check_predictions(audit,full,rows,role+".dev_full_vector")
        audit.derived["selected_layers"] = causal_selection["layers"]
        audit.compare("selected_before_test_flag",causal_selection["test_outputs_exist"],False)
        audit.compare("final_probe_layers",final["probe_layers"],selection["headline"])
        audit.compare("final_causal_layers",final["causal_layers"],causal_selection["layers"])
        readout = audit.read(OUT/"readout_summary.json")
        raw_readout = audit.read(OUT/"test_readout.jsonl","rows")
        readout_checks(audit,contexts["test"],features,probes,selection,baseline["test"],raw_readout,readout)
        audit.compare("final_readout_copy",final["readout"],readout)
        audit.derived["model_error_contexts"] = {role:{"contexts_with_any_wrong_order":sum(r["model_correct_orders"]<3 for r in raw_readout if r["role"]==role),
            "probe_correct_on_those_contexts":sum(r["probe"] and r["model_correct_orders"]<3 for r in raw_readout if r["role"]==role)} for role in ROLES}
        norm_diagnostics = {}; length_diagnostics = {}
        for role in ROLES:
            layer = causal_selection["layers"][role]
            bases = audit.read(OUT/(role+"_intervention_bases.pt"),"torch")
            audit.compare(role+".basis_layer",bases["layer"],layer)
            w = probes["probes"][role][layer]["w"].double().numpy(); w -= w.mean(1,keepdims=True)
            real = bases["bases"]["probe_subspace"].double().numpy(); rank = real.shape[1]
            audit.check(role+".rank_at_most_two",1<=rank<=2)
            for method,u_tensor in bases["bases"].items():
                u = u_tensor.double().numpy()
                audit.check(role+"."+method+".orthonormal_rank",u.shape==real.shape and np.allclose(u.T@u,np.eye(rank),atol=1e-5))
                if method in ("probe_subspace","same_role_donor"):
                    audit.check(role+"."+method+".probe_discriminant_span",np.allclose(u@(u.T@w),w,atol=1e-5,rtol=1e-4))
                if method.startswith("random_rank_matched"):
                    seed = int(method.split("_")[-1]); generator = torch.Generator().manual_seed(seed)
                    expected = torch.linalg.qr(torch.randn(real.shape[0],rank,generator=generator)).Q.double().numpy()
                    audit.check(role+"."+method+".seed_reproduced",np.allclose(u,expected,atol=1e-6))
            rows = intervention_rows(contexts["test"],role,(0,1,2))
            base_cf = []
            for row in rows:
                original = baseline["test"][row["context_id"]+"_"+row["role"]+"_a"+str(row["order"])]
                pred = dict(original)
                pred.update({key:row[key] for key in ("id","pair_id","donor_context_id","target_role","target_before","target_after")})
                pred.update(expected_letter=row["correct_letter"],correct=original["pred"]==row["correct_letter"] and not original["tie"])
                base_cf.append(pred)
            pairs_by_method = {"no_intervention":pair_records(base_cf,rows,baseline["test"],contexts["test"],lengths)}
            result_by_method = {}; summaries = {}
            saved_summary = audit.read(OUT/f"causal_{role}_summary.json")
            for method in METHODS:
                current = intervention_rows(contexts["test"],role,(0,1,2),same_role=True) if method=="same_role_donor" else rows
                raw = audit.read(OUT/f"test_{role}_{method}.jsonl","rows")
                result_by_method[method] = check_predictions(audit,raw,current,f"test.{role}.{method}")
                pairs = pair_records(raw,current,baseline["test"],contexts["test"],lengths)
                saved_pairs = audit.read(OUT/f"test_{role}_{method}_pairs.jsonl","rows")
                audit.compare(role+"."+method+".saved_pairs",saved_pairs,pairs)
                pairs_by_method[method] = pairs
                summaries[method] = pair_summary(pairs)
                audit.compare(role+"."+method+".summary",saved_summary[method],summaries[method])
                for pred in raw:
                    audit.check(role+"."+method+".finite_norms",all(math.isfinite(pred[key]) and pred[key]>=0 for key in ("delta_norm","actual_delta_norm","base_norm","cache_discrepancy_norm")))
                norm_diagnostics[role+"__"+method] = {key:{"mean":float(np.mean([p[key] for p in raw])),"max":max(p[key] for p in raw)} for key in ("delta_norm","actual_delta_norm","cache_discrepancy_norm")}
                if method in ("probe_subspace","same_role_donor"):
                    norm_diagnostics[role+"__"+method].update({key:{"mean":float(np.mean([p[key] for p in raw])),"max":max(p[key] for p in raw)} for key in ("actual_projection_error","actual_probe_score_error")})
            for method in ("random_rank_matched_101","random_rank_matched_202","shuffled_probe_rank_matched"):
                maximum = 0.
                for key,control in result_by_method[method].items():
                    actual = control["delta_norm"]; target = result_by_method["probe_subspace"][key]["delta_norm"]
                    maximum = max(maximum,abs(actual-target))
                    audit.check(role+"."+method+".nominal_norm_matched",abs(actual-target)<=1e-4+1e-4*target)
                norm_diagnostics[role+"__"+method]["max_nominal_norm_matching_absolute_error"] = maximum
            summaries["no_intervention"] = pair_summary(pairs_by_method["no_intervention"])
            audit.compare(role+".no_intervention_summary",saved_summary["no_intervention"],summaries["no_intervention"])
            contrasts = {}; reference = pairs_by_method["probe_subspace"]
            for method in ("random_rank_matched_101","random_rank_matched_202","shuffled_probe_rank_matched","no_intervention","full_vector"):
                other = {p["pair_id"]:p for p in pairs_by_method[method]}
                merged = [{**p,"difference":float(p["joint_correct"])-float(other[p["pair_id"]]["joint_correct"])} for p in reference]
                contrasts[method] = bootstrap(merged,lambda p:p["difference"])
            same_harm = bootstrap(pairs_by_method["same_role_donor"],lambda p:p["recipient_joint_harm"],lambda p:p["recipient_both_correct"])
            harm = summaries["probe_subspace"]["all"]["untouched_harm"]["ci95"][1]
            passed = all(contrasts[m]["estimate"]>=.10 and contrasts[m]["ci95"][0]>0 for m in ("random_rank_matched_101","random_rank_matched_202","shuffled_probe_rank_matched"))
            passed = bool(passed and harm is not None and harm<=.05 and same_harm["ci95"][1] is not None and same_harm["ci95"][1]<=.05)
            summaries["comparisons"] = {"joint_contrasts":contrasts,"same_role_recipient_joint_harm":same_harm,"screening_pass":passed}
            audit.compare(role+".causal_comparisons",saved_summary["comparisons"],summaries["comparisons"])
            audit.compare(role+".final_summary_copy",final["causal"][role],saved_summary)
            length_diagnostics[role] = dict(Counter(str(p["token_length_matched"]) for p in reference))
        audit.derived.update(intervention_numeric_diagnostics=norm_diagnostics,token_length_pair_counts=length_diagnostics)
        self_checks = {}
        for layer in sorted(set(causal_selection["layers"].values())):
            raw = audit.read(OUT/f"test_self_cache_l{layer}.jsonl","rows")
            rows = [{**row,"donor_context_id":row["context_id"]} for row in baseline_rows["test"]]
            by = check_predictions(audit,raw,rows,"self_cache."+str(layer))
            expected = {"changed_predictions":sum(p["pred"]!=baseline["test"][key]["pred"] for key,p in by.items()),
                "changed_correctness":sum(p["correct"]!=baseline["test"][key]["correct"] for key,p in by.items()),
                "max_cache_discrepancy_norm":max(p["cache_discrepancy_norm"] for p in raw),"rows":len(raw)}
            audit.compare("self_cache."+str(layer)+".integrity",integrity["self_cache_checks"][str(layer)],expected)
            self_checks[str(layer)] = expected
        audit.derived["self_cache_boundary_sensitivity"] = self_checks
        audit.compare("integrity_flags",integrity,{"parameter_bytes_unchanged":True,"baseline_replay_identical":True,"replayed_rows":2160,
            "prefix_token_identity_checked":True,"contexts_cached":1440,"all_hooks_removed":True,"source_hashes_unchanged":True})
        audit.check("model_hash_before_after",integrity["model_before"]==integrity["model_after"] and len(integrity["model_before"])==64)
        audit.compare("final_dimensions",final,{"n_test_bases":40,"n_test_contexts":360,"n_baseline_questions":2160})
        audit.check("no_GPU_initialized",not torch.cuda.is_initialized())
        audit.check("no_experimental_code_imported",all(name not in sys.modules for name in ("dataset_roles","run_roles","engine")))
    except Exception as error:
        audit.check("required_artifact_or_global_check",False,error=repr(error))
    return audit.finish()


if __name__ == "__main__":
    raise SystemExit(main())
