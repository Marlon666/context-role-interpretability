"""Frozen CPU-only analysis of the Mixing Mechanisms reproduction.

This script never loads a model.  All six scoring conventions and every fixed
format/site/layer are retained.  A completed analysis is not an independent
verification.  See analysis_preregistration.json and protocol.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPLITS = ("smoke", "confirmation", "missing_payload")
MODES = ("official_first", "official_strict", "augmented_first",
         "augmented_strict", "full_context", "full_alias")
MECHANISMS = ("positional", "lexical", "reflexive", "no_effect")
FORMAT = "repo_literal"
POSITIONS = "last_only"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_lines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def key(*parts):
    return "__".join(str(p) for p in parts)


def finite_number(x):
    value = float(x)
    assert math.isfinite(value)
    return value


def normalize(rec, pair):
    """Recompute discrete outcomes from saved logits, without model imports."""
    assert rec["pair_id"] == pair["id"]
    side = "donor" if rec["method"] == "donor" else "recipient"
    item = pair["branches"][rec["format"]][side]
    s = rec["scores"]
    words, ids = s["candidate_words"], s["candidate_token_ids"]
    assert words == item["candidates"] and ids == item["candidate_token_ids"]
    assert len(ids) == len(set(ids))
    logits = np.asarray(s["candidate_logits"], dtype=np.float64)
    assert np.isfinite(logits).all()
    maxima = np.flatnonzero(logits == logits.max())
    assert int(maxima[0]) == s["candidate_argmax"]
    assert len(maxima) == s["candidate_tie_count"]
    awords, aids = s["augmented_candidate_words"], s["augmented_candidate_token_ids"]
    assert awords == item.get("augmented_candidates", words)
    assert aids == item.get("augmented_candidate_token_ids", ids)
    assert len(aids) == len(set(aids))
    alogits = np.asarray(s["augmented_candidate_logits"], dtype=np.float64)
    assert np.isfinite(alogits).all()
    amax = np.flatnonzero(alogits == alogits.max())
    top = s["full_vocab_top_ids"]
    assert len(top) == s["full_vocab_tie_count"] and top[0] == s["full_vocab_top_id"]
    assert len(top) == len(set(top))
    lse = finite_number(s["full_vocab_logsumexp"])
    alias_id_words = defaultdict(set)
    alias_logits = {}
    word_alias_ids = {}
    aliases_non_single = 0
    for a in s["alias_scores"]:
        word_alias_ids[a["word"]] = a["one_token_ids"]
        aliases_non_single += not a["all_variants_single_token"]
        assert len(a["one_token_ids"]) == len(a["logits"])
        for token_id, value in zip(a["one_token_ids"], a["logits"]):
            value = finite_number(value)
            if token_id in alias_logits:
                assert alias_logits[token_id] == value
            alias_logits[token_id] = value
            alias_id_words[token_id].add(a["word"])
    context_map = dict(zip(aids, awords))
    full_unique = len(top) == 1
    alias_matches = alias_id_words.get(top[0], set()) if full_unique else set()
    predictions = {
        "official_first": words[int(maxima[0])],
        "official_strict": words[int(maxima[0])] if len(maxima) == 1 else None,
        "augmented_first": awords[int(amax[0])],
        "augmented_strict": awords[int(amax[0])] if len(amax) == 1 else None,
        "full_context": context_map.get(top[0]) if full_unique else None,
        "full_alias": next(iter(alias_matches)) if len(alias_matches) == 1 else None,
    }
    ties = {m: (len(maxima) > 1 if m.startswith("official") else
                len(amax) > 1 if m.startswith("augmented") else not full_unique)
            for m in MODES}
    mass = lambda values: float(np.exp(np.asarray(list(values), dtype=np.float64) - lse).sum())
    context_logits = dict(zip(aids, alogits))
    gold_id = item["gold_token_id"]
    assert item["gold"] == rec["gold"]
    quality = {
        "candidate_mass": mass(logits),
        "augmented_candidate_mass": mass(alogits),
        "alias_union_mass": mass(alias_logits.values()),
        "gold_context_probability": float(math.exp(context_logits[gold_id] - lse)),
        "gold_alias_probability": mass(alias_logits[i] for i in word_alias_ids[item["gold"]]),
        "candidate_tie": float(len(maxima) > 1),
        "augmented_tie": float(len(amax) > 1),
        "full_vocab_tie": float(not full_unique),
        "alias_ambiguous_unique_top": float(full_unique and len(alias_matches) > 1),
        "candidate_words_with_non_single_alias": float(aliases_non_single),
    }
    if pair.get("novel_answer"):
        novel = pair["novel_answer"]
        novel_item = pair["branches"][rec["format"]]["recipient"]
        nid = novel_item["novel_context_token_id"]
        # Donor contains the novel answer as an ordinary candidate; recipient
        # stores it only in the augmented list. Both raw records score it.
        quality["novel_context_probability"] = float(math.exp(context_logits[nid] - lse))
        quality["novel_alias_probability"] = mass(alias_logits[i] for i in word_alias_ids[novel])
    assert abs(quality["candidate_mass"] - s["candidate_mass"]) < 2e-5
    return {
        "pair_id": pair["id"], "pair_index": pair["pair_index"],
        "task": pair["task"], "split": pair["split"], "format": rec["format"],
        "method": rec["method"], "layer": rec["layer"],
        "position_set": rec["position_set"], "b": pair["b"],
        "four_distinct": pair["four_distinct"], "c_equals_d": pair["c_equals_d"],
        "gold": rec["gold"], "novel_answer": pair.get("novel_answer"),
        "mechanism_answers": pair["mechanism_answers"],
        "predictions": predictions, "ties": ties,
        "correct": {m: predictions[m] == rec["gold"] for m in MODES},
        "memberships": {m: {k: predictions[m] == pair["mechanism_answers"][k]
                            for k in MECHANISMS} for m in MODES},
        "quality": quality,
    }


class PairBootstrap:
    """One shared resampling of the full task/split pair population.

    Subsets and layer-256 groups are masks, not separately resampled universes.
    Cached sums reuse precisely the same draw for every format/site contrast.
    """
    def __init__(self, pair_ids, split, task, protocol):
        self.ids = sorted(pair_ids)
        self.index = {value: i for i, value in enumerate(self.ids)}
        self.n = len(self.ids)
        self.draws = int(protocol["statistics"]["bootstrap_draws"])
        seed_text = f'{protocol["statistics"]["seed"]}|{split}|{task}'
        self.seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
        self.counts = np.random.default_rng(self.seed).multinomial(
            self.n, np.full(self.n, 1.0 / self.n), size=self.draws).astype(np.uint16)
        self.cache = {}

    def vector(self, rows, fn):
        result = np.zeros(self.n, dtype=np.float64)
        for row in rows:
            result[self.index[row["pair_id"]]] = fn(row)
        return result

    def sums(self, values):
        values = np.asarray(values, dtype=np.float64)
        cache_key = hashlib.sha256(values.tobytes()).digest()
        if cache_key not in self.cache:
            nz = np.flatnonzero(values)
            if len(nz) == 0:
                result = np.zeros(self.draws, dtype=np.float64)
            elif np.all(values[nz] == 1):
                result = self.counts[:, nz].sum(axis=1, dtype=np.float64)
            else:
                result = np.einsum("ij,j->i", self.counts[:, nz], values[nz], optimize=False)
            self.cache[cache_key] = result
        return self.cache[cache_key]

    def ratio_samples(self, numerator, denominator):
        num, den = self.sums(numerator), self.sums(denominator)
        return np.divide(num, den, out=np.full(self.draws, np.nan), where=den > 0)

    def metric(self, numerator, denominator):
        denominator = np.asarray(denominator, dtype=np.float64)
        numerator = np.asarray(numerator, dtype=np.float64)
        assert np.all(denominator >= 0)
        den = float(denominator.sum())
        samples = self.ratio_samples(numerator, denominator)
        finite = samples[np.isfinite(samples)]
        return {"estimate": float(numerator.sum() / den) if den else None,
                "ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else [None, None],
                "numerator_sum": float(numerator.sum()), "denominator": den,
                "n_pairs": int(np.count_nonzero(denominator)),
                "bootstrap_finite_draws": int(len(finite))}

    def difference(self, left_num, left_den, right_num, right_den):
        left, right = self.metric(left_num, left_den), self.metric(right_num, right_den)
        samples = self.ratio_samples(left_num, left_den) - self.ratio_samples(right_num, right_den)
        finite = samples[np.isfinite(samples)]
        return {"estimate": left["estimate"] - right["estimate"]
                if left["estimate"] is not None and right["estimate"] is not None else None,
                "ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else [None, None],
                "left": left, "right": right, "bootstrap_finite_draws": int(len(finite))}


def population_stats(rows, boot):
    den = boot.vector(rows, lambda r: 1)
    metrics = {}
    for mode in MODES:
        metrics[mode] = {
            "accuracy": boot.metric(boot.vector(rows, lambda r: r["correct"][mode]), den),
            "invalid_non_tie": boot.metric(boot.vector(rows, lambda r:
                r["predictions"][mode] is None and not r["ties"][mode]), den),
            "tie": boot.metric(boot.vector(rows, lambda r: r["ties"][mode]), den),
        }
    quality = {q: boot.metric(boot.vector(rows, lambda r: r["quality"].get(q, 0)), den)
               for q in sorted({q for r in rows for q in r["quality"]})}
    return {"n_pairs": len(rows), "scoring": metrics, "score_quality": quality}


def mechanism_stats(rows, boot, modes=MODES):
    den = boot.vector(rows, lambda r: 1)
    result = {"n_pairs": len(rows), "scoring": {}}
    for mode in modes:
        def membership(r):
            return r["memberships"][mode]
        members = {m: boot.vector(rows, lambda r, m=m: membership(r)[m]) for m in MECHANISMS}
        union = boot.vector(rows, lambda r: any(membership(r)[m] for m in MECHANISMS[:3]))
        exact_count = lambda r: sum(membership(r).values())
        def cat(r, which):
            mm = membership(r)
            n = sum(mm[m] for m in MECHANISMS[:3])
            if which == "lexical_reflexive_collision":
                return mm["lexical"] and mm["reflexive"] and not mm["positional"]
            if which == "other_collision":
                return n > 1 and not (mm["lexical"] and mm["reflexive"] and not mm["positional"])
            return mm[which.removesuffix("_only")] and n == 1
        out = {
            "accuracy": boot.metric(boot.vector(rows, lambda r: r["correct"][mode]), den),
            "membership": {m: boot.metric(vec, den) for m, vec in members.items()},
            "classified_union": boot.metric(boot.vector(rows, lambda r: exact_count(r) > 0), den),
            "collision": boot.metric(boot.vector(rows, lambda r: exact_count(r) > 1), den),
            "unclassified_valid": boot.metric(boot.vector(rows, lambda r:
                r["predictions"][mode] is not None and exact_count(r) == 0), den),
            "invalid_non_tie": boot.metric(boot.vector(rows, lambda r:
                r["predictions"][mode] is None and not r["ties"][mode]), den),
            "tie": boot.metric(boot.vector(rows, lambda r: r["ties"][mode]), den),
            "paper_conditional": {
                "coverage": boot.metric(union, den),
                "denominator_definition": "Union of positional/lexical/reflexive; excludes no_effect, invalid and unclassified. No precedence between coincident answers.",
                "membership": {m: boot.metric(members[m], union) for m in MECHANISMS[:3]},
                "exclusive": {c: boot.metric(boot.vector(rows, lambda r, c=c: cat(r, c)), union)
                              for c in ("positional_only", "lexical_only", "reflexive_only",
                                        "lexical_reflexive_collision", "other_collision")},
            },
        }
        if any(r["novel_answer"] for r in rows):
            out["novel_answer_copy"] = boot.metric(boot.vector(rows, lambda r:
                r["predictions"][mode] == r["novel_answer"]), den)
        result["scoring"][mode] = out
    return result


def edge_contrast(rows, boot, protocol, mode, conditional=False):
    edges, middle = protocol["statistics"]["edge_positions"], protocol["statistics"]["middle_positions"]
    def eligible(r):
        return (not conditional or any(r["memberships"][mode][m] for m in MECHANISMS[:3]))
    edge_den = boot.vector(rows, lambda r: r["b"] in edges and eligible(r))
    mid_den = boot.vector(rows, lambda r: r["b"] in middle and eligible(r))
    positional = boot.vector(rows, lambda r: r["memberships"][mode]["positional"])
    return boot.difference(edge_den * positional, edge_den, mid_den * positional, mid_den)


def patch_summary(rows, boot, protocol, baselines):
    first = rows[0]
    fmt = first["format"]
    subsets = {
        "all": rows,
        "four_distinct": [r for r in rows if r["four_distinct"]],
        "both_baseline_correct_official": [r for r in rows if baselines[(fmt, r["pair_id"])]["official_first"]],
        "four_distinct_both_baseline_correct_official": [r for r in rows if r["four_distinct"] and
            baselines[(fmt, r["pair_id"])]["official_first"]],
        "both_baseline_correct_full_alias": [r for r in rows if baselines[(fmt, r["pair_id"])]["full_alias"]],
        "official_candidate_unique": [r for r in rows if not r["ties"]["official_first"]],
    }
    out = {"task": first["task"], "format": fmt, "layer": first["layer"],
           "position_set": first["position_set"], "n_pairs": len(rows),
           "metadata_collision_count": sum(r["c_equals_d"] for r in rows),
           "four_distinct_count": sum(r["four_distinct"] for r in rows),
           "subsets": {}, "edge_minus_middle": {}, "by_position": {}}
    full_den = boot.vector(rows, lambda r: 1)
    for name, selected in subsets.items():
        out["subsets"][name] = mechanism_stats(selected, boot)
        out["subsets"][name]["coverage_of_this_group"] = boot.metric(boot.vector(selected, lambda r: 1), full_den)
        out["edge_minus_middle"][name] = {
            mode: {"unconditional": edge_contrast(selected, boot, protocol, mode),
                   "paper_conditional": edge_contrast(selected, boot, protocol, mode, True)}
            for mode in MODES}
    for position in range(protocol["sampling"]["num_instances"]):
        selected = [r for r in rows if r["b"] == position]
        out["by_position"][str(position)] = mechanism_stats(selected, boot,
            modes=("official_first", "official_strict", "full_context", "full_alias"))
    out["score_quality"] = population_stats(rows, boot)["score_quality"]
    return out


def matched_contrast(left, right, boot):
    """left minus right, on exactly the pair-ID intersection, no response filter."""
    lm, rm = {r["pair_id"]: r for r in left}, {r["pair_id"]: r for r in right}
    ids = sorted(set(lm) & set(rm))
    lrows, rrows = [lm[i] for i in ids], [rm[i] for i in ids]
    den = boot.vector(lrows, lambda r: 1)
    result = {"n_matched_pairs": len(ids), "pair_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
              "scoring": {}, "score_quality": {}}
    for mode in MODES:
        out = {"accuracy": boot.difference(boot.vector(lrows, lambda r: r["correct"][mode]), den,
                                          boot.vector(rrows, lambda r: r["correct"][mode]), den),
               "membership": {}}
        for m in MECHANISMS:
            out["membership"][m] = boot.difference(
                boot.vector(lrows, lambda r, m=m: r["memberships"][mode][m]), den,
                boot.vector(rrows, lambda r, m=m: r["memberships"][mode][m]), den)
        if any(r["novel_answer"] for r in lrows):
            out["novel_answer_copy"] = boot.difference(
                boot.vector(lrows, lambda r: r["predictions"][mode] == r["novel_answer"]), den,
                boot.vector(rrows, lambda r: r["predictions"][mode] == r["novel_answer"]), den)
        result["scoring"][mode] = out
    for q in sorted({q for r in lrows + rrows for q in r["quality"]}):
        result["score_quality"][q] = boot.difference(
            boot.vector(lrows, lambda r: r["quality"].get(q, 0)), den,
            boot.vector(rrows, lambda r: r["quality"].get(q, 0)), den)
    return result


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        g = (row["format"], row["position_set"], row["layer"]) if row["method"] == "patch" else (row["format"], row["method"])
        groups[g].append(row)
    for values in groups.values():
        values.sort(key=lambda r: r["pair_id"])
    return groups


def analyze_task(rows, pairs, split, task, protocol):
    boot = PairBootstrap([p["id"] for p in pairs], split, task, protocol)
    groups = group_rows(rows)
    out = {"n_independent_pairs": len(pairs), "bootstrap_seed": boot.seed,
           "structural_four_distinct": sum(p["four_distinct"] for p in pairs),
           "c_equals_d": sum(p["c_equals_d"] for p in pairs),
           "baseline": {}, "patches": {}, "contrasts": {}}
    both = {}
    for fmt in protocol["formats"]:
        rec = {r["pair_id"]: r for r in groups[(fmt, "recipient")]}
        don = {r["pair_id"]: r for r in groups[(fmt, "donor")]}
        assert set(rec) == set(don) == set(boot.ids)
        for pid in boot.ids:
            both[(fmt, pid)] = {m: rec[pid]["correct"][m] and don[pid]["correct"][m] for m in MODES}
        out["baseline"][fmt] = {side: population_stats(groups[(fmt, side)], boot) for side in ("recipient", "donor")}
        den = np.ones(boot.n)
        out["baseline"][fmt]["both_correct"] = {m: boot.metric(
            np.array([both[(fmt, pid)][m] for pid in boot.ids], dtype=float), den) for m in MODES}
    for g, values in groups.items():
        if len(g) == 3:
            out["patches"][key(*g)] = patch_summary(values, boot, protocol, both)
    for fmt in protocol["formats"]:
        for positions in protocol["interventions"]["position_sets"]:
            for layer in (32, 33):
                if (fmt, positions, layer) in groups:
                    out["contrasts"][key("layer", layer, "minus", 31, fmt, positions)] = matched_contrast(
                        groups[(fmt, positions, layer)], groups[(fmt, positions, 31)], boot)
            for layer in (31, 32, 33):
                if (fmt, "four_suffix", layer) in groups and positions == "last_only":
                    out["contrasts"][key("four_suffix_minus_last_only", fmt, layer)] = matched_contrast(
                        groups[(fmt, "four_suffix", layer)], groups[(fmt, "last_only", layer)], boot)
                if ("repo_literal", positions, layer) in groups and fmt == "qwen_canonical":
                    out["contrasts"][key("canonical_minus_literal", positions, layer)] = matched_contrast(
                        groups[("qwen_canonical", positions, layer)], groups[("repo_literal", positions, layer)], boot)
    for side in ("recipient", "donor"):
        out["contrasts"][key("baseline_canonical_minus_literal", side)] = matched_contrast(
            groups[("qwen_canonical", side)], groups[("repo_literal", side)], boot)
    return out


def criterion(metric, minimum=None, positive_ci=False, strict_positive=False):
    value, interval = metric.get("estimate"), metric.get("ci95", [None, None])
    if value is None or (positive_ci and interval[0] is None):
        return {"pass": None, "status": "insufficient_information", "metric": metric}
    passed = (minimum is None or value >= minimum) and (not positive_ci or interval[0] > 0) and (not strict_positive or value > 0)
    return {"pass": bool(passed), "status": "pass" if passed else "does_not_support", "metric": metric,
            "criterion": {"minimum_estimate": minimum, "ci95_lower_strictly_positive": positive_ci,
                          "estimate_strictly_positive": strict_positive}}


def combine(criteria):
    values = [c["pass"] for c in criteria]
    answer = False if False in values else None if None in values else True
    return {"pass": answer, "status": "pass" if answer is True else "does_not_support" if answer is False else "insufficient_information"}


def decisions(splits, engineering):
    if "confirmation" not in splits or "missing_payload" not in splits:
        return {"status": "insufficient_information", "reason": "Both fixed confirmation and missing-payload studies are required for final decisions."}
    comp, core, robust, late = {}, {}, {}, {}
    for task in ("boxes_answer_box", "boxes_answer_object"):
        cf = splits["confirmation"]["tasks"][task]
        mp = splits["missing_payload"]["tasks"][task]
        comp[task] = {side: criterion(cf["baseline"][FORMAT][side]["scoring"]["official_first"]["accuracy"], .80)
                      for side in ("recipient", "donor")}
        core[task] = criterion(cf["patches"][key(FORMAT, POSITIONS, 31)]["edge_minus_middle"]["all"]["official_first"]["unconditional"], .15, True)
        robust[task] = criterion(cf["patches"][key("qwen_canonical", POSITIONS, 31)]["edge_minus_middle"]["all"]["official_first"]["unconditional"], positive_ci=True)
        contrast = key("layer", 33, "minus", 31, FORMAT, POSITIONS)
        lc = criterion(cf["contrasts"][contrast]["scoring"]["official_first"]["membership"]["reflexive"], .15, True)
        # The protocol says missing full-vocabulary copying must agree in
        # direction. It sets no extra CI/magnitude threshold for that check.
        missing = criterion(mp["contrasts"][contrast]["scoring"]["full_context"]["novel_answer_copy"], strict_positive=True)
        alias = criterion(mp["contrasts"][contrast]["scoring"]["full_alias"]["novel_answer_copy"], strict_positive=True)
        late[task] = {"ordinary_late_copy": lc, "missing_novel_context_token_direction": missing,
                      "missing_alias_direction_diagnostic_not_gate": alias, **combine([lc, missing])}
    competence = combine([c for group in comp.values() for c in group.values()])
    core_all, robust_all = combine(core.values()), combine(robust.values())
    go = combine([engineering, competence, core_all])
    return {
        "status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
        "task_competence": {"directions": comp, **competence},
        "core_direction": {"directions": core, **core_all},
        "format_robustness": {"directions": robust, **robust_all},
        "late_copy": {"directions": late, **combine(late.values())},
        "go_role_extension": go,
        "robust_canonical_anchor": combine([go, robust_all]),
        "limits": ["Thresholds are local usefulness criteria, not reported paper percentages.",
                   "Independent verification is required before interpreting any pass as an operational go.",
                   "Failure of late-copy gate blocks the answer-carrier-separation claim, not a separately supported core positional result.",
                   "Alias diagnostics cannot replace a failed official-context-token primary gate."]}


def expected_keys(pairs, protocol, split):
    result = set()
    for p in pairs:
        layers = [31]
        if p["task"].startswith("boxes_") and (split != "confirmation" or p["pair_index"] < 256):
            layers += [32, 33]
        for fmt in protocol["formats"]:
            for side in ("recipient", "donor"):
                result.add((p["id"], fmt, side, None, None))
            for layer in layers:
                for pos in protocol["interventions"]["position_sets"]:
                    result.add((p["id"], fmt, "patch", layer, pos))
    return result


def freeze():
    target = ROOT / "analysis_preregistration.json"
    current = {"schema_version": "mixing-analysis-preregistration-v1",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "analysis_sha256": sha(__file__), "protocol_sha256": sha(ROOT / "protocol.json"),
               "data_manifest_sha256": sha(ROOT / "data" / "manifest.json"),
               "model_outputs_inspected_to_choose_metrics": False,
               "statistics": "For each split/task, sort all prepared pair_id values; seed=int(SHA256(str(protocol statistics seed)+'|'+split+'|'+task)[:16],16); numpy default_rng.multinomial(N, full(N,1/N), size=5000). All subgroup/layer masks use this same full-pair resampling. Ratios use their explicit eligible denominator. CI is finite-draw 2.5/97.5 percentile; paired difference subtracts same-draw ratios.",
               "scoring_modes": list(MODES),
               "nonprimary_diagnostics": ["official-candidate unique (tie-excluded) subset is outcome-conditioned and cannot redefine the primary gate", "both-baseline-correct subsets remain secondary and show coverage", "full-context and bare/leading-space alias metrics are never substituted", "full_context means a unique full-vocabulary top token matches an exact contextual answer token; for missing payload this includes the absent donor answer's contextual token", "candidate_words_with_non_single_alias counts the scored alias word set, including the 21st novel word where present", "paper conditional proportions disclose excluded coverage and overlap", "missing-payload and ordinary pairs use independent RNG; no across-dataset causal payload contrast"],
               "decision_threshold_source": "protocol.json decisions; late-copy missing direction uses full_context estimate>0, alias separate; no undocumented CI threshold",}
    if target.exists():
        old = read(target)
        for name in ("analysis_sha256", "protocol_sha256", "data_manifest_sha256"):
            assert old[name] == current[name], "Refusing to replace changed preregistration: " + name
        print("Analysis already frozen; hashes unchanged.")
        return
    write(target, current)
    print(json.dumps({"status": "FROZEN", "analysis_sha256": current["analysis_sha256"]}))


def self_test():
    p = {"statistics": {"seed": 3, "bootstrap_draws": 5000}}
    b = PairBootstrap(["c", "a", "b"], "fixture", "fixture", p)
    assert b.ids == ["a", "b", "c"]
    one, zeros = np.ones(3), np.zeros(3)
    assert b.metric(one, one)["estimate"] == 1
    assert b.metric(zeros, zeros)["estimate"] is None
    same = b.difference(np.array([1, 0, 1]), one, np.array([1, 0, 1]), one)
    assert same["estimate"] == 0 and same["ci95"] == [0, 0]
    # A collision is counted in both memberships but once in union coverage.
    row = {"pair_id": "a", "correct": {m: False for m in MODES},
           "predictions": {m: "x" for m in MODES}, "ties": {m: False for m in MODES},
           "memberships": {m: dict(positional=False, lexical=True, reflexive=True, no_effect=False) for m in MODES},
           "novel_answer": None}
    stat = mechanism_stats([row], b, ["official_first"])["scoring"]["official_first"]
    assert stat["paper_conditional"]["coverage"]["estimate"] == 1
    assert stat["membership"]["lexical"]["estimate"] == stat["membership"]["reflexive"]["estimate"] == 1
    assert stat["paper_conditional"]["exclusive"]["lexical_reflexive_collision"]["estimate"] == 1
    # Whitespace aliases must not silently rescue the exact-context score.
    aliases = [{"word": "a", "one_token_ids": [1, 10], "logits": [5., 1.], "all_variants_single_token": True},
               {"word": "b", "one_token_ids": [2, 20], "logits": [0., 2.], "all_variants_single_token": True},
               {"word": "c", "one_token_ids": [3, 30], "logits": [4., 3.], "all_variants_single_token": True}]
    item = {"candidates": ["a", "b"], "candidate_token_ids": [10, 20], "gold": "a", "gold_token_id": 10,
            "augmented_candidates": ["a", "b", "c"], "augmented_candidate_token_ids": [10, 20, 30],
            "novel_context_token_id": 30}
    pair = {"id": "fixture", "pair_index": 0, "task": "fixture", "split": "fixture", "b": 0,
            "four_distinct": True, "c_equals_d": False, "novel_answer": "c",
            "mechanism_answers": {"positional": "a", "lexical": "b", "reflexive": "c", "no_effect": "d"},
            "branches": {"repo_literal": {"recipient": item}}}
    rec = {"pair_id": "fixture", "format": "repo_literal", "method": "patch", "layer": 31,
           "position_set": "last_only", "gold": "a", "scores": {
               "candidate_words": ["a", "b"], "candidate_token_ids": [10, 20], "candidate_logits": [1., 2.],
               "candidate_argmax": 1, "candidate_tie_count": 1, "candidate_mass": math.exp(1-6) + math.exp(2-6),
               "augmented_candidate_words": ["a", "b", "c"], "augmented_candidate_token_ids": [10, 20, 30],
               "augmented_candidate_logits": [1., 2., 3.], "full_vocab_top_ids": [1], "full_vocab_top_id": 1,
               "full_vocab_tie_count": 1, "full_vocab_logsumexp": 6., "alias_scores": aliases}}
    normalized = normalize(rec, pair)
    assert normalized["predictions"]["official_first"] == "b"
    assert normalized["predictions"]["augmented_first"] == "c"
    assert normalized["predictions"]["full_context"] is None
    assert normalized["predictions"]["full_alias"] == "a"
    rec["scores"].update(full_vocab_top_ids=[1, 3], full_vocab_tie_count=2)
    normalized = normalize(rec, pair)
    assert normalized["predictions"]["full_alias"] is None and normalized["ties"]["full_alias"]
    print("CPU self-test PASS: paired identity, empty denominator and overlapping mechanism accounting.")


def run(selected):
    prereg = read(ROOT / "analysis_preregistration.json")
    assert sha(__file__) == prereg["analysis_sha256"]
    assert sha(ROOT / "protocol.json") == prereg["protocol_sha256"]
    assert sha(ROOT / "data" / "manifest.json") == prereg["data_manifest_sha256"]
    protocol = read(ROOT / "protocol.json")
    prepared = read(ROOT / "data" / "manifest.json")
    assert prepared["status"] == "PASS"
    for name, expected in prepared["data_hashes"].items():
        assert sha(ROOT / name) == expected, name
    artifacts = {str(Path(__file__).resolve()): sha(__file__), str((ROOT / "protocol.json").resolve()): sha(ROOT / "protocol.json"),
                 str((ROOT / "analysis_preregistration.json").resolve()): sha(ROOT / "analysis_preregistration.json"),
                 str((ROOT / "data" / "manifest.json").resolve()): sha(ROOT / "data" / "manifest.json")}
    artifacts[str((ROOT / "run_reproduction.py").resolve())] = sha(ROOT / "run_reproduction.py")
    control_path = ROOT / "results" / "smoke" / "hook_controls.json"
    controls = read(control_path)
    artifacts[str(control_path.resolve())] = sha(control_path)
    assert controls["status"] == "PASS"
    batch_flags = [v for v in controls["batch_single"] if not v["candidate_argmax_same"] or not v["full_vocab_argmax_same"]]
    engineering = {"pass": True, "status": "pass", "independent_verification_required": True,
                   "batch_single_disagreements": batch_flags,
                   "batch_single_note": "Diagnostic only under frozen protocol; disagreement limits tiny-effect interpretation.",
                   "self_patch_exact": all(v["exact_logits"] for v in controls["self_patch"]),
                   "hook_removal_replay_exact": all(v["exact_logits"] for v in controls["hook_removal_replay"])}
    assert engineering["self_patch_exact"] and engineering["hook_removal_replay_exact"]
    out = {"schema_version": "mixing-analysis-v1", "status": "COMPLETE_ANALYSIS_NOT_INDEPENDENTLY_VERIFIED",
           "statistics": protocol["statistics"], "scoring_modes": list(MODES),
           "engineering": engineering, "splits": {}, "compact_table": [],
           "limitations": ["One model and one source grammar per task; bootstrap samples pairs, not unseen language templates.",
                           "Official argmax chooses among context tokens, not the full vocabulary. Strict and alias scores have separate meanings.",
                           "No format, position, layer, collision filter or seed is chosen for favorable results.",
                           "Overlapping lexical/reflexive memberships cannot be added as disjoint probabilities; the collision bucket and coverage remain visible.",
                           "A zero observed effect or a degenerate bootstrap interval does not prove the population effect is exactly zero.",
                           "This study does not train a model, measure empathy, or establish the later role-extension/LoRA/CMAP project."]}
    output_rows = ROOT / "results" / "analysis_records.jsonl"
    with output_rows.open("w", encoding="utf-8", newline="\n") as normalized_sink:
        for split in selected:
            folder = ROOT / "results" / split
            paths = [ROOT / "data" / f"{split}.jsonl", folder / "records.jsonl",
                     folder / "integrity.json", folder / "execution_manifest.json"]
            for path in paths:
                artifacts[str(path.resolve())] = sha(path)
            integrity, execution = read(paths[2]), read(paths[3])
            assert integrity["status"] == "PASS" and integrity["runner_unchanged"]
            assert integrity["records_sha256"] == sha(paths[1])
            assert integrity["execution_manifest_sha256"] == sha(paths[3])
            assert execution["protocol_sha256"] == prereg["protocol_sha256"]
            assert execution["data_manifest_sha256"] == prereg["data_manifest_sha256"]
            assert execution["runner_sha256"] == sha(ROOT / "run_reproduction.py")
            pairs = read_lines(paths[0])
            pmap = {p["id"]: p for p in pairs}
            assert len(pmap) == len(pairs)
            observations = read_lines(paths[1])
            assert len(observations) == integrity["record_count"]
            actual = [(r["pair_id"], r["format"], r["method"], r["layer"], r["position_set"]) for r in observations]
            assert len(actual) == len(set(actual)) and set(actual) == expected_keys(pairs, protocol, split)
            normalized = [normalize(r, pmap[r["pair_id"]]) for r in observations]
            for r in normalized:
                normalized_sink.write(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            split_out = {"n_independent_pairs": len(pairs), "n_scored_records": len(normalized), "tasks": {}}
            for task in protocol["sampling"]["tasks"]:
                tp = [p for p in pairs if p["task"] == task]
                if not tp:
                    continue
                print(json.dumps({"event": "analyzing", "split": split, "task": task}), flush=True)
                task_out = analyze_task([r for r in normalized if r["task"] == task], tp, split, task, protocol)
                split_out["tasks"][task] = task_out
                for name, group in task_out["patches"].items():
                    primary = group["subsets"]["all"]["scoring"]["official_first"]
                    out["compact_table"].append({"split": split, "task": task, "group": name, "n_pairs": group["n_pairs"],
                        "four_distinct_count": group["four_distinct_count"],
                        "official_membership": {m: primary["membership"][m]["estimate"] for m in MECHANISMS},
                        "official_tie": primary["tie"]["estimate"],
                        "paper_conditional_coverage": primary["paper_conditional"]["coverage"]["estimate"],
                        "edge_minus_middle_official": group["edge_minus_middle"]["all"]["official_first"]["unconditional"],
                        "edge_minus_middle_unique_candidates": group["edge_minus_middle"]["official_candidate_unique"]["official_first"]["unconditional"],
                        "full_context_reflexive": group["subsets"]["all"]["scoring"]["full_context"]["membership"]["reflexive"],
                        "full_alias_reflexive": group["subsets"]["all"]["scoring"]["full_alias"]["membership"]["reflexive"],
                        "candidate_mass": group["score_quality"]["candidate_mass"]["estimate"]})
            out["splits"][split] = split_out
    artifacts[str(output_rows.resolve())] = sha(output_rows)
    out["decisions"] = decisions(out["splits"], engineering)
    go = out["decisions"].get("go_role_extension", {}).get("pass")
    out["cs230_usefulness"] = {
        "interpretability_method_positive_control": "supported_by_local_gates_pending_audit" if go is True else "partial_or_not_supported_by_local_gates" if go is False else "incomplete",
        "student_project_status": "This is only an engineering/method positive control for the original Empathic Phrases or Contextual Understanding proposal. Boxes/music do not replace empathy-classifier context use and do not validate psychological empathy.",
        "next_step_if_supported": "Apply the audited intervention workflow to a separately specified original-topic context-use study. Preserving the original question takes priority over a synthetic role-retrieval replacement.",
        "if_not_supported": "Diagnose token scoring, formatting sensitivity and intervention coverage before relying on this assay; do not pick a favorable branch post hoc or relabel unrelated successes as original-proposal evidence.",
        "protocol_gate_name_caveat": "go_role_extension is retained as the historical frozen protocol field, not an instruction to replace the current main project.",
        "novelty": "Mature-method reproduction, not a new algorithm. A later course contribution needs actual original-topic training and analysis; this positive control alone is not a completed project.",
        "no_grade_or_publication_claim": True}
    out["consumed_artifact_hashes"] = artifacts
    destination = ROOT / "results" / "analysis_summary.json"
    write(destination, out)
    write(ROOT / "results" / "analysis_manifest.json", {
        "status": "COMPLETE_ANALYSIS_NOT_INDEPENDENTLY_VERIFIED", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_summary_sha256": sha(destination), "analysis_records_sha256": sha(output_rows),
        "analysis_code_sha256": sha(__file__), "preregistration_sha256": sha(ROOT / "analysis_preregistration.json"),
        "input_sha256": artifacts})
    print(json.dumps({"status": "ANALYZED", "summary": str(destination), "go_role_extension": go}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.freeze:
        freeze()
    else:
        run(args.splits)
