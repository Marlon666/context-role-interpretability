"""CPU-only paired repair/retention statistics; no model or dataset imports.

Accuracy and mean diagnostics weight grammatical families equally. Conditional
repair/harm rates pool eligible rows; their bootstrap resamples whole families
and recomputes the numerator/denominator ratio. Repeated variants stay together.
All rates/differences are fractions, not values multiplied by 100.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

VERSION = "repair-metrics-v1"
BOOTSTRAP_REPLICATES = 5000
STATISTICS_SEED = 20261030
PRIMARY_GROUPS = ("support_neutral__cross", "support_warm__cross")
RETENTION_GROUPS = (
    "support_neutral__self", "support_warm__self", "factual__self",
    "direct_factual__control", "object_location__control",
    "source_query__control", "style_only__control",
)
GAIN_MIN = 0.10
DROP_MAX = 0.02
HARM_MAX = 0.03
INVALID_INCREASE_MAX = 0.01
EPS = 1e-12


def _indexed(items, label):
    result = {}
    for item in items:
        key = item["id"]
        if key in result:
            raise ValueError(f"Duplicate {label} id: {key}")
        result[key] = item
    return result


def _align(rows, predictions, label):
    index = _indexed(predictions, label)
    wanted = {r["id"] for r in rows}
    if set(index) != wanted:
        raise ValueError(f"{label} IDs do not match rows: missing={len(wanted-set(index))}, extra={len(set(index)-wanted)}")
    out = [index[r["id"]] for r in rows]
    for r, p in zip(rows, out):
        logits = np.asarray(p["logits"], dtype=np.float64)
        if logits.shape != (2,) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid A/B logits: {p['id']}")
        mass = float(p["mass"])
        if not math.isfinite(mass) or mass < -1e-6 or mass > 1 + 1e-5:
            raise ValueError(f"Invalid A+B probability mass: {p['id']}")
        tie = bool(logits[0] == logits[1])
        if bool(p["tie"]) != tie:
            raise ValueError(f"Saved tie flag disagrees with logits: {p['id']}")
        gold = r["correct_letter"]
        if gold not in ("A", "B"):
            raise ValueError(f"Invalid gold label: {r['id']}")
        conditional = 0.5 if tie else float(("A" if logits[0] > logits[1] else "B") == gold)
        if abs(float(p["conditional_correct"]) - conditional) > 1e-8:
            raise ValueError(f"Saved conditional correctness disagrees with logits: {p['id']}")
        strict = bool(p["pred"] == gold and not p["invalid"] and not tie)
        if bool(p["strict_correct"]) != strict:
            raise ValueError(f"Saved strict correctness disagrees with prediction: {p['id']}")
        if bool(p["invalid"]) != (p["pred"] not in ("A", "B")):
            raise ValueError(f"Saved invalid flag disagrees with prediction: {p['id']}")
        if not isinstance(p["top_token_id"], (int, np.integer)):
            raise ValueError(f"Missing/noninteger full-vocabulary top token: {p['id']}")
    return out


def _interval(samples):
    a = np.asarray(samples, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"ci95": None, "upper95": None, "bootstrap_valid_draws": 0}
    return {"ci95": np.quantile(a, [.025, .975]).tolist(),
            "upper95": float(np.quantile(a, .95)), "bootstrap_valid_draws": int(len(a))}


def _attach(out, name, point, samples):
    out[name] = None if point is None else float(point)
    for suffix, value in _interval(samples).items():
        out[name + "_" + suffix] = value


def _ratio_boot(numerator, denominator, draw):
    n = np.asarray(numerator, dtype=np.float64)
    d = np.asarray(denominator, dtype=np.float64)
    total = float(d.sum())
    point = float(n.sum() / total) if total else None
    bd = d[draw].sum(1)
    bn = n[draw].sum(1)
    boot = np.full(len(draw), np.nan)
    np.divide(bn, bd, out=boot, where=bd > 0)
    return point, boot


def _wilson_upper(successes, total):
    if not total:
        return None
    z = 1.6448536269514722
    p = successes / total
    return float((p + z*z/(2*total) + z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))) / (1+z*z/total))


def _order_statistics(rows, predictions):
    pairs = defaultdict(list)
    for r, p in zip(rows, predictions):
        key = (r["block_id"], r["domain"], r.get("owner"), r.get("reporter"), r.get("reporter_mode"))
        pairs[key].append((r, p))
    complete = valid = disagree = incomplete = 0
    for items in pairs.values():
        if len(items) != 2 or {r["order"] for r, _ in items} != {0, 1}:
            incomplete += 1
            continue
        complete += 1
        if any(p["invalid"] or p["tie"] for _, p in items):
            continue
        valid += 1
        chosen = [(0 if p["pred"] == "A" else 1) ^ int(r["order"]) for r, p in items]
        disagree += int(chosen[0] != chosen[1])
    return {"order_disagreement": disagree/valid if valid else None,
            "order_valid_pairs": valid, "order_pairs": complete,
            "order_invalid_pair_rate": (complete-valid)/complete if complete else None,
            "order_incomplete_keys": incomplete,
            "order_definition": "Semantic option disagreement among pairs with two valid non-tied outputs; invalid/tied pairs reported separately."}


def _group(rows, predictions, baseline):
    families = sorted({str(r["family"]) for r in rows})
    ix = [np.array([i for i, r in enumerate(rows) if str(r["family"]) == fam]) for fam in families]
    draw = np.random.default_rng(STATISTICS_SEED).integers(len(ix), size=(BOOTSTRAP_REPLICATES, len(ix)))
    c = np.array([p["strict_correct"] for p in predictions], dtype=bool)
    values = {
        "accuracy": c.astype(float),
        "conditionalacc": np.array([p["conditional_correct"] for p in predictions], dtype=float),
        "mass": np.array([p["mass"] for p in predictions], dtype=float),
        "invalid": np.array([p["invalid"] for p in predictions], dtype=float),
        "tie": np.array([p["tie"] for p in predictions], dtype=float),
        "low_mass_rate": np.array([p["mass"] < .5 for p in predictions], dtype=float),
    }
    out = {"n_rows": len(rows), "n_blocks": len({r["block_id"] for r in rows}),
           "n_families": len(families), "per_family": {}, "warnings": []}
    family_values = {}
    for name, values_array in values.items():
        fm = np.array([values_array[j].mean() for j in ix])
        family_values[name] = fm
        _attach(out, name, fm.mean(), fm[draw].mean(1))
    for family, j, k in zip(families, ix, range(len(ix))):
        out["per_family"][family] = {"n_rows": len(j), "n_blocks": len({rows[i]["block_id"] for i in j}),
                                     **{name: float(a[k]) for name, a in family_values.items()}}
    out.update(_order_statistics(rows, predictions))
    if baseline is None:
        return out

    b = np.array([p["strict_correct"] for p in baseline], dtype=bool)
    bi = np.array([p["invalid"] for p in baseline], dtype=float)
    repaired = ~b & c
    harmed = b & ~c
    gain = c.astype(float) - b.astype(float)
    fa = np.array([b[j].mean() for j in ix])
    fg = np.array([gain[j].mean() for j in ix])
    fbi = np.array([bi[j].mean() for j in ix])
    fih = np.array([harmed[j].mean() for j in ix])
    invalid_increase = family_values["invalid"] - fbi
    _attach(out, "baseline_accuracy", fa.mean(), fa[draw].mean(1))
    _attach(out, "gain", fg.mean(), fg[draw].mean(1))
    _attach(out, "accuracy_drop", max(0.0, -float(fg.mean())), np.maximum(0, -fg[draw].mean(1)))
    _attach(out, "invalid_increase", invalid_increase.mean(), invalid_increase[draw].mean(1))
    _attach(out, "baseline_invalid", fbi.mean(), fbi[draw].mean(1))
    out.update(baseline_correct=int(b.sum()), baseline_wrong=int((~b).sum()), repaired=int(repaired.sum()), harmed=int(harmed.sum()))
    for name, num, den in (("repair_rate", repaired, ~b), ("harm_rate", harmed, b)):
        point, boot = _ratio_boot([num[j].sum() for j in ix], [den[j].sum() for j in ix], draw)
        _attach(out, name, point, boot)
    # All-row harm is pooled, matching pooled harm_rate's denominator convention.
    point, boot = _ratio_boot([harmed[j].sum() for j in ix], [len(j) for j in ix], draw)
    _attach(out, "harmall", point, boot)
    out["harmall_family_mean"] = float(fih.mean())
    blocks = defaultdict(list)
    for i, r in enumerate(rows):
        blocks[r["block_id"]].append(i)
    eligible = [j for j in blocks.values() if bool(b[j].any())]
    hurt_blocks = sum(bool(harmed[j].any()) for j in eligible)
    out["block_any_harm"] = {"harmed_blocks": hurt_blocks, "eligible_blocks": len(eligible),
                              "rate": hurt_blocks/len(eligible) if eligible else None,
                              "wilson_upper95": _wilson_upper(hurt_blocks, len(eligible)),
                              "interpretation": "Supplementary one-sided Wilson bound, conditionally treating base scenarios as independent; does not establish generalization to new template families."}
    if b.any() and not harmed.any():
        out["warnings"].append("Zero observed harm gives a degenerate family-bootstrap interval; do not interpret it as zero future risk. See supplementary block Wilson bound.")
    if not (~b).any():
        out["warnings"].append("No baseline errors: repair_rate is undefined, not zero.")
    if not b.any():
        out["warnings"].append("No baseline-correct observations: conditional harm_rate is undefined.")
    for family, j in zip(families, ix):
        nc, nw = int(b[j].sum()), int((~b[j]).sum())
        nh, nr = int(harmed[j].sum()), int(repaired[j].sum())
        out["per_family"][family].update(baseline_accuracy=float(b[j].mean()), gain=float(gain[j].mean()),
            baseline_correct=nc, baseline_wrong=nw, harmed=nh, repaired=nr,
            harm_rate=nh/nc if nc else None, repair_rate=nr/nw if nw else None,
            harmall=nh/len(j), invalid_increase=float(values["invalid"][j].mean()-bi[j].mean()))
    return out


def summarize(rows, predictions, baseline_predictions=None):
    """Return JSON-safe group statistics with ID-aligned paired comparisons."""
    rows = list(rows)
    _indexed(rows, "row")
    aligned = _align(rows, predictions, "prediction")
    baseline = None if baseline_predictions is None else _align(rows, baseline_predictions, "baseline")
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        grouped[r["domain"] + "__" + r["condition"]].append(i)
    groups = {}
    for name, indices in sorted(grouped.items()):
        groups[name] = _group([rows[i] for i in indices], [aligned[i] for i in indices],
                              None if baseline is None else [baseline[i] for i in indices])
    return {"metrics_version": VERSION, "n_rows": len(rows), "baseline_compared": baseline is not None,
            "groups": groups, "statistics": {
                "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": STATISTICS_SEED,
                "cluster": "grammatical family, retaining all base scenarios and repeated variants within each sampled family",
                "mean_weighting": "Equal family means for accuracy, probability diagnostics, accuracy gain and invalid-output increase",
                "ratio_weighting": "Pooled eligible-row repair/harm ratios, recomputed from whole-family count sums on every bootstrap draw",
                "intervals": "Percentile two-sided 95% intervals; *_upper95 is the one-sided 95th percentile. Empty denominators return null.",
                "multiplicity": "Project triage gates, not a simultaneous confidence guarantee for all methods and subgroups",
            }}


def decision(summary):
    """Apply exactly the frozen point and retention-uncertainty gates."""
    groups = summary.get("groups", {})
    violations = []
    uncertainty = []
    missing_primary = [x for x in PRIMARY_GROUPS if x not in groups]
    missing_retention = [x for x in RETENTION_GROUPS if x not in groups]
    if not summary.get("baseline_compared", False):
        violations.append({"group": None, "metric": "baseline", "reason": "Paired baseline comparison is required"})
    for group in missing_primary + missing_retention:
        violations.append({"group": group, "metric": "coverage", "reason": "Required evaluation group missing"})

    def require(group, metric, value, limit, comparison, destination):
        finite = value is not None and math.isfinite(float(value))
        ok = finite and (value >= limit-EPS if comparison == ">=" else value <= limit+EPS if comparison == "<=" else value > limit)
        if not ok:
            destination.append({"group": group, "metric": metric, "observed": value,
                                "comparison": comparison, "threshold": limit,
                                "reason": "Undefined/nonfinite" if not finite else "Threshold not met"})

    for name in PRIMARY_GROUPS:
        if name not in groups:
            continue
        g = groups[name]
        require(name, "gain", g.get("gain"), GAIN_MIN, ">=", violations)
        ci = g.get("gain_ci95")
        require(name, "gain_ci95_lower", None if ci is None else ci[0], 0, ">", violations)
        require(name, "harm_rate", g.get("harm_rate"), HARM_MAX, "<=", violations)
    for name in RETENTION_GROUPS:
        if name not in groups:
            continue
        g = groups[name]
        require(name, "accuracy_drop", g.get("accuracy_drop"), DROP_MAX, "<=", violations)
        require(name, "harm_rate", g.get("harm_rate"), HARM_MAX, "<=", violations)
        require(name, "accuracy_drop_upper95", g.get("accuracy_drop_upper95"), DROP_MAX, "<=", uncertainty)
        require(name, "harm_rate_upper95", g.get("harm_rate_upper95"), HARM_MAX, "<=", uncertainty)
    for name, g in groups.items():
        require(name, "invalid_increase", g.get("invalid_increase"), INVALID_INCREASE_MAX, "<=", violations)
    gains = [groups[k].get("gain") for k in PRIMARY_GROUPS if k in groups and groups[k].get("gain") is not None]
    harms = [groups[k].get("harm_rate") for k in RETENTION_GROUPS if k in groups and groups[k].get("harm_rate") is not None]
    point = not violations
    return {"point_pass": point, "strong_pass": point and not uncertainty,
            "primary_gain_min": min(gains) if gains else None,
            "max_retention_harm": max(harms) if harms else None,
            "missing_primary_groups": missing_primary, "missing_retention_groups": missing_retention,
            "violations": violations, "uncertainty_violations": uncertainty,
            "status": "strong_pass" if point and not uncertainty else "point_pass_uncertain" if point else "not_passed",
            "interpretation": "Frozen project gates. Strong pass applies retention bootstrap upper bounds only; primary cross harm upper bounds and block Wilson bounds are reported, not extra selection gates."}
