"""CPU-only, prospectively frozen analysis of correspondence continuation.

Never imports the training driver, engine, torch, or intervention implementation.
Run --self-check then --freeze before neural results; default requires ALL outputs.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEEDS = (17, 29, 43)
ARMS = ("initial", "main_only", "true_correspondence", "shuffled_correspondence")
POLICIES = ("random", "hard")
CONDITIONS = ("baseline", "remove_context", "remove_response_normmatched", "random_norm_101",
              "random_norm_202", "remove_add_context", "restore_original", "baseline_replay")
DRAWS, BOOT_SEED = 5000, 20261105


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class Reader:
    def __init__(self):
        self.hashes = {}

    def record(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Required complete-study artifact missing: {path}")
        self.hashes[str(path.resolve())] = sha(path)
        return path

    def json(self, path):
        return json.loads(self.record(path).read_text(encoding="utf-8"))

    def jsonl(self, path):
        with self.record(path).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def npz(self, path):
        with np.load(self.record(path), allow_pickle=False) as archive:
            return {k: archive[k].astype(np.float64) for k in archive.files}


@dataclass
class Estimate:
    value: float
    draws: np.ndarray

    def json(self):
        assert np.isfinite(self.value) and np.isfinite(self.draws).all()
        return {"estimate": float(self.value), "ci95": np.quantile(self.draws, [.025, .975]).tolist()}

    def __sub__(self, other):
        return Estimate(self.value - other.value, self.draws - other.draws)

    def __neg__(self):
        return Estimate(-self.value, -self.draws)


def average(estimates):
    estimates = list(estimates)
    return Estimate(float(np.mean([e.value for e in estimates])), np.mean([e.draws for e in estimates], axis=0))


class Bootstrap:
    """One shared draw bank; multinomial group counts followed by row expansion."""
    def __init__(self, units, draws=DRAWS, seed=BOOT_SEED):
        self.units = [str(x) for x in units]
        self.unique = sorted(set(self.units))
        lookup = {g: i for i, g in enumerate(self.unique)}
        self.index = np.asarray([lookup[g] for g in self.units])
        n = len(self.unique)
        if n < 2:
            raise ValueError("Need at least two independent sampling units")
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        self.weights = counts[:, self.index].astype(np.float64)
        self.denominator = self.weights.sum(1)
        self.seed, self.draw_count = seed, draws

    def mean(self, values):
        values = np.asarray(values, dtype=np.float64)
        assert values.shape == (len(self.units),) and np.isfinite(values).all()
        return Estimate(float(values.mean()), (self.weights @ values) / self.denominator)

    def metadata(self):
        return {"n_rows": len(self.units), "n_units": len(self.unique), "draws": self.draw_count,
                "seed": self.seed, "method": "NumPy default_rng.multinomial(n_units, uniform, size=draws); expand counts to all rows; preserve paired models",
                "unit_order": self.unique, "row_unit_order": self.units}


def macro_from_counts(counts):
    counts = np.asarray(counts, dtype=np.float64)
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    den0, den1 = 2*tn+fp+fn, 2*tp+fp+fn
    f0 = np.divide(2*tn, den0, out=np.zeros_like(tn), where=den0 != 0)
    f1 = np.divide(2*tp, den1, out=np.zeros_like(tp), where=den1 != 0)
    return (f0+f1)/2


class Natural:
    def __init__(self, rows, logits, bank):
        self.rows, self.bank = rows, bank
        self.logits = np.asarray(logits, dtype=np.float64)
        assert self.logits.shape == (len(rows), 2) and np.isfinite(self.logits).all()
        self.y = np.asarray([r["label"] for r in rows], dtype=np.int64)
        self.margin = self.logits[:, 1] - self.logits[:, 0]
        self.pred = (self.margin > 0).astype(np.int64)  # tie goes to0, exactly old runner
        self.correct = self.pred == self.y
        self.gold_margin = self.margin * (2*self.y-1)
        self.ce = np.logaddexp(0, -self.gold_margin)
        confusion = np.column_stack([(self.y == y) & (self.pred == p) for y, p in ((0, 0), (0, 1), (1, 0), (1, 1))]).astype(float)
        self.metrics = {"macro_f1": Estimate(float(macro_from_counts(confusion.sum(0))), macro_from_counts(bank.weights @ confusion)),
                        "accuracy": bank.mean(self.correct), "cross_entropy": bank.mean(self.ce),
                        "gold_logit_margin": bank.mean(self.gold_margin)}

    def json(self):
        return {"n": len(self.rows), "n_source_groups": len(self.bank.unique),
                **{k: e.json() for k, e in self.metrics.items()},
                "auc": float(roc_auc_score(self.y, self.margin)),
                "per_class_f1": f1_score(self.y, self.pred, labels=[0, 1], average=None, zero_division=0).tolist(),
                "ties": int((self.margin == 0).sum()), "predicted_positive_rate": float(self.pred.mean())}


def natural_difference(left, right):
    assert np.array_equal(left.y, right.y)
    harm = right.correct & ~left.correct
    rescue = ~right.correct & left.correct
    return {"direction": "left minus right; harm is right-correct to left-wrong",
            "metrics": {k: (left.metrics[k]-right.metrics[k]).json() for k in left.metrics},
            "harm": {**left.bank.mean(harm).json(), "count": int(harm.sum())},
            "rescue": {**left.bank.mean(rescue).json(), "count": int(rescue.sum())}}


class Correspondence:
    def __init__(self, quartets, margins, banks):
        self.quartets = quartets
        self.scores = np.asarray(margins, dtype=np.float64).reshape(len(quartets), 4)
        assert np.isfinite(self.scores).all()
        self.stats, self.interactions, self.values = {}, {}, {}
        for policy in POLICIES:
            ix = [i for i, q in enumerate(quartets) if q["policy"] == policy]
            ss = self.scores[ix]
            interaction = ss[:, 0] + ss[:, 3] - ss[:, 1] - ss[:, 2]
            correctness = (interaction > 0).astype(float) + .5*(interaction == 0)
            self.interactions[policy], self.values[policy] = interaction, correctness
            self.stats[policy] = {
                "quartet_accuracy": banks[policy].mean(correctness),
                "mean_interaction": banks[policy].mean(interaction),
                "tie_rate": banks[policy].mean(interaction == 0)}

    def json(self, head="membership"):
        out = {}
        for policy in POLICIES:
            ix = [i for i, q in enumerate(self.quartets) if q["policy"] == policy]
            score = self.scores[ix].ravel()
            out[policy] = {"n_quartets": len(ix), "n_rows": 4*len(ix),
                           **{k: e.json() for k, e in self.stats[policy].items()},
                           "row_auc": float(roc_auc_score(np.tile([1, 0, 0, 1], len(ix)), score)),
                           "ties": int((self.interactions[policy] == 0).sum()),
                           "interpretation": "Observed-dialogue provenance, not semantic fit or empathy" if head == "membership" else "Descriptive original-pair preference and nonadditivity of empathy output; NOT empathy correctness"}
        return out


def aligned_predictions(reader, rows, path):
    records = reader.jsonl(path)
    lookup = {r["id"]: r for r in records}
    assert len(lookup) == len(rows) == len(records), path
    assert set(lookup) == {r["id"] for r in rows}, path
    return {head: np.asarray([lookup[r["id"]][head+"_logits"] for r in rows], dtype=np.float64)
            for head in ("empathy", "membership")}


def fixed_seed_contrast(left, right):
    keys = left[SEEDS[0]].metrics
    return {"seeds": {str(s): natural_difference(left[s], right[s]) for s in SEEDS},
            "fixed_seed_mean": {k: average(left[s].metrics[k]-right[s].metrics[k] for s in SEEDS).json() for k in keys},
            "fixed_seed_harm": average(left[s].bank.mean(right[s].correct & ~left[s].correct) for s in SEEDS).json(),
            "fixed_seed_rescue": average(left[s].bank.mean(~right[s].correct & left[s].correct) for s in SEEDS).json(),
            "scope": "Mean of three fixed fitted runs; bootstrap data groups, not the population of training seeds"}


def fixed_aux_contrast(left, right):
    return {policy: {
        "seeds": {str(s): (left[s].stats[policy]["quartet_accuracy"]-right[s].stats[policy]["quartet_accuracy"]).json() for s in SEEDS},
        "fixed_seed_mean": average(left[s].stats[policy]["quartet_accuracy"]-right[s].stats[policy]["quartet_accuracy"] for s in SEEDS).json(),
        "direction": "left minus right quartet assignment accuracy, within this policy only"
    } for policy in POLICIES}


def intervention_effect(clean, ablated):
    return {"ce_cost": (ablated.metrics["cross_entropy"]-clean.metrics["cross_entropy"]).json(),
            "macro_f1_loss": (clean.metrics["macro_f1"]-ablated.metrics["macro_f1"]).json(),
            "accuracy_loss": (clean.metrics["accuracy"]-ablated.metrics["accuracy"]).json(),
            "gold_margin_decrease": (clean.metrics["gold_logit_margin"]-ablated.metrics["gold_logit_margin"]).json(),
            "correct_to_wrong": {"count": int((clean.correct & ~ablated.correct).sum()), **clean.bank.mean(clean.correct & ~ablated.correct).json()},
            "wrong_to_correct": {"count": int((~clean.correct & ablated.correct).sum()), **clean.bank.mean(~clean.correct & ablated.correct).json()}}


def load_mechanism(reader, rows, bank, tag, ordinary):
    arrays = reader.npz(RESULTS / "mechanism" / f"{tag}.npz")
    meta = reader.json(RESULTS / "mechanism" / f"{tag}.json")
    ids = [r["id"] for r in meta["rows"]]
    assert ids == [r["id"] for r in rows]
    expected = {f"{c}__{head}_logits" for c in CONDITIONS for head in ("empathy", "membership")}
    assert set(arrays) == expected, f"Condition completeness: {tag}"
    checks = meta["checks"]
    assert all(checks[k] for k in ("reconstruction_pass", "restore_original_exact", "baseline_replay_exact", "non_cls_unchanged"))
    assert checks["response_normmatch_invalid_rows"] == 0, "Cannot treat invalid response norm control as valid"
    metrics = {c: Natural(rows, arrays[f"{c}__empathy_logits"], bank) for c in CONDITIONS}
    clean = metrics["baseline"]
    for c in ("restore_original", "baseline_replay"):
        for h in ("empathy", "membership"):
            assert np.array_equal(arrays[f"{c}__{h}_logits"], arrays[f"baseline__{h}_logits"])
    output = {"conditions": {}, "engineering_checks": checks, "settings": meta["settings"],
              "ordinary_batch_vs_mechanism_baseline": {
                  "max_abs_logit_difference": float(np.max(np.abs(ordinary.logits-clean.logits))),
                  "prediction_disagreements": int((ordinary.pred != clean.pred).sum()),
                  "note": "Different batch sizes may produce small floating-point differences; intervention contrasts use their own baseline"}}
    baseline_aux = np.diff(arrays["baseline__membership_logits"], axis=1).ravel()
    for c in CONDITIONS:
        aux = np.diff(arrays[f"{c}__membership_logits"], axis=1).ravel()
        output["conditions"][c] = {"natural_empathy_head": metrics[c].json(),
                                  "effect_vs_baseline": intervention_effect(clean, metrics[c]),
                                  "membership_head_score_change": bank.mean(aux-baseline_aux).json(),
                                  "membership_interpretation": "Raw correspondence-logit change on original pairs, not human-label utility"}
    costs = {c: metrics[c].metrics["cross_entropy"]-clean.metrics["cross_entropy"] for c in CONDITIONS}
    specs = {"versus_random_mean": costs["remove_context"]-average([costs["random_norm_101"], costs["random_norm_202"]]),
             "versus_response_norm": costs["remove_context"]-costs["remove_response_normmatched"]}
    output["specificity_ce_cost"] = {k: v.json() for k, v in specs.items()}
    return output, metrics, costs, specs


def criteria(useful_main, useful_shuffle, seed_deltas, context_cost, spec_random, spec_response):
    conditions = {
        "mean_true_minus_main_macro_f1_at_least_0_02": useful_main["estimate"] >= .02,
        "true_minus_main_ci_lower_positive": useful_main["ci95"][0] > 0,
        "no_seed_true_minus_main_below_minus_0_01": all(x >= -.01 for x in seed_deltas),
        "mean_true_minus_shuffle_macro_f1_positive": useful_shuffle["estimate"] > 0,
        "true_minus_shuffle_ci_lower_positive": useful_shuffle["ci95"][0] > 0,
    }
    useful = all(conditions.values())
    mech = {"useful_improvement": useful,
            "true_context_removal_ce_cost_ci_lower_positive": context_cost["ci95"][0] > 0,
            "specificity_increment_vs_random_ci_lower_positive": spec_random["ci95"][0] > 0,
            "specificity_increment_vs_response_ci_lower_positive": spec_response["ci95"][0] > 0}
    return {"useful_improvement": {"pass": useful, "conditions": conditions},
            "mechanistic_improvement_support": {"pass": all(mech.values()), "conditions": mech},
            "informative_failure_route": {"pass": None, "status": "DESCRIPTIVE_EVIDENCE_ONLY_NO_NUMERIC_PASS_RULE_PREDECLARED"},
            "scope": "Local planning milestones, not official CS230 thresholds, publication eligibility or semantic-empathy proof"}


def freeze_sources():
    names = ("analyze_results.py", "protocol.json", "causal_protocol.json", "prepare_data.py", "preparation_manifest.json",
             "run_training.py", "engine.py", "source_channel.py")
    return {n: sha(ROOT/n) for n in names}


def freeze():
    path = ROOT / "analysis_freeze.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        assert old["sources"] == freeze_sources(), "Refusing to overwrite an inconsistent analysis freeze"
        return old
    if (RESULTS / "descriptive_summary.json").exists() or list((RESULTS / "predictions").glob("*.jsonl")):
        raise RuntimeError("Cannot retrospectively claim analysis frozen before neural prediction outputs")
    result = {"schema_version": "context-analysis-freeze-v1", "frozen_utc": datetime.now(timezone.utc).isoformat(),
              "sources": freeze_sources(), "bootstrap_draws": DRAWS, "bootstrap_seed": BOOT_SEED,
              "bootstrap_method": "Uniform multinomial counts of sorted-string source group IDs (natural) or quartet IDs within each policy; row-weighted resample; nonlinear macroF1 recomputed; data draws shared across three fixed runs",
              "gate_clarification_approved_pre_neural_by_root": {
                  "true_vs_shuffle": "Three-fixed-seed mean macroF1 difference>0 and paired CI lower>0; no extra2pp requirement",
                  "true_context_cost": "Three-fixed-seed mean true-label CE cost CI lower>0",
                  "specificity_DID": "Both random-mean and response-norm controls independently require three-fixed-seed mean DID CI lower>0",
                  "failure_route": "No posthoc numeric pass threshold; display quantitative evidence and uncertainty only"},
              "already_seen": "Old test texts and prior analyses, new CPU TFIDF/lexical test scores; no new neural prediction outputs consumed by this analysis",
              "output": "results/analysis_summary.json; all required raw results and engineering controls must be complete"}
    dump(path, result)
    return result


def self_check():
    # Synthetic fixtures only; exercise nonlinear F1, paired effects and gate failures.
    rows = [dict(id=str(i), label=i % 2, group=i // 2) for i in range(8)]
    bank = Bootstrap([r["group"] for r in rows], draws=200)
    logits = np.asarray([[0, (1 if r["label"] else -1)] for r in rows], dtype=float)
    good = Natural(rows, logits, bank)
    bad = Natural(rows, -logits, bank)
    assert good.metrics["macro_f1"].value == 1 and bad.metrics["macro_f1"].value == 0
    assert np.allclose((good.metrics["macro_f1"]-good.metrics["macro_f1"]).draws, 0)
    assert natural_difference(bad, good)["harm"]["count"] == 8
    assert intervention_effect(good, bad)["ce_cost"]["estimate"] > 0
    assert np.allclose((good.metrics["cross_entropy"]-bad.metrics["cross_entropy"]).draws, -1)
    e = lambda x, lo=None: {"estimate": x, "ci95": [x if lo is None else lo, x+.01]}
    passed = criteria(e(.03, .01), e(.02, .01), [.02, .03, .04], e(.1, .01), e(.1, .01), e(.1, .01))
    assert passed["mechanistic_improvement_support"]["pass"]
    assert not criteria(e(.03, .01), e(.02, .01), [-.011, .04, .06], e(.1), e(.1), e(.1))["useful_improvement"]["pass"]
    assert not criteria(e(.03, .01), e(.02, .01), [.03]*3, e(.1), e(.1), e(.01, -.01))["mechanistic_improvement_support"]["pass"]
    assert criteria(e(0, -.01), e(.02, .01), [0]*3, e(.1), e(.1), e(.1))["informative_failure_route"]["pass"] is None
    q = [dict(id=f"{p}{i}", policy=p) for p in POLICIES for i in range(3)]
    qb = {p: Bootstrap([x["id"] for x in q if x["policy"] == p], draws=200) for p in POLICIES}
    cs = Correspondence(q, np.tile([2, 0, 0, 2], len(q)), qb)
    assert all(cs.stats[p]["quartet_accuracy"].value == 1 for p in POLICIES)
    null = Correspondence(q, np.tile([3, 8, 5, 10], len(q)), qb)
    assert all(null.stats[p]["quartet_accuracy"].value == .5 for p in POLICIES)
    # Exercise the full mechanism-loading path with a label-free synthetic archive.
    arrays = {f"{c}__{h}_logits": logits.copy() for c in CONDITIONS for h in ("empathy", "membership")}
    arrays["remove_context__empathy_logits"] = -logits
    metadata = {"rows": [{"id": r["id"]} for r in rows], "settings": {},
                "checks": {k: True for k in ("reconstruction_pass", "restore_original_exact", "baseline_replay_exact", "non_cls_unchanged")}}
    metadata["checks"]["response_normmatch_invalid_rows"] = 0
    class FixtureReader:
        def npz(self, path):
            return arrays
        def json(self, path):
            return metadata
    out, _, costs, specificity = load_mechanism(FixtureReader(), rows, bank, "fixture", good)
    assert out["conditions"]["remove_context"]["effect_vs_baseline"]["ce_cost"]["estimate"] > 0
    assert np.isclose(costs["remove_context"].value, 1)
    assert np.isclose(specificity["versus_random_mean"].value, 1)
    assert out["ordinary_batch_vs_mechanism_baseline"]["prediction_disagreements"] == 0
    return {"status": "PASS", "scope": "Synthetic CPU fixtures only, no neural results read", "checks": 17}


def analyze():
    reader = Reader()
    frozen = reader.json(ROOT / "analysis_freeze.json")
    assert frozen["sources"] == freeze_sources(), "Frozen analysis/source changed"
    p = reader.json(ROOT / "protocol.json")
    causal = reader.json(ROOT / "causal_protocol.json")
    assert tuple(p["seeds"]) == SEEDS and p["training"]["steps"] == 400
    old = Path(p["old_root"])
    integrity = reader.json(RESULTS / "integrity.json")
    assert integrity["status"] == "PASS" and integrity["models_evaluated"] == 12
    assert integrity["all9_checkpoints_locked_before_test"] and integrity["parameters_unchanged_during_evaluation"]
    execution = reader.json(RESULTS / "execution_manifest.json")
    locked = reader.json(RESULTS / "final_checkpoint_manifest.json")
    assert len(locked["checkpoints"]) == 9
    assert locked["execution_manifest_sha256"] == sha(RESULTS / "execution_manifest.json")
    for relative, expected in integrity["prediction_hashes"].items():
        assert sha(reader.record(ROOT / relative)) == expected, relative
    for relative, expected in execution["sources"].items():
        assert sha(reader.record(ROOT / relative)) == expected, relative
    for relative, expected in execution["schedules"].items():
        assert sha(reader.record(ROOT / relative)) == expected, relative
    preparation = reader.json(ROOT / "preparation_manifest.json")
    for section in ("source_hashes", "data_hashes"):
        for path, expected in preparation[section].items():
            assert sha(reader.record(path)) == expected, path
    rows, quartets, banks, qbanks = {}, {}, {}, {}
    for split in ("val", "test"):
        rows[split] = reader.jsonl(ROOT / "data" / f"natural_{split}.jsonl")
        quartets[split] = reader.jsonl(ROOT / "data" / f"quartets_{split}.jsonl")
        banks[split] = Bootstrap([r["group"] for r in rows[split]])
        qbanks[split] = {policy: Bootstrap([q["id"] for q in quartets[split] if q["policy"] == policy]) for policy in POLICIES}
    natural, correspondence = {}, {}
    result = {"schema_version": "context-analysis-summary-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Exploratory continuation on previously inspected EPITOME texts; original-label empathy expression and dialogue provenance are separate targets",
              "statistics": {"natural": {s: banks[s].metadata() for s in banks},
                             "quartets": {s: {p: b.metadata() for p, b in qbanks[s].items()} for s in qbanks},
                             "seed_scope": "Three fixed trained runs, common data-resample draws; no seed-population CI; policies not pooled"},
              "natural": {}, "correspondence": {}, "correspondence_baselines": {}, "training": {},
              "natural_contrasts": {}, "correspondence_contrasts": {}, "mechanisms": {},
              "mechanism_training_contrasts": {}, "frozen_probe_selection": {},
              "natural_fixed_seed_mean": {}, "correspondence_fixed_seed_mean": {}}
    for split in ("val", "test"):
        natural[split], correspondence[split] = {}, {}
        result["natural"][split], result["correspondence"][split] = {}, {}
        flat = [r for q in quartets[split] for r in q["rows"]]
        for arm in ARMS:
            for seed in SEEDS:
                tag = f"{arm}_s{seed}"
                main = aligned_predictions(reader, rows[split], RESULTS / "predictions" / f"{tag}_{split}_natural.jsonl")
                auxiliary = aligned_predictions(reader, flat, RESULTS / "predictions" / f"{tag}_{split}_correspondence.jsonl")
                natural[split][tag] = Natural(rows[split], main["empathy"], banks[split])
                correspondence[split][tag] = {head: Correspondence(quartets[split], np.diff(auxiliary[head], axis=1).ravel(), qbanks[split])
                                             for head in ("empathy", "membership")}
                result["natural"][split][tag] = natural[split][tag].json()
                result["correspondence"][split][tag] = {h: c.json(h) for h, c in correspondence[split][tag].items()}
        result["natural_fixed_seed_mean"][split] = {
            arm: {metric: average(natural[split][f"{arm}_s{s}"].metrics[metric] for s in SEEDS).json()
                  for metric in ("macro_f1", "accuracy", "cross_entropy", "gold_logit_margin")} for arm in ARMS}
        result["correspondence_fixed_seed_mean"][split] = {
            arm: {head: {policy: {metric: average(correspondence[split][f"{arm}_s{s}"][head].stats[policy][metric] for s in SEEDS).json()
                                 for metric in ("quartet_accuracy", "mean_interaction", "tie_rate")} for policy in POLICIES}
                  for head in ("empathy", "membership")} for arm in ARMS}
    # Original response-only test baselines, aligned by stable pair identity.
    ro = {}
    result["response_only_original_test"] = {}
    for seed in SEEDS:
        path = reader.record(old / "results" / f"predictions_response_only_{seed}.csv")
        with path.open(newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        lookup = {r["pair"]: r for r in records}
        assert len(lookup) == len(records) == len(rows["test"])
        margins = []
        for r in rows["test"]:
            x = lookup[r["pair"]]
            assert int(x["label"]) == r["label"] and int(x["group"]) == r["group"]
            margins.append(float(x["margin"]))
        ro[seed] = Natural(rows["test"], np.column_stack([np.zeros(len(margins)), margins]), banks["test"])
        result["response_only_original_test"][str(seed)] = ro[seed].json()
    result["response_only_fixed_seed_mean"] = {k: average(ro[s].metrics[k] for s in SEEDS).json() for k in ro[SEEDS[0]].metrics}
    # Frozen neural probe and lexical scores share the identical, policy-specific quartet draws.
    baseline = {s: {} for s in ("val", "test")}
    lexical_records = reader.jsonl(ROOT / "data" / "lexical_predictions.jsonl")
    lexical_lookup = {r["quartet_id"]: r for r in lexical_records}
    lexical_metadata = reader.json(ROOT / "lexical_baselines.json")
    result["lexical_selection"] = {k: lexical_metadata[k] for k in ("selected_C", "lexical_C_grid", "vocabulary_size")}
    for split in ("val", "test"):
        for name, key in (("tfidf_cosine", "cosine_scores"), ("lexical_interaction", "lexical_scores")):
            ss = []
            for q in quartets[split]:
                rec = lexical_lookup[q["id"]]
                assert rec["row_ids"] == [r["id"] for r in q["rows"]]
                ss.extend(rec[key])
            baseline[split][name] = Correspondence(quartets[split], ss, qbanks[split])
    for seed in SEEDS:
        probe = reader.json(RESULTS / f"frozen_probe_s{seed}.json")
        result["frozen_probe_selection"][str(seed)] = {"selected_C": probe["selected_C"], "candidates": probe["candidates"],
                                                       "scope": "Train-fit StandardScaler plus L2 LogisticRegression; C selected only on mean DEV policy quartet accuracy"}
        for split in ("val", "test"):
            expected_ids = [r["id"] for q in quartets[split] for r in q["rows"]]
            out = probe["predictions"][split]
            assert out["ids"] == expected_ids
            baseline[split][f"frozen_probe_s{seed}"] = Correspondence(quartets[split], out["margins"], qbanks[split])
    for split in ("val", "test"):
        result["correspondence_baselines"][split] = {k: v.json() for k, v in baseline[split].items()}
        result["correspondence_baselines"][split]["additive_zero"] = {
            p: {"quartet_accuracy": .5, "tie_rate": 1., "meaning": "Algebraic null u(C)+v(R); does not exclude nonlinear lexical interactions"} for p in POLICIES}
    # Predefined comparisons. All arms/runs remain visible even if they perform poorly.
    comparisons = (("true_correspondence", "main_only"), ("true_correspondence", "shuffled_correspondence"),
                   ("true_correspondence", "initial"), ("main_only", "initial"), ("shuffled_correspondence", "initial"))
    for split in ("val", "test"):
        result["natural_contrasts"][split], result["correspondence_contrasts"][split] = {}, {}
        for left, right in comparisons:
            key = f"{left}_minus_{right}"
            a = {s: natural[split][f"{left}_s{s}"] for s in SEEDS}
            b = {s: natural[split][f"{right}_s{s}"] for s in SEEDS}
            result["natural_contrasts"][split][key] = fixed_seed_contrast(a, b)
            result["correspondence_contrasts"][split][key] = {
                h: fixed_aux_contrast({s: correspondence[split][f"{left}_s{s}"][h] for s in SEEDS},
                                      {s: correspondence[split][f"{right}_s{s}"][h] for s in SEEDS}) for h in ("membership", "empathy")}
        for name in ("tfidf_cosine", "lexical_interaction", "frozen_probe"):
            b = {s: baseline[split][f"frozen_probe_s{s}" if name == "frozen_probe" else name] for s in SEEDS}
            result["correspondence_contrasts"][split][f"true_correspondence_minus_{name}"] = {
                "membership": fixed_aux_contrast({s: correspondence[split][f"true_correspondence_s{s}"]["membership"] for s in SEEDS}, b)}
    for arm in ("true_correspondence", "main_only", "initial"):
        result["natural_contrasts"]["test"][f"{arm}_minus_original_response_only"] = fixed_seed_contrast(
            {s: natural["test"][f"{arm}_s{s}"] for s in SEEDS}, ro)
    # Training curves and gradient diagnostics are observations, not selection criteria.
    for arm in ARMS[1:]:
        for seed in SEEDS:
            tag = f"{arm}_s{seed}"
            record = reader.json(RESULTS / "training" / f"{tag}.json")
            assert record["complete"] and record["steps"] == 400 and len(record["training"]) == 400
            assert not record["selected_on_test"]
            assert record["auxiliary_head_unchanged"] == (arm == "main_only")
            assert record["checkpoint_sha256"] == locked["checkpoints"][tag]["sha256"]
            windows = []
            for end in (100, 200, 300, 400):
                records = record["training"][end-100:end]
                windows.append({"first_step": end-99, "last_step": end,
                                **{k: float(np.mean([r[k] for r in records])) for k in ("main_loss", "aux_loss", "combined_loss", "gradient_norm_before_clip")}})
            gradient = []
            for r in record["training"]:
                if r["gradient_diagnostic"] is not None:
                    g = {n: {**x, "weighted_aux_norm_lambda0_5": .5*x["aux_norm"]} for n, x in r["gradient_diagnostic"].items()}
                    gradient.append({"step": r["step"], "parameters": g})
            result["training"][tag] = {"dev_learning_curve": record["dev"], "loss_windows": windows,
                                       "gradient_diagnostics": gradient,
                                       "gradient_scope": "Raw aux norms/cosines are diagnostic; applied aux weight is0.5 (zero for main_only). No claim of causal interference from cosine alone.",
                                       "main_exposures": record["main_exposures"], "aux_exposures": record["aux_exposures"],
                                       "parameter_changes_l2": record["parameter_changes_l2"],
                                       "starting_state_hash": record["starting_state_hash"], "final_state_hash": record["final_state_hash"],
                                       "checkpoint_sha256": record["checkpoint_sha256"], "seconds": record["seconds"]}
    # Every intervention compares to its own same-batch baseline, not ordinary inference.
    mechanisms, costs, specs = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            tag = f"{arm}_s{seed}"
            out, mech, ce, specificity = load_mechanism(reader, rows["test"], banks["test"], tag, natural["test"][tag])
            result["mechanisms"][tag] = out
            mechanisms[tag], costs[tag], specs[tag] = mech, ce, specificity
    for left, right in comparisons:
        key = f"{left}_minus_{right}"
        result["mechanism_training_contrasts"][key] = {
            "context_ce_cost_difference": {
                "seeds": {str(s): (costs[f"{left}_s{s}"]["remove_context"]-costs[f"{right}_s{s}"]["remove_context"]).json() for s in SEEDS},
                "fixed_seed_mean": average(costs[f"{left}_s{s}"]["remove_context"]-costs[f"{right}_s{s}"]["remove_context"] for s in SEEDS).json()},
            "specificity_DID": {control: {
                "seeds": {str(s): (specs[f"{left}_s{s}"][control]-specs[f"{right}_s{s}"][control]).json() for s in SEEDS},
                "fixed_seed_mean": average(specs[f"{left}_s{s}"][control]-specs[f"{right}_s{s}"][control] for s in SEEDS).json()
            } for control in ("versus_random_mean", "versus_response_norm")}}
    context_mean = average(costs[f"true_correspondence_s{s}"]["remove_context"] for s in SEEDS)
    result["true_context_ce_cost_fixed_seed_mean"] = context_mean.json()
    m1 = result["natural_contrasts"]["test"]["true_correspondence_minus_main_only"]
    m2 = result["natural_contrasts"]["test"]["true_correspondence_minus_shuffled_correspondence"]
    did = result["mechanism_training_contrasts"]["true_correspondence_minus_main_only"]["specificity_DID"]
    result["decisions"] = criteria(m1["fixed_seed_mean"]["macro_f1"], m2["fixed_seed_mean"]["macro_f1"],
                                   [m1["seeds"][str(s)]["metrics"]["macro_f1"]["estimate"] for s in SEEDS],
                                   context_mean.json(), did["versus_random_mean"]["fixed_seed_mean"], did["versus_response_norm"]["fixed_seed_mean"])
    # Quantify the potential failure route WITHOUT inventing an after-results pass bar.
    failure_seed = {}
    failure_estimates = {k: [] for k in ("context_removal_macro_f1_rescue", "context_removal_accuracy_rescue", "context_removal_ce_improvement",
                                         "f1_rescue_over_random_mean", "f1_rescue_over_response_norm", "ce_rescue_over_random_mean", "ce_rescue_over_response_norm")}
    for seed in SEEDS:
        tag = f"true_correspondence_s{seed}"
        mm = mechanisms[tag]
        clean, removed = mm["baseline"], mm["remove_context"]
        ef = {"context_removal_macro_f1_rescue": removed.metrics["macro_f1"]-clean.metrics["macro_f1"],
              "context_removal_accuracy_rescue": removed.metrics["accuracy"]-clean.metrics["accuracy"],
              "context_removal_ce_improvement": -costs[tag]["remove_context"],
              "f1_rescue_over_random_mean": removed.metrics["macro_f1"]-average(mm[c].metrics["macro_f1"] for c in ("random_norm_101", "random_norm_202")),
              "f1_rescue_over_response_norm": removed.metrics["macro_f1"]-mm["remove_response_normmatched"].metrics["macro_f1"],
              "ce_rescue_over_random_mean": -specs[tag]["versus_random_mean"],
              "ce_rescue_over_response_norm": -specs[tag]["versus_response_norm"]}
        for k, value in ef.items():
            failure_estimates[k].append(value)
        failure_seed[str(seed)] = {k: v.json() for k, v in ef.items()}
    result["informative_failure_evidence"] = {
        "status": "DESCRIPTIVE_NOT_A_PASS_FAIL_GATE", "seeds": failure_seed,
        "fixed_seed_mean": {k: average(v).json() for k, v in failure_estimates.items()},
        "main_task_harm": m1,
        "auxiliary_learning": {k: result["correspondence_contrasts"]["test"][k]["membership"] for k in (
            "true_correspondence_minus_main_only", "true_correspondence_minus_shuffled_correspondence", "true_correspondence_minus_frozen_probe", "true_correspondence_minus_tfidf_cosine")},
        "interpretation": "Positive rescue means removal helped actual-label performance. Any story requires auxiliary learning, main-task harm and control-specific rescue considered jointly across seeds; failing the success gate alone is not informative causal evidence."}
    result["limitations"] = [
        "Observed dialogue membership is not a context-suitability label; no crossed pair has an invented empathy label.",
        "Quartet interaction removes additive single-text scores but permits nonlinear lexical/topic interactions and nonlinear classifier-head effects.",
        "Context-position values in the final layer already mix both segments; this intervention is not pure context semantics or all context use.",
        "All12heads in one fixed layer are removed together; no claim of a uniquely localized empathy circuit.",
        "Old test set has been repeatedly inspected; comparisons are exploratory despite prospectively fixed new training and analysis.",
        "Three fixed runs and one dataset do not establish generalization across training seeds, architectures, languages or human empathy judgments.",
        "Failure to reach a confidence or practical-effect threshold is not equivalence; uncertainty and every seed remain visible."]
    result["integrity"] = {"runner_status": integrity, "analysis_source_frozen": True,
                           "all_raw_records_complete_and_hash_checked": True,
                           "analysis_self_check": self_check(),
                           "parameter_evaluation_check": "Verified runner claims and same-batch restore/replay raw arrays; independent verifier required before report",
                           "independent_verification_required": True}
    result["consumed_hashes"] = reader.hashes
    result["analysis_source_sha256"] = sha(Path(__file__))
    dump(RESULTS / "analysis_summary.json", result)
    print(json.dumps({"output": str(RESULTS / "analysis_summary.json"), "sha256": sha(RESULTS / "analysis_summary.json"),
                      "decisions": result["decisions"]}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    elif args.freeze:
        self_check()
        print(json.dumps(freeze()))
    else:
        analyze()
