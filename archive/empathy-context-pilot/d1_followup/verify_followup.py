"""Independent CPU-only audit of saved D1 follow-up results.

Uses only Python's standard library and NumPy. Does not import the experiment,
load a model, run GPU work, or alter original experiment results. Missing inputs
are a failure, never a skipped/pass result. Exit codes: 0 pass, 1 check failure,
2 missing/unreadable required input.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
OUTPUT = ROOT / "results" / "verification_followup.json"
TOLERANCE = 1e-6
REPLAY_TOLERANCE = 1e-5
EXPECTED_SEEDS = (17, 29, 43)
EXPECTED_QUARTETS = 193
EXPECTED_RANDOM_SETS = 20


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def check(self, name: str, ok: bool, **detail) -> None:
        self.items.append({"name": name, "passed": bool(ok), **detail})

    def equal(self, name: str, observed, expected) -> None:
        self.check(name, observed == expected, observed=observed, expected=expected)

    def close(self, name: str, observed, expected, tolerance=TOLERANCE) -> None:
        actual = float(observed)
        target = float(expected)
        finite = math.isfinite(actual) and math.isfinite(target)
        error = abs(actual - target) if finite else None
        self.check(name, finite and error < tolerance,
                   observed=actual if math.isfinite(actual) else str(actual),
                   expected=target if math.isfinite(target) else str(target),
                   absolute_error=error, tolerance=tolerance)

    def failure(self, name: str, exc: Exception) -> None:
        self.check(name, False, exception=type(exc).__name__, message=str(exc))

    def array_close(self, name: str, observed, expected, tolerance=TOLERANCE) -> None:
        actual = np.asarray(observed, dtype=np.float64)
        target = np.asarray(expected, dtype=np.float64)
        same_shape = actual.shape == target.shape
        finite = bool(np.isfinite(actual).all() and np.isfinite(target).all())
        error = float(np.max(np.abs(actual - target))) if same_shape and finite and actual.size else None
        self.check(name, same_shape and finite and error is not None and error < tolerance,
                   observed_shape=list(actual.shape), expected_shape=list(target.shape),
                   maximum_absolute_error=error, tolerance=tolerance)


def recovery(delta, forward, reverse) -> dict[str, float]:
    """Recompute directly from saved arrays, casting before all arithmetic."""
    d = np.asarray(delta, dtype=np.float64)
    f = np.asarray(forward, dtype=np.float64)
    r = np.asarray(reverse, dtype=np.float64)
    if d.ndim != 1 or f.shape != d.shape or r.shape != d.shape or d.size == 0:
        raise ValueError(f"Invalid vector shapes: delta={d.shape}, f={f.shape}, r={r.shape}")
    if not all(np.isfinite(x).all() for x in (d, f, r)):
        raise ValueError("Nonfinite raw delta or intervention effect")
    denominator = max(float(np.dot(d, d) / d.size), 1e-20)
    forward_error = float(np.dot(d - f, d - f) / d.size)
    reverse_error = float(np.dot(d - r, d - r) / d.size)
    return {
        "F": 1.0 - (forward_error + reverse_error) / (2.0 * denominator),
        "forward_F": 1.0 - forward_error / denominator,
        "reverse_F": 1.0 - reverse_error / denominator,
        "rms_delta": float(np.linalg.norm(d) / math.sqrt(d.size)),
    }


def check_summary(audit: Audit, name: str, saved: dict, d, f, r, groups) -> dict:
    calc = recovery(d, f, r)
    g = np.asarray(groups)
    if g.ndim != 1 or len(g) != len(d):
        raise ValueError(f"{name}: group shape does not match delta")
    for metric, value in calc.items():
        audit.close(f"{name}.{metric}", saved[metric], value)
    audit.equal(f"{name}.n_pairs", saved["n_pairs"], len(d))
    audit.equal(f"{name}.n_groups", saved["n_groups"], len(np.unique(g)))
    return calc


def check_random(audit: Audit, name: str, saved: dict, delta, f, r, selected_f: float) -> None:
    rf = np.asarray(f)
    rr = np.asarray(r)
    if rf.shape != (EXPECTED_RANDOM_SETS, len(delta)) or rr.shape != rf.shape:
        raise ValueError(f"{name}: expected 20 random vectors, got {rf.shape} and {rr.shape}")
    random_f = np.array([recovery(delta, a, b)["F"] for a, b in zip(rf, rr)])
    mean = float(random_f.mean(dtype=np.float64))
    audit.close(f"{name}.random_mean_F", saved["random_mean_F"], mean)
    audit.close(f"{name}.advantage.difference", saved["advantage"]["difference"], selected_f - mean)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def metadata_checks(audit: Audit, data_audit: dict, metadata: dict) -> None:
    n = data_audit["n_original"]
    rows = metadata["confirmation"][:n]
    quartets = data_audit["quartets"]
    pairs = quartets["row_pairs"]
    audit.equal("E4.quartet_count", len(pairs), EXPECTED_QUARTETS)
    audit.equal("E4.reported_quartet_count", quartets["n_quartets"], len(pairs))
    indices = [i for pair in pairs for i in pair]
    valid_pairs = all(len(pair) == 2 and all(isinstance(i, int) and 0 <= i < n for i in pair) for pair in pairs)
    audit.check("E4.valid_pair_indices", valid_pairs, n_original=n)
    if not valid_pairs:
        raise ValueError("Invalid E4 row pair indices")
    groups = [rows[i]["group"] for i in indices]
    audit.equal("E4.unique_source_groups", len(set(groups)), 2 * len(pairs))
    audit.equal("E4.reported_source_groups", quartets["source_groups"], len(set(groups)))
    lengths = [(rows[i]["response_tokens"], rows[j]["response_tokens"]) for i, j in pairs]
    bad = [k for k, (a, b) in enumerate(lengths) if a != b]
    audit.check("E4.equal_response_lengths", not bad, mismatched_quartet_indices=bad)
    audit.equal("original.source_group_count", len({r["group"] for r in rows}), data_audit["n_groups"])


def seed_checks(audit: Audit, seed: int, saved: dict, raw, original: dict, quartet_count: int, replay) -> None:
    tag = f"seed_{seed}"
    audit.equal(f"{tag}.seed", saved["seed"], seed)
    checks = saved["checks"]
    required = ["original_reconstruction", "donor_reconstruction", "all_source_equals_last", "self_source", "self_head"]
    required += ["self_hybrid_" + name for name in ("pattern", "value", "both")]
    required += ["hybrid_full_equivalence_" + name for name in ("equal_mask_donors", "mask", "shuffle")]
    for name in required:
        audit.check(f"{tag}.implementation_present.{name}", name in checks)
    for name, value in checks.items():
        v = float(value)
        audit.check(f"{tag}.implementation.{name}", math.isfinite(v) and 0 <= v < REPLAY_TOLERANCE,
                    observed=v if math.isfinite(v) else str(v), tolerance=REPLAY_TOLERANCE)

    d = raw["original_delta"]
    g = raw["groups"]
    g0 = raw["original_groups"]
    e1_calculated = {}
    for name, result in saved["E1"].items():
        if "F" not in result:
            continue
        e1_calculated[name] = check_summary(audit, f"{tag}.E1.{name}", result, d,
                                           raw[f"E1_{name}_f"], raw[f"E1_{name}_r"], g)
    audit.close(f"{tag}.E1.last_minus_full", saved["E1"]["last_minus_full"]["difference"],
                e1_calculated["last_only"]["F"] - e1_calculated["all_six"]["F"])
    audit.close(f"{tag}.E1.reproduce_v2_D1", e1_calculated["all_six"]["F"],
                original["directions"]["D1"]["F"], REPLAY_TOLERANCE)

    for source, result in saved["E2_sources"].items():
        name = f"{tag}.E2_sources.{source}"
        calc = check_summary(audit, name, result, d, raw[f"source_{source}_f"], raw[f"source_{source}_r"], g)
        if source != "all":
            check_random(audit, name, result, d, raw[f"source_{source}_random_f"], raw[f"source_{source}_random_r"], calc["F"])

    for family, result in saved["E2_hybrids"].items():
        name = f"{tag}.E2_hybrids.{family}"
        hd = raw[f"hybrid_{family}_delta"]
        hg = raw[f"hybrid_{family}_groups"]
        calculated = {}
        for branch in ("pattern", "value", "both"):
            calculated[branch] = check_summary(audit, f"{name}.{branch}", result[branch], hd,
                                               raw[f"hybrid_{family}_{branch}_f"], raw[f"hybrid_{family}_{branch}_r"], hg)
        audit.close(f"{name}.pattern_minus_value", result["pattern_minus_value"]["difference"],
                    calculated["pattern"]["F"] - calculated["value"]["F"])
        interaction = np.stack([
            np.asarray(raw[f"hybrid_{family}_both_{side}"], dtype=np.float64)
            - np.asarray(raw[f"hybrid_{family}_pattern_{side}"], dtype=np.float64)
            - np.asarray(raw[f"hybrid_{family}_value_{side}"], dtype=np.float64)
            for side in ("f", "r")
        ])
        interaction_rms = float(np.linalg.norm(interaction) / math.sqrt(interaction.size))
        audit.close(f"{name}.normalized_interaction_rms", result["normalized_interaction_rms"],
                    interaction_rms / max(calculated["both"]["rms_delta"], 1e-20))
        audit.close(f"{name}.signal", result["signal"], calculated["both"]["rms_delta"] / saved["baseline_margin_sd"])

    for family, result in saved["E3"].items():
        dc = raw[f"{family}_delta_context"]
        dr = raw[f"{family}_delta_response"]
        for subset in ("all_six", "last_only"):
            name = f"{tag}.E3.{family}.{subset}"
            prefix = f"{family}_{subset}"
            rec = result[subset]
            fc = check_summary(audit, name, rec, dc, raw[prefix + "_f"], raw[prefix + "_r"], g0)
            fr = check_summary(audit, name + ".response", rec["response"], dr,
                               raw[prefix + "_response_f"], raw[prefix + "_response_r"], g0)
            check_random(audit, name, rec, dc, raw[prefix + "_random_f"], raw[prefix + "_random_r"], fc["F"])
            audit.close(name + ".selectivity", rec["selectivity"], fc["F"] - fr["F"])
        audit.close(f"{tag}.E3.{family}.signal", result["signal"], fc["rms_delta"] / saved["baseline_margin_sd"])
        audit.close(f"{tag}.E3.{family}.response_signal", result["response_signal"], fr["rms_delta"] / saved["baseline_margin_sd"])
        audit.close(f"{tag}.E3.{family}.rms_response_delta", result["rms_response_delta"], fr["rms_delta"])

    qi = raw["E4_interaction"]
    qg = raw["E4_groups"]
    audit.equal(f"{tag}.E4.raw_interaction_count", len(qi), quartet_count)
    audit.check(f"{tag}.E4.unique_quartet_groups", np.array_equal(qg, np.arange(quartet_count)))
    audit.equal(f"{tag}.E4.reported_quartets", saved["E4"]["n_quartets"], quartet_count)
    ma = np.asarray(replay["margin_A"], dtype=np.float64)
    mb = np.asarray(replay["margin_B"], dtype=np.float64)
    if ma.shape != (2 * quartet_count,) or mb.shape != ma.shape:
        raise ValueError(f"Unexpected E4 replay margins: {ma.shape}, {mb.shape}")
    if not np.isfinite(ma).all() or not np.isfinite(mb).all():
        raise ValueError("Nonfinite E4 replay margins")
    context_contrasts = ma - mb
    rebuilt_interaction = context_contrasts[:quartet_count] - context_contrasts[quartet_count:]
    audit.array_close(f"{tag}.E4.replayed_four_cell_difference", replay["interaction"], rebuilt_interaction, REPLAY_TOLERANCE)
    audit.array_close(f"{tag}.E4.original_interaction_reproduced", qi, rebuilt_interaction, REPLAY_TOLERANCE)
    context_rms = float(np.linalg.norm(context_contrasts) / math.sqrt(context_contrasts.size))
    interaction_rms = float(np.linalg.norm(rebuilt_interaction) / math.sqrt(rebuilt_interaction.size))
    four_cell_sd = float(np.std(np.concatenate([ma, mb]), dtype=np.float64))
    audit.close(f"{tag}.E4.context_delta_rms", saved["E4"]["context_delta_rms"], context_rms, REPLAY_TOLERANCE)
    audit.close(f"{tag}.E4.signal", saved["E4"]["signal"], interaction_rms / max(four_cell_sd, 1e-20), REPLAY_TOLERANCE)
    audit.close(f"{tag}.E4.interaction_over_context_rms", saved["E4"]["interaction_over_context_rms"],
                interaction_rms / max(context_rms, 1e-20), REPLAY_TOLERANCE)
    for subset in ("all_six", "last_only"):
        name = f"{tag}.E4.{subset}"
        rec = saved["E4"][subset]
        calc = check_summary(audit, name, rec, qi, raw[f"E4_{subset}_f"], raw[f"E4_{subset}_r"], qg)
        check_random(audit, name, rec, qi, raw[f"E4_{subset}_random_f"], raw[f"E4_{subset}_random_r"], calc["F"])
    audit.close(f"{tag}.E4.interaction_rms", saved["E4"]["interaction_rms"], calc["rms_delta"])


def write_report(audit: Audit, missing: list[str], input_hashes: dict) -> bool:
    failures = [item for item in audit.items if not item["passed"]]
    passed = not failures and not missing and bool(audit.items)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "independent_runtime": "Python standard library and NumPy, CPU only; no experiment-module or torch imports",
        "checks_total": len(audit.items),
        "checks_passed": sum(item["passed"] for item in audit.items),
        "checks_failed": len(failures),
        "missing_inputs": missing,
        "failures": failures,
        "checks": audit.items,
        "input_sha256": input_hashes,
        "verifier_sha256": sha256(Path(__file__)),
        "limitations": [
            "This verifies saved scalar metrics against saved raw deltas/effects; it does not independently replay model interventions.",
            "Confidence-interval endpoints are not independently recomputed by this verifier. Bootstrap unit/paired-draw logic was separately reviewed read-only.",
            "E4 four-cell margins come from a separately run model replay supplied to this CPU verifier. The verifier independently reconstructs its difference-of-differences and compares it to original effects; it does not itself run that model replay.",
            "E4 disjoint groups and equal lengths are verified from saved pairing indices and original metadata. This does not replace a fresh external dataset."
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(OUTPUT)
    print(json.dumps({"status": report["status"], "checks": len(audit.items), "failures": len(failures),
                      "missing_inputs": missing, "output": str(OUTPUT)}, ensure_ascii=False))
    return passed


def main() -> int:
    audit = Audit()
    paths = [ROOT / "protocol.json", ROOT / "results/start.json", ROOT / "results/data_audit.json",
             BASE / "mechanistic_v2/data/meta.json"]
    for seed in EXPECTED_SEEDS:
        paths += [ROOT / f"results/seed_{seed}.json", ROOT / f"results/effects_{seed}.npz", ROOT / f"results/quartet_replay_{seed}.npz",
                  BASE / f"mechanistic_v2/results/confirmation_{seed}.json"]
    missing = [str(path) for path in paths if not path.is_file()]
    hashes = {str(path): sha256(path) for path in paths if path.is_file()}
    if missing:
        write_report(audit, missing, hashes)
        return 2

    try:
        protocol = read_json(ROOT / "protocol.json")
        start = read_json(ROOT / "results/start.json")
        data_audit = read_json(ROOT / "results/data_audit.json")
        metadata = read_json(BASE / "mechanistic_v2/data/meta.json")
        audit.equal("protocol.sha256_frozen", sha256(ROOT / "protocol.json"), start["protocol_sha256"])
        audit.equal("protocol.seeds", protocol["seeds"], list(EXPECTED_SEEDS))
        metadata_checks(audit, data_audit, metadata)
    except Exception as exc:
        audit.failure("required_metadata_unreadable_or_invalid", exc)
        write_report(audit, [], hashes)
        return 2

    for seed in EXPECTED_SEEDS:
        try:
            saved = read_json(ROOT / f"results/seed_{seed}.json")
            original = read_json(BASE / f"mechanistic_v2/results/confirmation_{seed}.json")
            with np.load(ROOT / f"results/effects_{seed}.npz", allow_pickle=False) as raw, \
                 np.load(ROOT / f"results/quartet_replay_{seed}.npz", allow_pickle=False) as replay:
                seed_checks(audit, seed, saved, raw, original, data_audit["quartets"]["n_quartets"], replay)
        except Exception as exc:
            audit.failure(f"seed_{seed}.required_data_or_check_error", exc)

    manifest_path = ROOT / "results/manifest.json"
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            for relative, expected_hash in manifest.items():
                path = ROOT / relative
                audit.check(f"manifest.{relative}.exists", path.is_file())
                if path.is_file():
                    audit.equal(f"manifest.{relative}.sha256", sha256(path), expected_hash)
            hashes[str(manifest_path)] = sha256(manifest_path)
        except Exception as exc:
            audit.failure("manifest_read_or_check_error", exc)
    return 0 if write_report(audit, [], hashes) else 1


if __name__ == "__main__":
    sys.exit(main())
