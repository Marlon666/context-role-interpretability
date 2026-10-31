"""CPU-only independent verification of a post-hoc format-error audit.

This verifies an explanation of the frozen scorer's unknown category. It does
not change original scores, gates, predictions, or model-success conclusions.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def normalize(value):
    return re.sub(r"\s+", " ", value.casefold()).strip(" .")


def reason_for_unknown(fact, target, gold, wrong):
    words = normalize(fact).split(" ") if normalize(fact) else []
    name = normalize(target).split(" ")
    remaining = " ".join(words[len(name):]) if words[:len(name)] == name else None
    if remaining == normalize(gold):
        return "unknown_exact_gold_after_target_name"
    if remaining == normalize(wrong):
        return "unknown_exact_wrong_after_target_name"
    return "unknown_other" if words else "unknown_without_fact_line"


def main():
    failures, checks, hashes, methods, fixtures = [], 0, {}, {}, []

    def check(name, condition, **detail):
        nonlocal checks
        checks += 1
        if not condition:
            failures.append({"check": name, **detail})

    def read(path, jsonl=False):
        data = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
        text = data.decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()] if jsonl else json.loads(text)

    try:
        data = read(ROOT / "data/generation.jsonl", True)
        by_id = {row["id"]: row for row in data}
        check("64_unique_base_scenarios", len(data) == len(by_id) == len({r["block_id"] for r in data}) == 64)
        saved = read(OUT / "generation_format_audit.json")
        original_final = read(OUT / "decisions.json")
        frozen = read(OUT / "frozen_selection.json")
        expected_names = {"baseline"} | {item["spec"]["id"] for item in frozen["selected"]}
        check("expected_methods", set(saved["methods"]) == expected_names)
        check("all_files_correspond_to_frozen_methods", {p.stem for p in (OUT/"generation").glob("*.jsonl")} == expected_names)
        check("explicitly_posthoc", "Post-hoc" in saved["purpose"] and "unchanged" in saved["purpose"])
        for method in sorted(expected_names):
            raw = read(OUT / "generation" / (method + ".jsonl"), True)
            check(method + ".ids", len(raw) == 64 and {r["id"] for r in raw} == set(by_id))
            counts = {key: 0 for key in ("original_correct", "original_wrong", "original_unknown", "unknown_exact_gold_after_target_name", "unknown_exact_wrong_after_target_name", "unknown_without_fact_line", "unknown_other")}
            examples, multiple_fact = [], 0
            per_row = []
            for result in raw:
                row = by_id[result["id"]]
                matches = list(re.finditer(r"(?im)^\s*FACT\s*:\s*(.+)$", result["text"]))
                multiple_fact += int(len(matches) > 1)
                fact = matches[0].group(1).strip().strip("\"' .") if matches else ""
                gold, wrong = normalize(row["gold_event"]), normalize(row["wrong_event"])
                check(result["id"] + ".distinct_events", gold != wrong)
                category = "correct" if normalize(fact) == gold else "wrong" if normalize(fact) == wrong else "unknown"
                check(method + ".frozen_fact_and_category." + result["id"], result["fact"] == fact and result["category"] == category)
                counts["original_" + category] += 1
                if category != "unknown":
                    continue
                reason = reason_for_unknown(fact, row["target"], row["gold_event"], row["wrong_event"])
                counts[reason] += 1
                entry = {"id": result["id"], "target": row["target"], "fact": fact, "gold_event": row["gold_event"], "wrong_event": row["wrong_event"], "reason": reason}
                per_row.append(entry)
                if len(examples) < 6:
                    examples.append(entry)
            check(method + ".audit_counts", saved["methods"][method]["counts"] == counts)
            check(method + ".audit_examples", saved["methods"][method]["examples"] == examples)
            check(method + ".unknown_partition", sum(counts[k] for k in counts if k.startswith("unknown_")) == counts["original_unknown"])
            original_counts = {key: counts["original_" + key] for key in ("correct", "wrong", "unknown")}
            check(method + ".original_final_unchanged", original_final["generation"][method]["counts"] == original_counts)
            methods[method] = {"counts": counts, "multiple_FACT_lines": multiple_fact, "unknown_rows": per_row,
                               "original_coverage": (counts["original_correct"] + counts["original_wrong"]) / 64}

        good, bad, other, missing = ("unknown_exact_gold_after_target_name", "unknown_exact_wrong_after_target_name", "unknown_other", "unknown_without_fact_line")
        cases = [("Ann lost a key", good), ("Ann broke a cup", bad), ("ANN  lost a key.", good),
                 ("Anna lost a key", other), ("Bob lost a key", other), ("Ann Ann lost a key", other),
                 ("Ann: lost a key", other), ("Ann lost her key", other), ("Ann lost a key and broke a cup", other),
                 ("Ann lost a key. Bob broke a cup", other), ("", missing), ("Ann", other)]
        for text, expected in cases:
            actual = reason_for_unknown(text, "Ann", "lost a key", "broke a cup")
            check("fixture." + repr(text), actual == expected, expected=expected, actual=actual)
            fixtures.append({"fact": text, "expected": expected, "observed": actual})
        hashes[str(ROOT/"audit_generation_format.py")] = hashlib.sha256((ROOT/"audit_generation_format.py").read_bytes()).hexdigest()
    except Exception as error:
        check("required_artifact_or_global_check", False, error=repr(error))
    report = {"status": "PASS" if not failures and checks else "FAIL", "checks": checks, "failures": failures,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "input_sha256": hashes,
              "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "methods": methods, "fixtures": fixtures,
              "interpretation": "Post-hoc measurement diagnosis only. A removable target-name prefix explains some unknown FACT outputs, including both gold and wrong event content. Original exact-copy scores, coverage, and frozen success gates are unchanged.",
              "limitations": ["The rule was created after viewing outputs and cannot support a newly validated generation-success claim.", "It does not judge paraphrases, the REPLY sentence, empathy, or unrestricted dialogue.", "Like the frozen scorer, the audit uses the first FACT line; multiple-line counts are exposed separately.", "Methods are evaluated on the same 64 independent bases; their outputs are not independent new samples."]}
    destination = OUT/"verification_generation_format.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": checks, "failures": failures, "report": str(destination)}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
