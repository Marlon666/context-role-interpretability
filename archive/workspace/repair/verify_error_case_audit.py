"""Independent CPU-only verification of the post-hoc error-case audit."""
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
INTERNAL = "value_early_1p0_gated"
FOCUSED = ["lora_focused_s17_step150_baseline", "lora_focused_s29_step150_baseline"]


def main():
    checks, failures, hashes = 0, [], {}
    derived = {}

    def check(name, condition, **detail):
        nonlocal checks
        checks += 1
        if not condition:
            failures.append({"check": name, **detail})

    def compare(name, actual, expected):
        if isinstance(expected, dict):
            for key, value in expected.items():
                if key not in actual:
                    check(name+"."+key, False, missing=True)
                else:
                    compare(name+"."+key, actual[key], value)
        else:
            check(name, actual == expected, expected=expected, actual=actual)

    def read(path, jsonl=False):
        data = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
        value = data.decode("utf-8")
        return [json.loads(line) for line in value.splitlines() if line.strip()] if jsonl else json.loads(value)

    try:
        saved = read(OUT/"error_case_audit.json")
        rows = read(ROOT/"data/test.jsonl", True) + read(ROOT/"data/stress.jsonl", True)
        by_id = {row["id"]: row for row in rows}
        check("unique_7680_rows", len(rows) == len(by_id) == 7680)
        predictions = {method: {p["id"]: p for p in read(OUT/"test"/(method+".jsonl"), True)} for method in ["baseline", INTERNAL]+FOCUSED}
        correct, ties, invalid = {}, {}, {}
        for method, items in predictions.items():
            check(method+".complete_ids", set(items) == set(by_id))
            correct[method], ties[method], invalid[method] = {}, {}, {}
            flags_ok = True
            for key, pred in items.items():
                row = by_id[key]
                choice = {32: "A", 33: "B"}.get(pred["top_token_id"], "other")
                tie = pred["logits"][0] == pred["logits"][1]
                ok = choice == row["correct_letter"] and not tie
                correct[method][key], ties[method][key], invalid[method][key] = ok, tie, choice == "other"
                flags_ok &= (pred["pred"] == choice and pred["strict_correct"] == ok and pred["tie"] == tie and pred["invalid"] == (choice == "other"))
            check(method+".all_flags_rebuilt_from_logits_and_top_id", flags_ok)
        for relative, expected_hash in saved["source_hashes"].items():
            path = ROOT.parent/relative
            check("source_hash."+relative, hashes[str(path)] == expected_hash)
        frozen = read(OUT/"frozen_selection.json")
        check("methods_were_dev_selected", set(saved["selected_methods"]) == {INTERNAL, *FOCUSED} <= {v["spec"]["id"] for v in frozen["selected"]})

        def counts(subset, method, include_family=True):
            harmed = [r for r in subset if correct["baseline"][r["id"]] and not correct[method][r["id"]]]
            result = {"n_rows": len(subset), "n_blocks": len({r["block_id"] for r in subset}),
                      "baseline_correct": sum(correct["baseline"][r["id"]] for r in subset),
                      "method_correct": sum(correct[method][r["id"]] for r in subset),
                      "harmed": len(harmed), "repaired": sum(not correct["baseline"][r["id"]] and correct[method][r["id"]] for r in subset),
                      "remaining_wrong": sum(not correct[method][r["id"]] for r in subset),
                      "harmed_blocks": len({r["block_id"] for r in harmed}),
                      "harmed_ties": sum(ties[method][r["id"]] for r in harmed),
                      "harmed_invalid": sum(invalid[method][r["id"]] for r in harmed),
                      "method_ties": sum(ties[method][r["id"]] for r in subset),
                      "method_invalid": sum(invalid[method][r["id"]] for r in subset)}
            if include_family:
                result["per_family"] = {}
                for family in sorted({r["family"] for r in subset}):
                    rr = [r for r in subset if r["family"] == family]
                    result["per_family"][str(family)] = {"family_name": rr[0]["family_name"], **counts(rr, method, False)}
            return result

        for group, record in saved["internal_per_group_and_family"].items():
            domain, condition = group.split("__")
            subset = [r for r in rows if r["domain"] == domain and r["condition"] == condition]
            compare("internal."+group, record, counts(subset, INTERNAL))
        lookup = {(r["block_id"], r["domain"], r.get("owner"), r.get("reporter"), r["order"]): r for r in rows if r["domain"] in ("support_neutral", "support_warm", "factual") and r["condition"] in ("self", "cross")}
        warm = sorted([r for r in rows if r["domain"] == "support_warm" and r["condition"] == "self" and correct["baseline"][r["id"]] and not correct[INTERNAL][r["id"]]], key=lambda r:r["id"])
        warm_stats = {"n_harmed_rows": len(warm), "n_harmed_blocks": len({r["block_id"] for r in warm}),
                      "method_correct_after_only_option_order_swap": 0, "baseline_correct_after_only_option_order_swap": 0,
                      "method_correct_neutral_same_context_and_order": 0, "method_correct_factual_same_context_and_order": 0,
                      "valid_wrong_choice_rows": sum(not ties[INTERNAL][r["id"]] and not invalid[INTERNAL][r["id"]] for r in warm),
                      "tie_rows": sum(ties[INTERNAL][r["id"]] for r in warm), "invalid_rows": sum(invalid[INTERNAL][r["id"]] for r in warm),
                      "harmed_ids": [r["id"] for r in warm]}
        margins = []
        for row in warm:
            prefix = (row["block_id"],)
            other = lookup[prefix+("support_warm", row["owner"], row["reporter"], 1-row["order"])]
            check(row["id"]+".only_option_order_swap", other["context"] == row["context"] and other["target"] == row["target"] and other["options"] == row["options"][::-1])
            warm_stats["method_correct_after_only_option_order_swap"] += correct[INTERNAL][other["id"]]
            warm_stats["baseline_correct_after_only_option_order_swap"] += correct["baseline"][other["id"]]
            for domain, field in (("support_neutral", "method_correct_neutral_same_context_and_order"), ("factual", "method_correct_factual_same_context_and_order")):
                related = lookup[prefix+(domain, row["owner"], row["reporter"], row["order"])]
                check(row["id"]+".matched_"+domain, related["context"] == row["context"] and related["target"] == row["target"] and related["gold_event"] == row["gold_event"])
                warm_stats[field] += correct[INTERNAL][related["id"]]
            logits = predictions["baseline"][row["id"]]["logits"]
            margins.append((logits[0]-logits[1]) * (1 if row["correct_letter"] == "A" else -1))
        warm_stats["baseline_correct_margin"] = {"min": min(margins), "median": median(margins), "max": max(margins), "n_at_most_one_logit": sum(x <= 1 for x in margins)}
        compare("warm_self_harm_diagnostics", saved["warm_self_harm_diagnostics"], warm_stats)
        derived["warm_self_harm_diagnostics"] = warm_stats

        for condition in ("self", "cross"):
            cells = defaultdict(dict)
            for row in rows:
                if row["condition"] == condition and row["domain"] in ("support_neutral", "support_warm", "factual"):
                    cells[(row["block_id"], row["owner"], row["reporter"], row["order"])][row["domain"]] = row
            patterns = Counter("".join(str(int(correct[INTERNAL][cell[d]["id"]])) for d in ("support_neutral", "support_warm", "factual")) for cell in cells.values())
            expected = {"tuple_order": ["support_neutral", "support_warm", "factual"], "pattern_counts": dict(patterns),
                        "among_warm_wrong": {"n_warm_wrong": sum(n for code,n in patterns.items() if code[1] == "0"),
                            "neutral_correct": sum(n for code,n in patterns.items() if code[1] == "0" and code[0] == "1"),
                            "factual_correct": sum(n for code,n in patterns.items() if code[1] == "0" and code[2] == "1"),
                            "both_neutral_and_factual_correct": patterns["101"]}}
            compare("paired_questions."+condition, saved["paired_question_patterns"][condition], expected)

        source = [r for r in rows if r["domain"] == "source_query" and r["condition"] == "control"]
        harm_sets, patterns = {}, {}
        for method in FOCUSED:
            expected = counts(source, method)
            expected["by_reporter_owner_relation"] = {relation: counts([r for r in source if (r["target"] == r["correct_person"]) == (relation == "self")], method) for relation in ("self", "cross")}
            harmed = [r for r in source if correct["baseline"][r["id"]] and not correct[method][r["id"]]]
            harm_sets[method] = {r["id"] for r in harmed}
            expected["harmed_ids"] = sorted(harm_sets[method])
            compare("focused_source."+method, saved["focused_source_per_seed_and_family"][method], expected)
            blocks = {r["block_id"] for r in harmed}
            wrong_counts = [sum(not correct[method][r["id"]] for r in source if r["block_id"] == block) for block in blocks]
            pattern = {"harmed_role_cells": len(blocks), "wrong_both_orders": wrong_counts.count(2), "wrong_one_order": wrong_counts.count(1),
                       "harmed_choices_equal_event_owner": sum(r["options"]["AB".index(predictions[method][r["id"]]["pred"])] == "The reporter was "+r["target"]+"." for r in harmed)}
            compare("focused_order."+method, saved["focused_source_order_patterns"][method], pattern)
            check(method+".all_harms_cross", all(r["target"] != r["correct_person"] for r in harmed))
            patterns[method] = pattern
        shared = sorted(harm_sets[FOCUSED[0]] & harm_sets[FOCUSED[1]])
        compare("focused_overlap", saved["focused_source_harmed_overlap"], {"shared_row_count": len(shared), "shared_ids": shared})
        derived["focused_source_order_patterns"] = patterns
        derived["focused_source_harmed_overlap"] = len(shared)
        neutral_remaining = sorted(r["id"] for r in rows if r["domain"] == "support_neutral" and r["condition"] == "cross" and not correct[INTERNAL][r["id"]])
        expected_example_ids = [warm[0]["id"], shared[0], neutral_remaining[0]]
        compare("deterministic_example_ids", [item["id"] for item in saved["representative_examples"]], expected_example_ids)
        for example in saved["representative_examples"]:
            row = by_id[example["id"]]
            compare(example["id"]+".data", example, {key: row[key] for key in ("id", "block_id", "family", "family_name", "user", "context", "target", "gold_answer", "correct_letter")})
            compare(example["id"]+".baseline", predictions["baseline"][row["id"]], example["baseline"])
            for method, pred in example["methods"].items():
                compare(example["id"]+method, predictions[method][row["id"]], pred)
            related = [r for r in rows if r["block_id"] == row["block_id"] and r.get("owner") == row.get("owner") and r.get("reporter") == row.get("reporter")]
            compare(example["id"]+".complete_related_ids", sorted(r["id"] for r in example["related_question_and_order_rows"]), sorted(r["id"] for r in related))
            for entry in example["related_question_and_order_rows"]:
                raw = by_id[entry["id"]]
                compare(entry["id"]+".metadata", entry, {key: raw[key] for key in ("id", "domain", "order", "correct_letter")})
                compare(entry["id"]+".baseline", predictions["baseline"][entry["id"]], entry["baseline"])
                for method, pred in entry["methods"].items():
                    compare(entry["id"]+method, predictions[method][entry["id"]], pred)
        check("source_control_internal_is_noop", all(predictions[INTERNAL][r["id"]]["masked_tokens"] == 0 and correct[INTERNAL][r["id"]] == correct["baseline"][r["id"]] for r in source))
    except Exception as error:
        check("required_input_or_global_check", False, error=repr(error))
    report = {"status": "PASS" if checks and not failures else "FAIL", "checks": checks, "failures": failures,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "input_sha256": hashes,
              "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "derived": derived,
              "interpretation_limits": ["This is a post-hoc description of fixed predictions, not a new causal intervention or a changed success gate.",
                  "Warm self harms are option-order sensitive in these paired tests; this does not prove that role representations were preserved or identify a unique internal cause.",
                  "Source harm persisting across both orders is not by itself proof of lost role representations. The owner is the only alternative answer in these two-person choices.",
                  "Both-orders-wrong counts concern cells with at least one newly harmed row; they need not have two newly harmed rows.",
                  "The main internal method skips source-query interventions by a fixed question rule; source preservation there is not evidence for unconditional suppression.",
                  "The two LoRA methods are dev-selected step150 checkpoints; they must not be conflated with the fixed-step300 factorial supplement."]}
    destination = OUT/"verification_error_case_audit.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": checks, "failures": failures[:5], "report": str(destination)}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
