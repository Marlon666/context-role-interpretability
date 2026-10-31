"""CPU-only faithful symbolic/token preparation for the Mixing reproduction.

Public API: build_pairs(split=None, tasks=None), encode_pair(pair, tokenizer),
prepare(), self_check(pairs=None). No model weights are imported or loaded.
Original vocabulary/classes and selected original function ASTs are read-only.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
UPSTREAM = ROOT / "upstream" / "mixing-mechs"
P = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(UPSTREAM))
from grammar.grammar import BindingTask  # noqa: E402
from grammar.schemas import SCHEMA_BOXES, SCHEMA_MUSIC_PERFORMANCE  # noqa: E402

TASKS = {
    "boxes_answer_box": (SCHEMA_BOXES, [0], 1),
    "boxes_answer_object": (SCHEMA_BOXES, [1], 0),
    "music_answer_instrument": (SCHEMA_MUSIC_PERFORMANCE, [0, 1], 2),
}
FORMATS = tuple(P["formats"])
TAIL = [-1, -4, -6, -8]
OFFICIAL_FUNCTIONS = [
    "_get_indices_for_querying",
    "sample_answerable_question_template",
    "ppkn_simpler_counterfactual_template_split_key_loc",
    "ppkn_simpler_counterfactual_template_split_key_loc_new_payload",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


class StableRandom(random.Random):
    """Only choice list order changes: upstream constructs choices from sets."""
    def choice(self, seq):
        return super().choice(sorted(seq))


def _stream_seed(split, task):
    raw = f"{P['sampling']['seed']}|{split}|{task}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _official_namespace(rng):
    path = UPSTREAM / "training.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in OFFICIAL_FUNCTIONS]
    assert {n.name for n in nodes} == set(OFFICIAL_FUNCTIONS)
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
                    names=[ast.alias(name="annotations")], level=0)] + nodes,
                    type_ignores=[])
    ns = {"random": rng}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    return ns


def _matrix(inp, schema, n):
    return [[inp[f"Object.{cat}.{i}"] for cat in range(len(schema.categories))]
            for i in range(n)]


def _render(schema, matrix, query_row, query_categories, answer_category):
    bt = BindingTask(matrix, schema.categories, schema.templates)
    key = "ordering_" + "".join(map(str, range(len(schema.categories))))
    context = (bt.format_prefix(schema.templates.prefix) if schema.templates.prefix else "")
    context += bt.define_by_key(key)
    query_key = "Q:" + "_".join(sorted(schema.categories[c] for c in query_categories))
    query_key += " A:" + schema.categories[answer_category]
    mapping = dict(zip(schema.categories, matrix[query_row]))
    question = schema.templates.queries[query_key].question.format(**mapping)
    return {"matrix": matrix, "context": context, "question": question,
            "raw_input": context + " " + question + " Answer:",
            "gold": matrix[query_row][answer_category], "query_row": query_row,
            "candidates": [row[answer_category] for row in matrix]}


class SymbolicForward:
    def __init__(self, schema, n, query_categories, answer_category):
        self.schema, self.n = schema, n
        self.q, self.ans = query_categories, answer_category

    def run_forward(self, inp):
        matrix = _matrix(inp, self.schema, self.n)
        rows = [i for i, row in enumerate(matrix)
                if all(row[c] == inp[f"Object.{c}.Query"] for c in self.q)]
        assert len(rows) == 1
        rendered = _render(self.schema, matrix, rows[0], self.q, self.ans)
        return {"answerPointer": rows[0], "answer": rendered["gold"],
                "raw_input": rendered["raw_input"]}


def build_pairs(split=None, tasks=None):
    """Return unencoded independent pairs; split=None concatenates all3splits."""
    if split is None:
        return [p for s in ("smoke", "confirmation", "missing_payload")
                for p in build_pairs(s, tasks)]
    assert split in {"smoke", "confirmation", "missing_payload"}
    chosen = list(TASKS) if tasks is None else list(tasks)
    n = P["sampling"]["num_instances"]
    pairs = []
    for task in chosen:
        if split == "missing_payload" and not task.startswith("boxes_"):
            continue
        schema, qcats, ans = TASKS[task]
        count_key = {"smoke": "smoke_per_task", "confirmation": "confirmation_per_task",
                     "missing_payload": "missing_payload_per_box_direction"}[split]
        count = P["sampling"][count_key]
        seed = _stream_seed(split, task)
        ns = _official_namespace(StableRandom(seed))
        forward = SymbolicForward(schema, n, qcats, ans)
        sampler = lambda: ns["sample_answerable_question_template"](
            schema, n, cat_indices_to_query=qcats, answer_cat_id=ans)
        fn_name = "ppkn_simpler_counterfactual_template_split_key_loc"
        if split == "missing_payload":
            fn_name += "_new_payload"
        for index in range(count):
            official = ns[fn_name](forward, schema, n, sampler,
                                  answer_cat_id=ans, cat_indices_to_query=qcats)
            inp, cf = official["input"], official["counterfactual_inputs"][0]
            meta = inp["metadata"]
            a, b = meta["src_positional_index"], meta["dst_index"]
            rec, don = _matrix(inp, schema, n), _matrix(cf, schema, n)
            c = next(i for i in range(n) if i != b and don[i][ans] == rec[b][ans])
            d = next(i for i in range(n) if rec[i][qcats[0]] == don[b][qcats[0]])
            recipient = _render(schema, rec, a, qcats, ans)
            donor = _render(schema, don, b, qcats, ans)
            assert recipient["raw_input"] == inp["raw_input"]
            assert donor["raw_input"] == cf["raw_input"]
            hypotheses = {"positional": meta["positional"], "lexical": meta["keyload"],
                          "reflexive": meta["payload"], "no_effect": meta["no_effect"]}
            pair = {"id": f"{split}__{task}__{index:04d}", "task": task, "split": split,
                    "kind": "missing_payload" if split == "missing_payload" else "split_key_loc",
                    "pair_index": index, "seed": seed, "schema": schema.name,
                    "categories": schema.categories, "query_categories": qcats,
                    "answer_category": ans, "num_instances": n,
                    "a": a, "b": b, "c": c, "d": d, "c_equals_d": c == d,
                    "mechanism_answers": hypotheses,
                    "four_distinct": len(set(hypotheses.values())) == 4,
                    "recipient": recipient, "donor": donor,
                    "official_metadata": meta,
                    "novel_answer": donor["gold"] if split == "missing_payload" else None}
            pair["symbolic_sha256"] = json_hash(pair)
            pairs.append(pair)
    return pairs


def _variant(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {"text": text, "token_ids": ids, "single_token": len(ids) == 1,
            "token_id": ids[0] if len(ids) == 1 else None}


def _encode_input(item, schema, answer_category, tokenizer, fmt):
    raw = item["raw_input"]
    full = tokenizer.apply_chat_template([{"role": "user", "content": raw}],
                                         tokenize=False, add_generation_prompt=True)
    prompt = full[5:] if fmt == "repo_literal" else full
    enc = tokenizer(prompt, add_special_tokens=(fmt == "repo_literal"),
                    return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    strings = tokenizer.convert_ids_to_tokens(ids)
    normalized = [s.replace("▁", " ").replace("Ġ", " ") for s in strings]
    positions = [i for i, s in enumerate(normalized)
                 if i >= 10 and schema.matchers[answer_category](s)]
    candidate_ids = []
    for pos in positions:
        tokens = tokenizer.tokenize(normalized[pos])
        assert len(tokens) == 1, (normalized[pos], tokens)
        candidate_ids.append(tokenizer.convert_tokens_to_ids(tokens[0]))
        assert candidate_ids[-1] == ids[pos]
    extracted = [normalized[i].strip() for i in positions]
    expected = item["candidates"]
    raw_start = prompt.index(raw)
    context_end = raw_start + len(item["context"])
    raw_end = raw_start + len(raw)
    errors = []
    if extracted != expected:
        errors.append({"type": "official_candidates_mismatch", "expected": expected,
                       "extracted": extracted, "n_positions": len(positions)})
    if len(set(candidate_ids)) != len(candidate_ids):
        errors.append({"type": "duplicate_candidate_ids"})
    for pos in positions:
        start, end = offsets[pos]
        if not (raw_start <= start < end <= context_end):
            errors.append({"type": "candidate_outside_context", "position": pos,
                           "span": [start, end]})
    variants = {x: {"bare": _variant(tokenizer, x),
                    "leading_space": _variant(tokenizer, " " + x)} for x in expected}
    tail = []
    for relative in TAIL:
        pos = len(ids) + relative
        start, end = offsets[pos]
        if end <= raw_start:
            region = "chat_prefix"
        elif start < context_end:
            region = "context"
        elif start < raw_end:
            region = "question_and_answer_label"
        else:
            region = "chat_suffix"
        tail.append({"relative": relative, "absolute": pos, "token_id": ids[pos],
                     "token": strings[pos], "decoded": tokenizer.decode([ids[pos]]),
                     "offset": [start, end], "region": region})
    return {"prompt": prompt, "input_ids": ids, "n_tokens": len(ids),
            "candidate_token_ids": candidate_ids, "candidate_positions": positions,
            "candidate_token_strings": [strings[i] for i in positions],
            "candidates": expected, "gold": item["gold"],
            "gold_candidate_index": expected.index(item["gold"]),
            "gold_token_id": candidate_ids[expected.index(item["gold"])] if extracted == expected else None,
            "answer_variants": variants, "tail_positions": tail,
            "raw_char_start": raw_start, "context_end_char": context_end,
            "raw_char_end": raw_end, "prefix_token_ids": ids[:14],
            "default_vs_no_special_ids_equal": tokenizer(prompt)["input_ids"] == tokenizer(prompt, add_special_tokens=False)["input_ids"],
            "extraction_errors": errors}


def encode_pair(pair, tokenizer):
    pair = copy.deepcopy(pair)
    schema, _, ans = TASKS[pair["task"]]
    pair["branches"] = {}
    for fmt in FORMATS:
        pair["branches"][fmt] = {side: _encode_input(pair[side], schema, ans, tokenizer, fmt)
                                   for side in ("recipient", "donor")}
        if pair["novel_answer"] is not None:
            rec = pair["branches"][fmt]["recipient"]
            don = pair["branches"][fmt]["donor"]
            novel = pair["novel_answer"]
            novel_id = don["gold_token_id"]
            rec["novel_answer"] = novel
            rec["novel_context_token_id"] = novel_id
            rec["novel_answer_variants"] = don["answer_variants"][novel]
            rec["augmented_candidate_token_ids"] = rec["candidate_token_ids"] + [novel_id]
            rec["augmented_candidates"] = rec["candidates"] + [novel]
        else:
            rec = pair["branches"][fmt]["recipient"]
            rec["augmented_candidate_token_ids"] = rec["candidate_token_ids"]
            rec["augmented_candidates"] = rec["candidates"]
    return pair


def self_check(pairs=None):
    pairs = build_pairs() if pairs is None else pairs
    seen, raw_seen = set(), set()
    checks = 0
    counts = collections.Counter()
    collisions = collections.Counter()
    for p in pairs:
        assert p["id"] not in seen
        seen.add(p["id"])
        key = (p["recipient"]["raw_input"], p["donor"]["raw_input"])
        assert key not in raw_seen
        raw_seen.add(key)
        n, a, b, c, d = (p[k] for k in ("num_instances", "a", "b", "c", "d"))
        q, ans = p["query_categories"], p["answer_category"]
        r, s = p["recipient"]["matrix"], p["donor"]["matrix"]
        assert n == 20 and a != b and c not in (a, b) and d not in (a, b)
        assert all(len({row[k] for row in r}) == n for k in range(len(r[0])))
        assert all(len({row[k] for row in s}) == n for k in range(len(s[0])))
        rebuilt = copy.deepcopy(r)
        rebuilt[b][ans], rebuilt[c][ans] = r[c][ans], r[b][ans]
        for k in q:
            rebuilt[b][k], rebuilt[d][k] = r[d][k], r[b][k]
        if p["kind"] == "missing_payload":
            assert p["novel_answer"] not in p["recipient"]["candidates"]
            rebuilt[b][ans] = p["novel_answer"]
        assert rebuilt == s
        assert p["recipient"]["gold"] == r[a][ans]
        assert p["donor"]["gold"] == s[b][ans]
        assert p["mechanism_answers"] == {"positional": r[b][ans], "lexical": r[d][ans],
                                            "reflexive": s[b][ans], "no_effect": r[a][ans]}
        assert p["four_distinct"] == (len(set(p["mechanism_answers"].values())) == 4)
        if p["kind"] != "missing_payload":
            assert collections.Counter(w for row in r for w in row) == collections.Counter(w for row in s for w in row)
            assert p["four_distinct"] == (c != d)
        counts[f"{p['split']}__{p['task']}"] += 1
        collisions[f"{p['split']}__{p['task']}"] += int(c == d)
        checks += 13
    return {"status": "PASS", "symbolic_checks": checks, "n_pairs": len(pairs),
            "counts": dict(counts), "c_equals_d_counts": dict(collisions),
            "no_gpu_model_loaded": True}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(WORK / P["model"]["path"], local_files_only=True)
    pairs = build_pairs()
    audit = self_check(pairs)
    audit["tokenized_prompts"] = 0
    audit["extraction_errors"] = []
    audit["token_lengths"] = {}
    audit["tail_patterns"] = {}
    audit["answer_variant_patterns"] = {}
    audit["four_distinct_counts"] = collections.Counter()
    files = {}
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    for split in ("smoke", "confirmation", "missing_payload"):
        path = data_dir / f"{split}.jsonl"
        token_lengths = collections.defaultdict(list)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for raw in (p for p in pairs if p["split"] == split):
                pair = encode_pair(raw, tokenizer)
                audit["four_distinct_counts"][f"{split}__{pair['task']}"] += int(pair["four_distinct"])
                for fmt, branch in pair["branches"].items():
                    for side, item in branch.items():
                        audit["tokenized_prompts"] += 1
                        key = f"{pair['task']}__{fmt}__{side}"
                        token_lengths[key].append(item["n_tokens"])
                        for err in item["extraction_errors"]:
                            audit["extraction_errors"].append({"id": pair["id"], "format": fmt, "side": side, **err})
                        pattern = json.dumps([(t["relative"], t["token_id"], t["token"], t["region"])
                                              for t in item["tail_positions"]], ensure_ascii=False)
                        audit["tail_patterns"].setdefault(key, {})[pattern] = audit["tail_patterns"].get(key, {}).get(pattern, 0) + 1
                        for value, variants in item["answer_variants"].items():
                            audit["answer_variant_patterns"][value] = variants
                f.write(json.dumps(pair, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
        audit["token_lengths"][split] = {k: {"min": min(v), "max": max(v), "mean": sum(v)/len(v)}
                                         for k, v in token_lengths.items()}
    if audit["extraction_errors"]:
        audit["status"] = "FAIL_CANDIDATE_EXTRACTION"
    audit["four_distinct_counts"] = dict(audit["four_distinct_counts"])
    audit["created_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(data_dir / "preparation_audit.json", audit)
    source_paths = [ROOT / "prepare_data.py", ROOT / "protocol.json", ROOT / "reproduction_plan.json",
                    UPSTREAM / "training.py", UPSTREAM / "grammar" / "grammar.py",
                    UPSTREAM / "grammar" / "schemas.py", UPSTREAM / "grammar" / "task_to_causal_model.py",
                    UPSTREAM / "tasks" / "dist.py"]
    model = WORK / P["model"]["path"]
    token_files = [model / x for x in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json")]
    manifest = {"schema_version": "mixing-prepared-data-v1", "created_utc": audit["created_utc"],
                "status": audit["status"], "n_pairs": len(pairs),
                "source_hashes": {str(p.relative_to(WORK)).replace("\\", "/"): sha256(p) for p in source_paths},
                "tokenizer_hashes": {str(p.relative_to(WORK)).replace("\\", "/"): sha256(p) for p in token_files},
                "data_hashes": files, "audit_sha256": sha256(data_dir / "preparation_audit.json"),
                "model_loaded": False, "sampling_is_model_independent": True}
    _write_json(data_dir / "manifest.json", manifest)
    print(json.dumps({"status": audit["status"], "n_pairs": len(pairs),
                      "tokenized_prompts": audit["tokenized_prompts"],
                      "extraction_errors": len(audit["extraction_errors"]),
                      "manifest": str(data_dir / "manifest.json")}, ensure_ascii=True))
    if audit["status"] != "PASS":
        raise SystemExit(2)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check(), ensure_ascii=True))
    else:
        prepare()
