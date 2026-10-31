"""CPU-only preparation; correspondence labels describe provenance, not empathy.

Run with the existing empathy-context-pilot .venv Python. Does not import torch,
load model weights, or modify the old study. JSONL quartet row order is 00,01,10,11.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OLD = Path("C:/Users/marlo/Documents/Research/empathy-context-pilot")
DATA = ROOT / "data"
SPLITS = ("train", "val", "test")
POLICIES = ("random", "hard")
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))
MAX_LENGTH, RESPONSE_CAP = 256, 160
SEED = 20261031


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenizer():
    tok = Tokenizer.from_file(str(OLD / "models/distilbert-base-uncased/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode(context, response, tok):
    """Bit-identical token composition to original common.encode, list outputs."""
    all_r = tok.encode(response, add_special_tokens=False).ids
    all_c = tok.encode(context, add_special_tokens=False).ids
    r = all_r[:RESPONSE_CAP]
    cstart = 2 + len(r)
    c = all_c[:MAX_LENGTH - cstart - 1]
    seq = [tok.token_to_id("[CLS]")] + r + [tok.token_to_id("[SEP]")] + c + [tok.token_to_id("[SEP]")]
    real = len(seq)
    return {
        "input_ids": seq + [tok.token_to_id("[PAD]")] * (MAX_LENGTH - real),
        "attention_mask": [1] * real + [0] * (MAX_LENGTH - real),
        "response_mask": [False] + [True] * len(r) + [False] * (MAX_LENGTH - 1 - len(r)),
        "context_mask": [False] * cstart + [True] * len(c) + [False] * (MAX_LENGTH - cstart - len(c)),
        "response_length": len(r), "context_length": len(c),
        "context_start": cstart, "context_end": cstart + len(c),
        "response_truncated": len(all_r) > len(r), "context_truncated": len(all_c) > len(c),
        "visible_context": tok.decode(c, skip_special_tokens=False),
        "visible_response": tok.decode(r, skip_special_tokens=False),
    }


def natural_rows(tok):
    original = read_jsonl(OLD / "data/natural_split.jsonl")
    result = {}
    for split in SPLITS:
        rows = []
        for old in sorted((r for r in original if r["split"] == split), key=lambda r: r["pair"]):
            row = dict(id=f"natural_{split}_{old['pair']}", pair=old["pair"], group=old["group"],
                       split=split, label=old["label"], level=old["level"],
                       context=old["seeker_post"], response=old["response_post"],
                       sp_id=old["sp_id"], rp_id=old["rp_id"])
            row.update(encode(row["context"], row["response"], tok))
            rows.append(row)
        result[split] = rows
    return result


def representative_rows(rows):
    groups = {}
    for r in sorted(rows, key=lambda r: r["pair"]):
        groups.setdefault(r["group"], r)
    return sorted(groups.values(), key=lambda r: str(r["group"]))


def quartet_rows(natural, tok):
    # TRAIN vocabulary only; fitting never receives labels or future split text.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                          sublinear_tf=True, norm="l2", dtype=np.float64)
    vec.fit([r["context"] for r in natural["train"]])
    output, audits = {}, {}
    for split in SPLITS:
        reps = representative_rows(natural[split])
        x = vec.transform([r["context"] for r in reps])
        similarity = (x @ x.T).toarray()
        buckets = defaultdict(list)
        for i, row in enumerate(reps):
            buckets[row["response_length"]].append(i)
        quartets, paudits = [], {}
        for policy in POLICIES:
            chosen, dropped = [], []
            for length in sorted(buckets):
                rng = np.random.default_rng(stable_seed(SEED, split, policy, length))
                pool = [int(i) for i in rng.permutation(buckets[length])]
                while len(pool) > 1:
                    a = pool.pop(0)
                    if policy == "random":
                        b = pool.pop(0)
                    else:
                        b = min(pool, key=lambda i: (-float(similarity[a, i]), reps[i]["pair"]))
                        pool.remove(b)
                    chosen.append((a, b, length))
                dropped.extend(pool)
            # Exactly balanced quartet-level random label orientation when even.
            orient = np.zeros(len(chosen), dtype=np.int64)
            orient[:len(chosen) // 2] = 1
            np.random.default_rng(stable_seed(SEED, split, policy, "labels")).shuffle(orient)
            for j, (a, b, length) in enumerate(chosen):
                pair = [reps[a], reps[b]]
                qid = f"{split}_{policy}_q{j:04d}"
                rows = []
                for ci, ri in CELLS:
                    label = int(ci == ri)
                    row = dict(id=f"{qid}_c{ci}r{ri}", quartet_id=qid, split=split, policy=policy,
                               ci=ci, ri=ri, cell=[ci, ri], context_group=pair[ci]["group"],
                               response_group=pair[ri]["group"], context_pair_id=pair[ci]["pair"],
                               response_pair_id=pair[ri]["pair"], context=pair[ci]["context"],
                               response=pair[ri]["response"], correspondence_label=label,
                               shuffled_label=label ^ int(orient[j]))
                    row.update(encode(row["context"], row["response"], tok))
                    rows.append(row)
                quartets.append(dict(id=qid, split=split, policy=policy,
                                     source_groups=[r["group"] for r in pair],
                                     source_pair_ids=[r["pair"] for r in pair],
                                     response_length=length, context_similarity=float(similarity[a, b]),
                                     shuffled_orientation=int(orient[j]), rows=rows))
            paudits[policy] = dict(quartets=len(chosen), groups_used=2 * len(chosen),
                                  groups_dropped=len(dropped),
                                  dropped_groups=[reps[i]["group"] for i in dropped],
                                  flipped_quartets=int(orient.sum()))
        output[split], audits[split] = quartets, dict(groups=len(reps), policies=paudits)
    return output, audits, vec


def score_summary(quartets, scores):
    scores = np.asarray(scores, dtype=np.float64).reshape(len(quartets), 4)
    result = {}
    for policy in POLICIES:
        ix = np.array([q["policy"] == policy for q in quartets])
        ss = scores[ix]
        interaction = ss[:, 0] + ss[:, 3] - ss[:, 1] - ss[:, 2]
        result[policy] = dict(n_quartets=int(ix.sum()), n_rows=int(ix.sum()) * 4,
                              row_auc=float(roc_auc_score(np.tile([1, 0, 0, 1], int(ix.sum())), ss.ravel())),
                              quartet_accuracy=float(np.mean((interaction > 0) + 0.5 * (interaction == 0))),
                              ties=int((interaction == 0).sum()), mean_interaction=float(interaction.mean()))
    return result


def lexical_baselines(natural, quartets):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                          sublinear_tf=True, norm="l2", dtype=np.float64)
    vec.fit([r[k] for r in natural["train"] for k in ("visible_context", "visible_response")])
    matrices, cosine, labels = {}, {}, {}
    for split in SPLITS:
        flat = [r for q in quartets[split] for r in q["rows"]]
        c = vec.transform([r["visible_context"] for r in flat])
        r = vec.transform([r["visible_response"] for r in flat])
        diff = c - r
        diff.data = np.abs(diff.data)
        product = c.multiply(r)
        matrices[split] = sparse.hstack((c, r, product, diff), format="csr")
        cosine[split] = np.asarray(product.sum(axis=1)).ravel()
        labels[split] = np.array([r["correspondence_label"] for r in flat])
    grid = []
    best = None
    for cvalue in (0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(C=cvalue, solver="liblinear", max_iter=2000,
                                   random_state=SEED, tol=1e-7)
        model.fit(matrices["train"], labels["train"])
        devscores = model.decision_function(matrices["val"])
        dev = score_summary(quartets["val"], devscores)
        mean = float(np.mean([dev[p]["quartet_accuracy"] for p in POLICIES]))
        grid.append(dict(C=cvalue, val_mean_policy_quartet_accuracy=mean, val=dev,
                         n_iter=model.n_iter_.tolist()))
        if best is None or mean > best[0]:
            best = (mean, cvalue, model)
    chosen = best[2]
    report = dict(label_status="Observed correspondence only; no empathy labels on swapped pairs",
                  lexical_C_grid=grid, selected_C=best[1],
                  vocabulary_size=len(vec.vocabulary_), splits={})
    prediction_rows = []
    for split in SPLITS:
        scores = chosen.decision_function(matrices[split])
        report["splits"][split] = {
            "tfidf_cosine": score_summary(quartets[split], cosine[split]),
            "lexical_interaction": score_summary(quartets[split], scores),
            "additive_zero": {p: dict(n_quartets=sum(q["policy"] == p for q in quartets[split]),
                                       quartet_accuracy=0.5, tie_rate=1.0,
                                       interpretation="Exact algebraic null for u(C)+v(R)") for p in POLICIES}}
        for j, q in enumerate(quartets[split]):
            ss = scores[4*j:4*j+4].tolist()
            cc = cosine[split][4*j:4*j+4].tolist()
            prediction_rows.append(dict(quartet_id=q["id"], split=split, policy=q["policy"],
                                        row_ids=[r["id"] for r in q["rows"]],
                                        lexical_scores=ss, cosine_scores=cc,
                                        lexical_interaction=ss[0]+ss[3]-ss[1]-ss[2],
                                        cosine_interaction=cc[0]+cc[3]-cc[1]-cc[2]))
    return report, prediction_rows


def self_check(natural, quartets, tok):
    checks = 0
    def ok(condition, label):
        nonlocal checks
        if not condition:
            raise AssertionError(label)
        checks += 1
    all_groups = []
    for split in SPLITS:
        groups = {r["group"] for r in natural[split]}
        all_groups.append(groups)
        ok(len({r["id"] for r in natural[split]}) == len(natural[split]), "natural ids")
        ok(all(r["label"] in (0, 1) for r in natural[split]), "original binary labels")
        for policy in POLICIES:
            qs = [q for q in quartets[split] if q["policy"] == policy]
            used = [g for q in qs for g in q["source_groups"]]
            ok(len(used) == len(set(used)), "no group reuse per policy")
            ok(abs(sum(q["shuffled_orientation"] for q in qs) * 2 - len(qs)) <= 1, "orientation balance")
            for q in qs:
                rows = q["rows"]
                ok([r["cell"] for r in rows] == [list(c) for c in CELLS], "fixed cell order")
                ok([r["correspondence_label"] for r in rows] == [1, 0, 0, 1], "provenance labels")
                ok(len({r["context_start"] for r in rows}) == 1, "same context start")
                ok(len({r["response_length"] for r in rows}) == 1, "equal response lengths")
                ok(q["source_groups"][0] != q["source_groups"][1], "different sources")
                for ci in (0, 1):
                    pair = [r for r in rows if r["ci"] == ci]
                    ok(pair[0]["context"] == pair[1]["context"], "fixed context text")
                    ok(pair[0]["visible_context"] == pair[1]["visible_context"], "fixed visible context")
                    ok(pair[0]["context_length"] == pair[1]["context_length"], "same context token budget")
                    ok(sum(r["shuffled_label"] for r in pair) == 1, "context marginal balance")
                for ri in (0, 1):
                    pair = [r for r in rows if r["ri"] == ri]
                    ok(pair[0]["response"] == pair[1]["response"], "fixed response text")
                    ok(sum(r["shuffled_label"] for r in pair) == 1, "response marginal balance")
                for row in rows:
                    ok("label" not in row and "empathy_label" not in row, "no crossed empathy label")
                    ok(len(row["input_ids"]) == MAX_LENGTH, "token length")
                    ok(len(row["attention_mask"]) == MAX_LENGTH, "attention length")
                    ok(row["input_ids"][row["context_start"]-1] == tok.token_to_id("[SEP]"), "context boundary")
                    ok(row["input_ids"][row["context_end"]] == tok.token_to_id("[SEP]"), "end boundary")
                    ok(sum(row["response_mask"]) == row["response_length"], "response mask")
                    ok(sum(row["context_mask"]) == row["context_length"], "context mask")
        flatids = [r["id"] for q in quartets[split] for r in q["rows"]]
        ok(len(flatids) == len(set(flatids)), "unique cell ids")
    for i in range(3):
        for j in range(i):
            ok(not all_groups[i] & all_groups[j], "split group disjointness")
    # Independent formula check: an additive score cancels for arbitrary values.
    for c0, c1, r0, r1 in ((1, 3, 2, 7), (5, -4, -2, 9)):
        ss = [c0+r0, c0+r1, c1+r0, c1+r1]
        ok(ss[0]+ss[3]-ss[1]-ss[2] == 0, "additive interaction null")
    return dict(status="PASS", checks=checks, gpu_loaded=False,
                original_split_counts={s: len(natural[s]) for s in SPLITS},
                quartet_counts={s: {p: sum(q["policy"] == p for q in quartets[s]) for p in POLICIES} for s in SPLITS})


def load_natural(split):
    return read_jsonl(DATA / f"natural_{split}.jsonl")


def load_quartets(split, policy=None):
    rows = read_jsonl(DATA / f"quartets_{split}.jsonl")
    return rows if policy is None else [r for r in rows if r["policy"] == policy]


def prepare():
    tok = tokenizer()
    natural = natural_rows(tok)
    quartets, audit, vectorizer = quartet_rows(natural, tok)
    checked = self_check(natural, quartets, tok)
    paths = []
    for split in SPLITS:
        for kind, rows in (("natural", natural[split]), ("quartets", quartets[split])):
            path = DATA / f"{kind}_{split}.jsonl"
            write_jsonl(path, rows)
            paths.append(path)
    save_json(DATA / "schema_sample.json", {
        "natural": {k: v for k, v in natural["train"][0].items() if k not in ("input_ids", "attention_mask", "response_mask", "context_mask", "context", "response", "visible_context", "visible_response")},
        "quartet": {k: v for k, v in quartets["train"][0].items() if k != "rows"},
        "cell": {k: v for k, v in quartets["train"][0]["rows"][0].items() if k not in ("input_ids", "attention_mask", "response_mask", "context_mask", "context", "response", "visible_context", "visible_response")},
        "text_note": "Actual JSONL records contain raw and visible truncated text; omitted here to avoid unnecessary public reproduction of mental-health posts."})
    lexical, predictions = lexical_baselines(natural, quartets)
    save_json(ROOT / "lexical_baselines.json", lexical)
    write_jsonl(DATA / "lexical_predictions.jsonl", predictions)
    paths.append(DATA / "lexical_predictions.jsonl")
    audit_record = dict(**checked, preparation_utc=datetime.now(timezone.utc).isoformat(),
                        pairing=audit, train_only_pairing_vocabulary_size=len(vectorizer.vocabulary_),
                        cross_policy_dependence="Sources reused across policies; do not pool them as independent samples",
                        lexical_model_scope="No GPU/modelweights loaded; lexical baselines do see old exploratory test texts only after DEV C selection")
    save_json(ROOT / "preparation_audit.json", audit_record)
    frozen_sources = [Path(__file__), ROOT / "protocol.json", OLD / "data/natural_split.jsonl"]
    frozen_sources += [OLD / "models/distilbert-base-uncased" / name for name in ("tokenizer.json", "tokenizer_config.json", "vocab.txt")]
    manifest = dict(schema_version="context-preparation-manifest-v1", created_utc=datetime.now(timezone.utc).isoformat(),
                    source_hashes={str(p): sha(p) for p in frozen_sources},
                    data_hashes={str(p): sha(p) for p in paths},
                    audit_hash=sha(ROOT / "preparation_audit.json"),
                    lexical_summary_hash=sha(ROOT / "lexical_baselines.json"),
                    status="CPU_DATA_AND_LEXICAL_BASELINES_PREPARED_NO_NEW_NEURAL_INFERENCE")
    save_json(ROOT / "preparation_manifest.json", manifest)
    print(json.dumps(audit_record, ensure_ascii=False, allow_nan=False), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true", help="Verify saved rows without regenerating")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check({s: load_natural(s) for s in SPLITS},
                                    {s: load_quartets(s) for s in SPLITS}, tokenizer())))
    else:
        prepare()
