"""Reconcile the published metrics with original RAMS spans and the fixed source split.

The optional sensitivity analysis excludes held-out stories that share any contiguous
25-word passage with training. It conditions on the existing models and protocols.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, parse_qsl, urlencode

import numpy as np


DIRECTORY = Path(__file__).resolve().parent
DATA = DIRECTORY.parent / "research_rams_roles" / "data"
SEEDS = (17, 29, 43)
ARMS = ("canonical", "mixed")
FAMILIES = ("description", "question")


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, record):
    path.write_bytes((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())


def source_key(url):
    parsed = urlsplit(url)
    host = parsed.hostname.casefold().removeprefix("www.")
    params = sorted((k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if not k.casefold().startswith("utm_") and k.casefold() not in {"fbclid", "gclid"})
    return host + parsed.path.rstrip("/") + ("?" + urlencode(params) if params else "")


def phrases(event):
    text = " ".join(w for sentence in event["sentences"] for w in sentence).casefold()
    words = re.sub(r"\W+", " ", text).split()
    return (" ".join(words[i:i + 25]) for i in range(len(words) - 24))


def split_audit():
    split = read(DIRECTORY / "split.json")
    q = read_lines(DATA / "queries_train.jsonl")
    events = read_lines(DATA / "events_train.jsonl")
    by_id = {e["doc_key"]: e for e in events}
    train_docs = {q[i]["doc_key"] for i in split["train_query_indices"]}
    held_docs = {q[i]["doc_key"] for i in split["holdout_query_indices"]}
    assert not train_docs & held_docs and len(train_docs | held_docs) == len(events)
    train_urls = {source_key(by_id[k]["source_url"]) for k in train_docs}
    held_urls = {source_key(by_id[k]["source_url"]) for k in held_docs}
    assert not train_urls & held_urls
    for url in train_urls | held_urls:
        key = hashlib.sha256(("rams-multiwording-20261107-v1|" + url).encode()).digest()
        assert (int.from_bytes(key[:8], "big") % 5 == 0) == (url in held_urls)
    bank = {phrase for key in train_docs for phrase in phrases(by_id[key])}
    shared = sorted(key for key in held_docs if any(s in bank for s in phrases(by_id[key])))
    assert len(set(shared)) == len(shared)
    lock = read(DIRECTORY / "training_preparation.json")
    roles = set(lock["tokenizer_ids"])
    all_training_forms = {tuple(t) for v in lock["tokenizer_ids"].values() for t in v["train"]}
    for role in roles:
        held = lock["tokenizer_ids"][role]["heldout"]
        assert all(tuple(t) not in all_training_forms and len(t) <= 8 for t in held)
        assert len(held[0]) == 5
    assert lock["input_hashes"]["wording"] == digest(DIRECTORY / "wording.json")
    assert lock["input_hashes"]["protocol"] == digest(DIRECTORY / "protocol.json")
    audit = dict(train_events=len(train_docs), holdout_events=len(held_docs),
                 train_sources=len(train_urls), holdout_sources=len(held_urls),
                 events_with_shared_25_words=len(shared), source_overlap=0,
                 focus_queries=sum(q[i]["role"] in roles for i in split["holdout_query_indices"]),
                 training_split_sha256=digest(DIRECTORY / "split.json"),
                 criterion="Any exact consecutive 25 casefolded words in a training news item",
                 shared_event_ids=shared, tokenized_heldout_forms_absent_from_training_inventory=True)
    save(DIRECTORY / "overlap_audit_local.json", audit)
    print({k: v for k, v in audit.items() if k != "shared_event_ids"})


def tally(gold, pred):
    g = Counter(map(tuple, gold))
    p = Counter(map(tuple, pred))
    return np.array([sum((g & p).values()), sum(p.values()), sum(g.values())], dtype=float)


def comparisons(counts):
    # Each row is a source; columns are seed x family x training arm x (TP, P, G).
    totals = counts.sum(axis=0)
    exact = 2 * totals[..., 0] / np.maximum(totals[..., 1] + totals[..., 2], 1)
    arm_means = exact.mean(axis=(0, 1))
    rng = np.random.default_rng(81707)
    differences = []
    for _ in range(50):
        # Resampling clustered URLs directly supplies the source's full count each time.
        sample = rng.integers(len(counts), size=(100, len(counts)))
        values = counts[sample].sum(axis=1)
        f1 = 2 * values[..., 0] / np.maximum(values[..., 1] + values[..., 2], 1)
        mean = f1.mean(axis=(1, 2))
        differences.extend(mean[:, 1] - mean[:, 0])
    return dict(canonical=float(arm_means[0]), mixed=float(arm_means[1]),
                difference=float(arm_means[1] - arm_means[0]),
                ci95=np.quantile(differences, [.025, .975]).tolist())


def verify_natural():
    original = read_lines(DATA / "queries_train.jsonl")
    split = read(DIRECTORY / "split.json")
    overlap = read(DIRECTORY / "overlap_audit_local.json")
    shared = set(overlap["shared_event_ids"])
    roles = set(read(DIRECTORY / "wording.json")["roles"])
    focus = {original[i]["id"]: original[i] for i in split["holdout_query_indices"]
             if original[i]["role"] in roles}
    groups = {g: defaultdict(lambda: np.zeros((3, 2, 2, 3)))
              for g in ("all", "no_shared_25words", "recipient", "place",
                        "recipient_contact", "recipient_transaction")}
    group_queries = defaultdict(set)
    checked = 0
    for si, seed in enumerate(SEEDS):
        pair = [read(DIRECTORY / "training" / f"{arm}_s{seed}" / "completion.json") for arm in ARMS]
        for k in ("steps", "train_rows", "initial_state_sha256", "batch_order_sha256"):
            assert pair[0][k] == pair[1][k]
        for ai, arm in enumerate(ARMS):
            for fi, family in enumerate(FAMILIES):
                path = DIRECTORY / "evaluation" / f"{arm}_s{seed}" / f"{family}.jsonl"
                rows = read_lines(path)
                assert len(rows) == len(focus) and {r["id"] for r in rows} == set(focus)
                for r in rows:
                    q = focus[r["id"]]
                    assert Counter(map(tuple, q["gold_spans"])) == Counter(map(tuple, r["gold"]))
                    url = source_key(q["source_url"])
                    assert r["source"] == url and q["role"] == r["role"]
                    c = tally(q["gold_spans"], r["pred"])
                    assert c.tolist() == [r["correct"], r["predicted"], r["gold_count"]]
                    names = ["all"]
                    if q["doc_key"] not in shared:
                        names.append("no_shared_25words")
                    if q["role"] in {"recipient", "place"}:
                        names.append(q["role"])
                    category = q["event_type"].partition(".")[0]
                    if q["role"] == "recipient" and category in {"contact", "transaction"}:
                        names.append("recipient_" + category)
                    for name in names:
                        groups[name][url][si, fi, ai] += c
                        group_queries[name].add(q["id"])
                    checked += 1
    result = {}
    for name, source_counts in groups.items():
        a = np.stack([source_counts[u] for u in sorted(source_counts)])
        result[name] = dict(queries=len(group_queries[name]), sources=len(source_counts),
                            **comparisons(a))
    analysis = read(DIRECTORY / "evaluation/summary.json")
    for name, reference in [("all", "eight_roles"), ("recipient", "recipient"), ("place", "place")]:
        expected = analysis["groups"][reference]["mean"]["unseen_mean"]["mixed_minus_canonical"]["value"]
        assert abs(expected - result[name]["difference"]) < 1e-12
    save(DIRECTORY / "natural_reconciliation.json", dict(status="PASS", checked_predictions=checked,
         comparison=result, train_events=overlap["train_events"], holdout_events=overlap["holdout_events"],
         source_overlap=overlap["source_overlap"], events_with_shared_25_words=len(shared),
         summary_sha256=digest(DIRECTORY / "evaluation/summary.json"),
         sensitivity="Supplementary analysis designed before held-out predictions. Primary point estimates independently computed from original gold spans. Independently sampled source intervals, fixed seeds and wording inventory."))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--natural", action="store_true")
    options = parser.parse_args()
    if options.split:
        split_audit()
    if options.natural:
        verify_natural()
