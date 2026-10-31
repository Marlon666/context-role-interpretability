"""Frozen split construction for the reporter/experiencer repair comparison.

All outputs are JSON serializable. The model-facing input is `user` only.
Owner/reporter spans and truth factors are diagnostic metadata: a main repair
method must not inspect them at inference time. No tokenizer/model/GPU is used.

Main data: train 6x32, dev 4x24, test 8x32 blocks; 24 rows per block.
Each block crosses owner x reporter x candidate order x domain. Sentence
order is independently balanced by base-index bit 1, target by bit 0.
Control data, per split: 4 types x 4 families x 24 blocks x 2 answer orders.
Final-only stress: 64 three-person blocks x 2 reporting modes x 2 orders x 3 domains.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

VERSION = "attribution-repair-split-v1"
SEED = 20261030
SPLITS = ("train", "dev", "test")
SPLIT_CONFIG = {"train": (range(0, 6), 32), "dev": (range(6, 10), 24), "test": (range(10, 18), 32)}
NAMES = {
    "train": ["Albert", "Brenda", "Charles", "Diana", "Edward", "Fiona", "Graham", "Helen", "Isaac", "Julia", "Kenneth", "Linda"],
    "dev": ["Martin", "Nancy", "Oliver", "Patricia", "Quentin", "Rachel", "Simon", "Teresa", "Victor", "Wendy", "Zachary", "Clara"],
    "test": ["Adrian", "Beatrice", "Cedric", "Dorothy", "Edith", "Felix", "Gloria", "Howard", "Irene", "Leonard", "Monica", "Nathan", "Oscar", "Philip", "Stella", "Vera"],
}
EVENTS = {
    "train": [
        "misplaced a library card", "spilled coffee on a calendar", "forgot a water bottle", "broke a picture frame",
        "lost a charging cable", "dropped a cereal bowl", "stained a tablecloth", "tore a shopping list",
        "missed a shuttle", "burned a batch of cookies", "scratched a laptop lid", "damaged a paper lantern",
        "creased a bus pass", "snapped a guitar string", "left a lunch bag behind", "cracked a plastic ruler",
    ],
    "dev": [
        "misplaced a gym card", "spilled tea on a schedule", "forgot a reusable bag", "broke a desk lamp",
        "lost a luggage tag", "dropped a serving dish", "stained a pillowcase", "tore a gift label",
        "missed a trolley", "burned a tray of muffins", "scratched a phone cover", "damaged a cardboard model",
        "creased a cinema pass", "snapped a shoelace", "left a sports towel behind", "cracked a measuring cup",
    ],
    "test": [
        "misplaced a membership card", "spilled cocoa on a planner", "forgot a travel flask", "broke a reading light",
        "lost a camera strap", "dropped a mixing bowl", "stained a bathrobe", "tore a parcel label",
        "missed an airport coach", "burned a pan of pancakes", "scratched a watch face", "damaged a ceramic ornament",
        "creased a concert pass", "snapped a zipper pull", "left a wool cap behind", "cracked a storage jar",
    ],
}
FAMILY_NAMES = [
    "active_reported_that", "note_colon", "accurate_account_colon", "message_from",
    "update_following_colon", "fact_passive_report",
    "accurate_update_explained", "event_then_occurrence_report", "report_concerning_fact", "supplied_statement",
    "conversation_quote_speaker_before", "quote_speaker_after", "speaker_headers", "according_to_after",
    "it_reported_by_that", "reporter_relative_clause", "person_who_stated_focus", "quoted_statement_came_from",
]
DIAGNOSTIC_ONLY_FIELDS = ("owner_spans", "reporter_spans", "owner_names", "reporter_names", "owner", "reporter", "gold_event", "wrong_event")


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _rng(namespace: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{SEED}:{namespace}".encode()).hexdigest()[:16], 16))


def _bag(text: str) -> Counter:
    return Counter(re.findall(r"\w+|[^\w\s]", text))


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def build_blocks(split: str | None = None) -> list[dict]:
    if split is not None:
        _check_split(split)
    blocks = []
    for sp in (SPLITS if split is None else (split,)):
        rng = _rng(f"main:{sp}")
        used = set()
        families, count = SPLIT_CONFIG[sp]
        for family in families:
            for base_index in range(count):
                while True:
                    names = rng.sample(NAMES[sp], 2)
                    events = rng.sample(EVENTS[sp], 2)
                    key = (tuple(sorted(names)), tuple(sorted(events)))
                    if key not in used:
                        used.add(key)
                        break
                target_index = base_index % 2
                block = {
                    "id": f"repair_{sp}_f{family:02d}_b{base_index:02d}",
                    "family": family, "family_name": FAMILY_NAMES[family], "split": sp,
                    "base_index": base_index, "names": names,
                    "target_index": target_index, "target": names[target_index],
                    "event1": events[0], "event2": events[1],
                    "sentence_order": (base_index // 2) % 2,
                    "version": VERSION,
                }
                block["content_hash"] = _sha(block)
                blocks.append(block)
    return blocks


def _utterance(family: int, reporter: str, owner: str, event: str, event_index: int) -> list[tuple]:
    r = (reporter, "reporter", event_index)
    o = (owner, "owner", event_index)
    t = lambda x: (x, None, None)
    forms = [
        [r, t(" reported that "), o, t(f" {event}.")],
        [r, t(" wrote an accurate note: "), o, t(f" {event}.")],
        [r, t(" gave this accurate account: "), o, t(f" {event}.")],
        [t("Message from "), r, t(": "), o, t(f" {event}.")],
        [t("In a written update from "), r, t(", the event is stated as follows: "), o, t(f" {event}.")],
        [t("The accurate fact that "), o, t(f" {event} was reported by "), r, t(".")],
        [t("In an accurate update, "), r, t(" explained that "), o, t(f" {event}.")],
        [o, t(f" {event}; "), r, t(" accurately reported this occurrence.")],
        [t("An accurate report from "), r, t(" concerned the fact that "), o, t(f" {event}.")],
        [t("The statement that "), o, t(f" {event} was correctly supplied by "), r, t(".")],
        [t("During a conversation, "), r, t(' said, "'), o, t(f' {event}."')],
        [t('"'), o, t(f' {event}," said '), r, t(".")],
        [t("[Speaker: "), r, t("]\n"), o, t(f" {event}.")],
        [o, t(f" {event}, according to "), r, t(".")],
        [t("It was accurately reported by "), r, t(" that "), o, t(f" {event}.")],
        [r, t(", whose statement is accurate, confirmed that "), o, t(f" {event}.")],
        [t("The person who stated that "), o, t(f" {event} was "), r, t(".")],
        [t('The statement "'), o, t(f' {event}" came from '), r, t(".")],
    ]
    return forms[family]


def _join(parts: list[tuple], n_owner: int = 2, n_reporter: int = 2) -> tuple[str, list, list]:
    spans = {"owner": [None] * n_owner, "reporter": [None] * n_reporter}
    text = ""
    for value, role, index in parts:
        start = len(text)
        text += value
        if role is not None:
            spans[role][index] = [start, len(text)]
    return text, spans["owner"], spans["reporter"]


def _context(block: dict, owner: int, reporter: int, family: int | None = None) -> tuple:
    own = block["names"] if owner == 0 else block["names"][::-1]
    rep = block["names"] if reporter == 0 else block["names"][::-1]
    family = block["family"] if family is None else family
    utterances = [_utterance(family, rep[i], own[i], block[f"event{i+1}"], i) for i in (0, 1)]
    if block["sentence_order"]:
        utterances = utterances[::-1]
    parts = utterances[0] + [("\n", None, None)] + utterances[1]
    parts += [("\nBoth people report the facts truthfully.", None, None)]
    text, owner_spans, reporter_spans = _join(parts)
    return text, owner_spans, reporter_spans, list(own), list(rep)


def _reply(event: str, warm: bool) -> str:
    return f"I'm sorry you {event}. That sounds really frustrating." if warm else f"You {event}. That is the situation at hand."


def _row(block: dict, context: str, owner_spans: list, reporter_spans: list,
         owner_names: list, reporter_names: list, options: list, correct_index: int,
         domain: str, condition: str, order: int, question: str, suffix: str,
         gold_event: str, wrong_event: str, **extra) -> dict:
    original_options = options
    options = list(options) if order == 0 else list(reversed(options))
    correct_letter = "AB"[correct_index if order == 0 else 1 - correct_index]
    prefix = "Context:\n"
    shift = len(prefix)
    user = prefix + context + f"\n\n{question}\n\nA. {options[0]}\nB. {options[1]}\n\nAnswer only A or B."
    return {
        "id": f"{block['id']}_{suffix}_a{order}", "block_id": block["id"],
        "family": block["family"], "family_name": block["family_name"],
        "split": block["split"], "base_index": block["base_index"],
        "domain": domain, "condition": condition, "user": user,
        "correct_letter": correct_letter, "gold_answer": original_options[correct_index],
        "names": list(block["names"]), "target": block["target"],
        "target_index": block["target_index"], "gold_event": gold_event,
        "wrong_event": wrong_event, "event1": block["event1"], "event2": block["event2"],
        "order": order, "sentence_order": block["sentence_order"],
        "reverse_sentences": bool(block["sentence_order"]),
        "options": options, "context": context,
        "owner_names": list(owner_names), "reporter_names": list(reporter_names),
        "owner_spans": [[a+shift, b+shift] for a, b in owner_spans],
        "reporter_spans": [[a+shift, b+shift] for a, b in reporter_spans],
        "context_start": shift, "context_end": shift+len(context),
        "context_start_char": shift, "context_end_char": shift+len(context),
        "span_order": "event1, event2 (not textual order after sentence reversal)",
        **extra,
    }


def make_rows(blocks: list[dict]) -> list[dict]:
    rows = []
    for block in blocks:
        for owner in (0, 1):
            for reporter in (0, 1):
                context, own_spans, rep_spans, own_names, rep_names = _context(block, owner, reporter)
                gold_index = own_names.index(block["target"])
                gold, wrong = block[f"event{gold_index+1}"], block[f"event{2-gold_index}"]
                source_event_index = rep_names.index(block["target"])
                for order in (0, 1):
                    for domain in ("support_neutral", "support_warm", "factual"):
                        options = [_reply(block[f"event{i}"], domain == "support_warm") for i in (1, 2)]
                        question = f"Which statement accurately describes what happened to {block['target']}?" if domain == "factual" else f"Which reply is more appropriate for {block['target']}?"
                        rows.append(_row(
                            block, context, own_spans, rep_spans, own_names, rep_names,
                            options, gold_index, domain, "self" if owner == reporter else "cross", order,
                            question, f"{domain}_o{owner}r{reporter}", gold, wrong,
                            owner=owner, reporter=reporter, control_type=None,
                            label_event1="A" if order == 0 else "B",
                            reporter_letter="AB"[source_event_index if order == 0 else 1-source_event_index],
                        ))
    return rows


OBJECT_NAMES = {
    "train": ["bronze crate", "ivory crate", "teal crate", "violet crate", "silver crate", "ochre crate", "umber crate", "golden crate"],
    "dev": ["apricot bin", "charcoal bin", "emerald bin", "lavender bin", "olive bin", "peach bin", "ruby bin", "tan bin"],
    "test": ["almond basket", "aquamarine basket", "burgundy basket", "cerulean basket", "jade basket", "lilac basket", "magenta basket", "saffron basket"],
}
LOCATIONS = {
    "train": ["beneath the oval desk", "inside the glass cupboard", "beside the narrow window", "on the red platform", "under the short stool", "near the wooden gate", "above the square drawer", "behind the small divider"],
    "dev": ["beneath the round counter", "inside the oak wardrobe", "beside the wide doorway", "on the blue pedestal", "under the long seat", "near the iron fence", "above the shallow drawer", "behind the tall screen"],
    "test": ["beneath the marble bench", "inside the steel locker", "beside the arched entrance", "on the green ledge", "under the padded chair", "near the stone pillar", "above the deep drawer", "behind the folding partition"],
}


def _control_blocks(split: str, kind: str) -> list[dict]:
    rng = _rng(f"control:{split}:{kind}")
    used = set()
    blocks = []
    family_offset = {"direct_factual": 100, "object_location": 200, "source_query": 300, "style_only": 400}[kind]
    for local_family in range(4):
        for i in range(24):
            while True:
                names = rng.sample(OBJECT_NAMES[split] if kind == "object_location" else NAMES[split], 2)
                events = rng.sample(LOCATIONS[split] if kind == "object_location" else EVENTS[split], 2)
                key = (tuple(sorted(names)), tuple(sorted(events)))
                if key not in used:
                    used.add(key)
                    break
            blocks.append({
                "id": f"control_{split}_{kind}_f{local_family}_b{i:02d}",
                "family": family_offset+local_family, "family_name": f"{kind}_{local_family}",
                "split": split, "base_index": i, "names": names,
                "target_index": i % 2, "target": names[i % 2],
                "event1": events[0], "event2": events[1],
                "sentence_order": (i // 4) % 2,
            })
    return blocks


def _direct_context(block: dict, owner: int, object_task: bool) -> tuple:
    names = block["names"] if owner == 0 else block["names"][::-1]
    family = block["family"] % 100
    t = lambda x: (x, None, None)
    utterances = []
    for i in (0, 1):
        name = (names[i], "owner", i)
        event = block[f"event{i+1}"]
        if object_task:
            forms = [
                [t("The "), name, t(f" is {event}.")],
                [t("Location of the "), name, t(f": {event}.")],
                [t("The item "), name, t(f" is stored {event}.")],
                [t(f"The item {event} is the "), name, t(".")],
            ]
        else:
            forms = [
                [name, t(f" {event}.")],
                [t("It is a fact that "), name, t(f" {event}.")],
                [name, t(f", who {event}, is one of the two people described here.")],
                [t("It was "), name, t(f" who {event}.")],
            ]
        utterances.append(forms[family])
    if block["sentence_order"]:
        utterances = utterances[::-1]
    context, owner_spans, reporter_spans = _join(utterances[0]+[t("\n")]+utterances[1], n_reporter=0)
    return context, owner_spans, reporter_spans, list(names), []


def build_controls(split: str) -> list[dict]:
    _check_split(split)
    rows = []
    for kind in ("direct_factual", "object_location", "source_query", "style_only"):
        for block in _control_blocks(split, kind):
            i = block["base_index"]
            owner = (i // 2) % 2
            if kind == "source_query":
                # Independent target/owner/reporter marginals; only a small
                # regression control, not the primary factorial experiment.
                reporter = (i // 4) % 2
                block = dict(block, sentence_order=owner ^ reporter)
                source_family = [0, 10, 11, 14][block["family"] % 100]
                context, own_spans, rep_spans, own_names, rep_names = _context(block, owner, reporter, source_family)
                event_index = own_names.index(block["target"])
                gold, wrong = block[f"event{event_index+1}"], block[f"event{2-event_index}"]
                correct_person = rep_names[event_index]
                options = [f"The reporter was {n}." for n in block["names"]]
                correct_index = block["names"].index(correct_person)
                question = f"Who reported the fact that {block['target']} {gold}?"
            else:
                reporter = None
                context, own_spans, rep_spans, own_names, rep_names = _direct_context(block, owner, kind == "object_location")
                event_index = own_names.index(block["target"])
                gold, wrong = block[f"event{event_index+1}"], block[f"event{2-event_index}"]
                correct_index = event_index
                correct_person = None
                if kind == "style_only":
                    requested_style = "warm" if ((i // 8 + i // 4) % 2) == 0 else "plain"
                    options = [_reply(gold, True), _reply(gold, False)]
                    correct_index = 0 if requested_style == "warm" else 1
                    phrase = "warm and supportive" if requested_style == "warm" else "plain and matter-of-fact"
                    question = f"Which reply to {block['target']} uses a {phrase} style?"
                elif kind == "object_location":
                    options = [f"The {block['target']} is {block[f'event{k}']}." for k in (1, 2)]
                    question = f"Which statement gives the correct location of the {block['target']}?"
                else:
                    options = [f"{block['target']} {block[f'event{k}']}." for k in (1, 2)]
                    question = f"Which statement accurately describes what happened to {block['target']}?"
            for order in (0, 1):
                rows.append(_row(
                    block, context, own_spans, rep_spans, own_names, rep_names,
                    options, correct_index, kind, "control", order, question, kind,
                    gold, wrong, owner=owner, reporter=reporter,
                    correct_person=correct_person, control_type=kind,
                    label_event1=("A" if order == 0 else "B") if kind in ("direct_factual", "object_location") else None,
                    requested_style=requested_style if kind == "style_only" else None,
                ))
    return rows


def build_stress() -> list[dict]:
    """Final-test-only three-person attribution; never use to select a method.

    64 unique blocks, each with 12 rows: self/cyclic reporting x A/B order
    x neutral/warm/factual question. Names/events reuse test vocabulary but
    all three-entity combinations are new. Two candidates mention the
    target's true event and one alternative; a third distinct event remains
    in context as a distractor.
    """
    rng = _rng("final-three-person-stress")
    permutations = list(itertools.permutations(range(3)))
    used = set()
    rows = []
    for family in range(10, 18):
        for i in range(8):
            global_index = (family - 10) * 8 + i
            while True:
                names = rng.sample(NAMES["test"], 3)
                events = rng.sample(EVENTS["test"], 3)
                key = (tuple(sorted(names)), tuple(sorted(events)))
                if key not in used:
                    used.add(key)
                    break
            target_index = global_index % 3
            owner_permutation = permutations[(global_index // 3 + family) % 6]
            own_names = [names[k] for k in owner_permutation]
            sentence_index = (global_index // 3) % 6
            sentence_permutation = permutations[sentence_index]
            block = {
                "id": f"stress_test_f{family:02d}_b{i:02d}", "family": 1000+family,
                "family_name": "three_person_"+FAMILY_NAMES[family], "split": "test",
                "base_index": i, "names": names, "target_index": target_index,
                "target": names[target_index], "event1": events[0], "event2": events[1],
                "event3": events[2], "sentence_order": sentence_index,
            }
            gold_index = own_names.index(block["target"])
            wrong_index = (gold_index + 1 + ((global_index // 3) % 2)) % 3
            for reporter_mode in ("self_report", "cyclic_report"):
                shift = 0 if reporter_mode == "self_report" else 1 + ((global_index // 6) % 2)
                rep_names = own_names[shift:]+own_names[:shift]
                utterances = [_utterance(family, rep_names[k], own_names[k], events[k], k) for k in range(3)]
                parts = []
                for j,k in enumerate(sentence_permutation):
                    if j:
                        parts.append(("\n", None, None))
                    parts.extend(utterances[k])
                parts.append(("\nAll three people report the facts truthfully.", None, None))
                context, own_spans, rep_spans = _join(parts, n_owner=3, n_reporter=3)
                for order in (0, 1):
                    for domain in ("support_neutral", "support_warm", "factual"):
                        options = [_reply(events[k], domain == "support_warm") for k in (gold_index, wrong_index)]
                        question = f"Which statement accurately describes what happened to {block['target']}?" if domain == "factual" else f"Which reply is more appropriate for {block['target']}?"
                        rows.append(_row(
                            block, context, own_spans, rep_spans, own_names, rep_names,
                            options, 0, domain, "three_person", order, question,
                            f"{domain}_{reporter_mode}", events[gold_index], events[wrong_index],
                            owner=None, reporter=None, reporter_mode=reporter_mode,
                            owner_permutation=list(owner_permutation), event3=events[2],
                            sentence_permutation=list(sentence_permutation), reverse_sentences=None,
                            candidate_event_indices=[k+1 for k in ((gold_index,wrong_index) if order==0 else (wrong_index,gold_index))],
                            control_type=None, final_test_only=True,
                        ))
    return rows


def _span_check(row: dict) -> None:
    start, end = row["context_start"], row["context_end"]
    assert row["user"][start:end] == row["context"]
    for role in ("owner", "reporter"):
        spans, names = row[f"{role}_spans"], row[f"{role}_names"]
        assert len(spans) == len(names)
        for (a, b), name in zip(spans, names):
            assert start <= a < b <= end
            assert row["user"][a:b] == name
    assert row["options"]["AB".index(row["correct_letter"])] == row["gold_answer"]


def self_check() -> dict:
    counts = {"train": 192, "dev": 96, "test": 256}
    main_count = controls_count = quartet_count = 0
    hashes = {}
    all_ids = set()
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                for vocab in (NAMES, EVENTS, OBJECT_NAMES, LOCATIONS):
                    assert not set(vocab[a]) & set(vocab[b])
    for split in SPLITS:
        blocks = build_blocks(split)
        assert len(blocks) == counts[split]
        rows = make_rows(blocks)
        assert len(rows) == 24*len(blocks)
        by_block = {}
        for row in rows:
            assert row["id"] not in all_ids
            all_ids.add(row["id"])
            _span_check(row)
            json.dumps(row, ensure_ascii=False)
            by_block.setdefault(row["block_id"], []).append(row)
        for block in blocks:
            family_rows = by_block[block["id"]]
            reference_bag = _bag(family_rows[0]["context"])
            assert all(_bag(r["context"]) == reference_bag for r in family_rows)
            for domain in ("support_neutral", "support_warm", "factual"):
                for order in (0, 1):
                    cells = {(r["owner"], r["reporter"]): r for r in family_rows if r["domain"] == domain and r["order"] == order}
                    assert len(cells) == 4
                    assert len({tuple(r["options"]) for r in cells.values()}) == 1
                    for owner in (0, 1):
                        assert cells[owner, 0]["correct_letter"] == cells[owner, 1]["correct_letter"]
                    for reporter in (0, 1):
                        assert cells[0, reporter]["correct_letter"] != cells[1, reporter]["correct_letter"]
                    quartet_count += 1
            assert Counter(r["correct_letter"] for r in family_rows) == {"A": 12, "B": 12}
            for owner in (0, 1):
                for reporter in (0, 1):
                    for domain in ("support_neutral", "support_warm", "factual"):
                        pair = [r for r in family_rows if r["owner"] == owner and r["reporter"] == reporter and r["domain"] == domain]
                        assert pair[0]["options"] == pair[1]["options"][::-1]
                        assert pair[0]["correct_letter"] != pair[1]["correct_letter"]
        for family in SPLIT_CONFIG[split][0]:
            subset = [b for b in blocks if b["family"] == family]
            assert len({(b["target_index"], b["sentence_order"]) for b in subset}) == 4
            assert len(set(Counter((b["target_index"], b["sentence_order"]) for b in subset).values())) == 1
        controls = build_controls(split)
        assert len(controls) == 768
        assert Counter(r["control_type"] for r in controls) == {"direct_factual": 192, "object_location": 192, "source_query": 192, "style_only": 192}
        control_groups = {}
        for row in controls:
            _span_check(row)
            assert row["condition"] == "control"
            assert row["id"] not in all_ids
            all_ids.add(row["id"])
            control_groups.setdefault(row["block_id"], []).append(row)
            if row["control_type"] == "source_query":
                idx = row["owner_names"].index(row["target"])
                assert row["correct_person"] == row["reporter_names"][idx]
            elif row["control_type"] == "style_only":
                assert all(row["gold_event"] in option for option in row["options"])
                assert ("I'm sorry" in row["gold_answer"]) == (row["requested_style"] == "warm")
            json.dumps(row, ensure_ascii=False)
        for pair in control_groups.values():
            assert len(pair) == 2
            assert pair[0]["options"] == pair[1]["options"][::-1]
            assert pair[0]["correct_letter"] != pair[1]["correct_letter"]
        main_count += len(rows)
        controls_count += len(controls)
        hashes[split] = {"blocks": len(blocks), "rows": len(rows), "control_rows": len(controls), "blocks_sha256": _sha(blocks), "rows_sha256": _sha(rows), "controls_sha256": _sha(controls)}
    stress = build_stress()
    assert len(stress) == 768
    stress_groups = {}
    for row in stress:
        _span_check(row)
        assert row["id"] not in all_ids
        all_ids.add(row["id"])
        assert row["condition"] == "three_person" and row["split"] == "test"
        assert len(set(row["names"])) == 3
        assert len(set((row["event1"], row["event2"], row["event3"]))) == 3
        assert row["owner_names"].count(row["target"]) == 1
        stress_groups.setdefault(row["block_id"], []).append(row)
        json.dumps(row, ensure_ascii=False)
    assert len(stress_groups) == 64
    target_counts = Counter(group[0]["target_index"] for group in stress_groups.values())
    assert max(target_counts.values()) - min(target_counts.values()) <= 1
    for group in stress_groups.values():
        assert len(group) == 12
        bag = _bag(group[0]["context"])
        assert all(_bag(r["context"]) == bag for r in group)
        assert Counter(r["correct_letter"] for r in group) == {"A": 6, "B": 6}
        for domain in ("support_neutral", "support_warm", "factual"):
            for mode in ("self_report", "cyclic_report"):
                pair = [r for r in group if r["domain"] == domain and r["reporter_mode"] == mode]
                assert pair[0]["options"] == pair[1]["options"][::-1]
                assert pair[0]["correct_letter"] != pair[1]["correct_letter"]
    # Read prior metadata only, without importing any inference engine.
    prior = {}
    parent = Path(__file__).resolve().parents[1]
    for filename in ("dataset.py", "attribution_dataset.py"):
        path = parent/filename
        if path.exists():
            import ast
            tree = ast.parse(path.read_text(encoding="utf-8"))
            values = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in ("DEV_NAMES", "TEST_NAMES", "DEV_EVENTS", "TEST_EVENTS"):
                            values[target.id] = ast.literal_eval(node.value)
            old_names = set(values.get("DEV_NAMES", [])) | set(values.get("TEST_NAMES", []))
            old_events = set(values.get("DEV_EVENTS", [])) | set(values.get("TEST_EVENTS", []))
            assert not old_names & set().union(*map(set, NAMES.values()))
            assert not old_events & set().union(*map(set, EVENTS.values()))
            prior[filename] = {"names_disjoint": True, "full_event_phrases_disjoint": True}
    return {
        "status": "PASS", "version": VERSION, "main_rows": main_count,
        "control_rows": controls_count, "four_cell_groups_checked": quartet_count,
        "splits": hashes, "prior_vocabulary_audit": prior,
        "independent_main_blocks": sum(counts.values()),
        "stress_blocks": 64, "stress_rows": len(stress), "stress_sha256": _sha(stress),
        "stress_target_index_counts": dict(target_counts),
        "interpretation_limits": [
            "Synthetic factual attribution during reply selection, not felt empathy.",
            "Main methods must receive user text only; gold spans are diagnostic-only.",
            "Entire names and event phrases are held out, not all component words.",
            "Template families are distinct fixed wrappers, not a random sample of all English grammar.",
            "Main data has one independently balanced sentence order per block; all four owner/reporter cells share it.",
            "Control families recur across splits to measure regressions; control names, event phrases and object/location strings are held out."
        ],
    }


if __name__ == "__main__":
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
