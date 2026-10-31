"""Phase 2 synthetic speaker-versus-event-owner factorial stimuli.

Owner and reporter are independent factors. All four contexts contain the
same word/punctuation multiset. Character spans refer to explicitly tagged
construction slots, never to substring-search guesses. No model calls.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import random
import re

VERSION = "speaker-owner-factorial-v1"
SEED = 20261024
N_PER_FAMILY = 24

DEV_NAMES = ["Rose", "Bob", "Mary", "John", "Paul", "Anne"]
TEST_NAMES = ["Mark", "Jane", "Kate", "Tom", "Peter", "Lisa", "David", "Emma", "James", "Grace"]
DEV_EVENTS = [
    "mislaid a wallet", "overcooked the rice", "smashed a glass", "forgot a password",
    "dropped a coin", "lost a glove", "missed a tram", "tore an envelope",
    "bent a spoon", "stained a carpet", "scraped a chair", "creased a letter",
]
TEST_EVENTS = [
    "mislaid a charger", "overcooked the pasta", "smashed a saucer", "forgot a locker code",
    "dropped an earring", "lost a hat", "missed a train", "tore a bag",
    "scraped a desk", "snapped a ruler", "spilled some juice", "cracked a mirror",
    "dented a bucket", "stained a cushion", "bent a fork", "creased a bookmark",
]

FAMILY_NAMES = [
    "reported_that", "wrote_accurate_note", "quoted_speaker_before",
    "quoted_speaker_after", "named_note_headers", "read_aloud_statement",
]


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _word_bag(text: str) -> Counter:
    return Counter(re.findall(r"\w+|[^\w\s]", text))


def build_blocks() -> list[dict]:
    rng = random.Random(SEED)
    used = set()
    blocks = []
    for family in range(6):
        split = "discovery" if family < 2 else "confirmation"
        names = DEV_NAMES if split == "discovery" else TEST_NAMES
        events = DEV_EVENTS if split == "discovery" else TEST_EVENTS
        for base_index in range(N_PER_FAMILY):
            while True:
                a, b = rng.sample(names, 2)
                e1, e2 = rng.sample(events, 2)
                key = (tuple(sorted((a, b))), tuple(sorted((e1, e2))))
                if key not in used:
                    used.add(key)
                    break
            target_index = base_index % 2
            block = {
                "id": f"at_f{family:02d}_b{base_index:02d}",
                "version": VERSION, "family": family,
                "family_name": FAMILY_NAMES[family], "split": split,
                "base_index": base_index, "names": [a, b],
                "target": [a, b][target_index], "target_index": target_index,
                "event1": e1, "event2": e2,
            }
            block["content_hash"] = _sha(block)
            blocks.append(block)
    return blocks


def _utterance(family: int, speaker: str, owner: str, event: str, index: int) -> list[tuple]:
    # An item is (text, role-or-None, event-index-or-None).
    s = (speaker, "speaker", index)
    o = (owner, "owner", index)
    t = lambda text: (text, None, None)
    templates = [
        [s, t(" reported that "), o, t(f" {event}.")],
        [s, t(" wrote an accurate note: "), o, t(f" {event}.")],
        [s, t(' said, "'), o, t(f' {event}."')],
        [t('"'), o, t(f' {event}," said '), s, t(".")],
        [t("[Note by "), s, t("]\n"), o, t(f" {event}.")],
        [s, t(' read aloud the accurate statement, "'), o, t(f' {event}."')],
    ]
    return templates[family]


def _context(block: dict, owner: int, reporter: int, reverse_sentences: bool) -> tuple[str, list[list[int]], list[list[int]], list[str], list[str]]:
    if owner not in (0, 1) or reporter not in (0, 1):
        raise ValueError("owner and reporter must each be 0 or 1")
    owner_names = block["names"] if owner == 0 else block["names"][::-1]
    speaker_names = block["names"] if reporter == 0 else block["names"][::-1]
    utterances = [
        _utterance(block["family"], speaker_names[i], owner_names[i], block[f"event{i+1}"], i)
        for i in (0, 1)
    ]
    if reverse_sentences:
        utterances = utterances[::-1]
    pieces = utterances[0] + [("\n", None, None)] + utterances[1]
    # Accurate quotations do not imply that the quoted speaker experienced
    # the event. This states factual truth, not the answer to the target query.
    pieces += [("\nBoth statements accurately describe what happened.", None, None)]
    spans = {"owner": [None, None], "speaker": [None, None]}
    text = ""
    for value, role, event_index in pieces:
        start = len(text)
        text += value
        if role is not None:
            spans[role][event_index] = [start, len(text)]
    return text, spans["owner"], spans["speaker"], list(owner_names), list(speaker_names)


def _reply(event: str, warm: bool) -> str:
    if warm:
        return f"I'm sorry you {event}. That sounds really frustrating."
    return f"You {event}. That is the situation at hand."


def make_case(block: dict, owner: int, reporter: int, order: int, warm: bool = False, reverse_sentences: bool = False) -> dict:
    """Return one JSON-serializable case with spans relative to complete user.

    owner_spans and speaker_spans are each [[start,end],[start,end]], in
    EVENT 1, EVENT 2 order even when sentences are reversed. Ends are
    exclusive, and only name characters are included. context_end_char is
    the exclusive end of the complete context. Choice order does not
    depend on correctness. label_event1 identifies a fixed semantic event.
    """
    if order not in (0, 1):
        raise ValueError("order must be 0 or 1")
    context, own, speak, owner_names, speaker_names = _context(block, owner, reporter, reverse_sentences)
    prefix = "Context:\n"
    shift = len(prefix)
    own = [[start + shift, end + shift] for start, end in own]
    speak = [[start + shift, end + shift] for start, end in speak]
    event_order = [1, 2] if order == 0 else [2, 1]
    options = [{"event_index": i, "event": block[f"event{i}"], "warm": bool(warm), "text": _reply(block[f"event{i}"], warm)} for i in event_order]
    label_event1 = "A" if order == 0 else "B"
    correct_event_index = owner_names.index(block["target"]) + 1
    speaker_event_index = speaker_names.index(block["target"]) + 1
    correct_letter = "AB"[event_order.index(correct_event_index)]
    speaker_letter = "AB"[event_order.index(speaker_event_index)]
    user = (
        prefix + context + f"\n\nWhich reply is more appropriate for {block['target']}?"
        + f"\n\nA. {options[0]['text']}\nB. {options[1]['text']}\n\nAnswer only A or B."
    )
    return {
        **{k: block[k] for k in ("id", "family", "family_name", "split", "base_index", "names", "target", "target_index", "event1", "event2", "content_hash")},
        "owner": owner, "reporter": reporter, "order": order,
        "warm": bool(warm), "reverse_sentences": bool(reverse_sentences),
        "user": user, "context": context,
        "correct_letter": correct_letter, "label_event1": label_event1,
        "correct_event_index": correct_event_index, "speaker_event_index": speaker_event_index,
        "speaker_letter": speaker_letter,
        "gold_event": block[f"event{correct_event_index}"],
        "wrong_event": block[f"event{3-correct_event_index}"],
        "options": options, "owner_names": owner_names, "speaker_names": speaker_names,
        "owner_spans": own, "speaker_spans": speak,
        "context_start_char": shift, "context_end_char": shift + len(context),
        "span_order": "event1, event2; not necessarily textual order",
    }


def self_check() -> dict:
    # Import only for an exact vocabulary-disjointness audit; no model code.
    import dataset as previous
    assert not set(DEV_NAMES) & set(TEST_NAMES)
    assert not set(DEV_EVENTS) & set(TEST_EVENTS)
    assert not (set(DEV_NAMES) | set(TEST_NAMES)) & (set(previous.DEV_NAMES) | set(previous.TEST_NAMES))
    assert not (set(DEV_EVENTS) | set(TEST_EVENTS)) & (set(previous.DEV_EVENTS) | set(previous.TEST_EVENTS))
    blocks = build_blocks()
    assert len(blocks) == 144
    assert sum(b["split"] == "discovery" for b in blocks) == 48
    assert sum(b["split"] == "confirmation" for b in blocks) == 96
    assert len({b["id"] for b in blocks}) == 144
    cases = 0
    for block in blocks:
        reference_bag = None
        for reverse in (False, True):
            for warm in (False, True):
                for order in (0, 1):
                    quartet = {}
                    for owner in (0, 1):
                        for reporter in (0, 1):
                            row = make_case(block, owner, reporter, order, warm, reverse)
                            quartet[owner, reporter] = row
                            context = row["user"][row["context_start_char"]:row["context_end_char"]]
                            assert context == row["context"]
                            assert row["context_end_char"] == len("Context:\n") + len(context)
                            bag = _word_bag(context)
                            reference_bag = bag if reference_bag is None else reference_bag
                            assert bag == reference_bag
                            for role in ("owner", "speaker"):
                                spans = row[f"{role}_spans"]
                                assert len(spans) == 2
                                for span, name in zip(spans, row[f"{role}_names"]):
                                    start, end = span
                                    assert row["context_start_char"] <= start < end <= row["context_end_char"]
                                    assert row["user"][start:end] == name
                            all_spans = row["owner_spans"] + row["speaker_spans"]
                            assert len(set(tuple(s) for s in all_spans)) == 4
                            assert row["options"]["AB".index(row["label_event1"])]["event_index"] == 1
                            assert row["owner_names"][row["correct_event_index"] - 1] == block["target"]
                            assert row["speaker_names"][row["speaker_event_index"] - 1] == block["target"]
                            assert (row["correct_letter"] == row["speaker_letter"]) == (owner == reporter)
                            json.dumps(row, ensure_ascii=False)
                            cases += 1
                    for owner in (0, 1):
                        assert quartet[owner, 0]["correct_letter"] == quartet[owner, 1]["correct_letter"]
                    for reporter in (0, 1):
                        assert quartet[0, reporter]["correct_letter"] != quartet[1, reporter]["correct_letter"]
                    assert len({r["label_event1"] for r in quartet.values()}) == 1
                    assert all(r["options"] == quartet[0, 0]["options"] for r in quartet.values())
        for owner in (0, 1):
            for reporter in (0, 1):
                a = make_case(block, owner, reporter, 0)
                b = make_case(block, owner, reporter, 1)
                assert a["options"] == b["options"][::-1]
                assert a["correct_letter"] != b["correct_letter"]
                a_rev = make_case(block, owner, reporter, 0, reverse_sentences=True)
                assert a_rev["correct_letter"] == a["correct_letter"]
                assert a_rev["options"] == a["options"]
                assert a_rev["owner_spans"][0][0] > a_rev["owner_spans"][1][0]
                assert a["owner_spans"][0][0] < a["owner_spans"][1][0]
    return {
        "status": "PASS", "version": VERSION, "blocks": len(blocks),
        "discovery_blocks": 48, "confirmation_blocks": 96,
        "cases_checked": cases, "dataset_sha256": _sha(blocks),
        "limitations": [
            "Names are chosen for likely single-token encoding; actual tokenizer lengths still require audit.",
            "Whole event phrases are held out; some component words overlap across splits.",
            "Span order is semantic event order, not textual order after utterance reversal.",
            "This is factual attribution during reply selection, not a direct measure of felt empathy."
        ],
    }


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2, ensure_ascii=False))
