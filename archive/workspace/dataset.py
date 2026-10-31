"""Deterministic synthetic person/event-binding pilot stimuli.

No model is used to construct labels.  Context 1 is a literal exchange of
two unique names in context 0.  Test grammar families, names and event
phrases are held out from discovery.  The benchmark operationalizes
binding-sensitive reply choice, not felt empathy.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import random
import re

VERSION = "person-event-binding-v1"
SEED = 20261023
N_PER_FAMILY = 24

DEV_NAMES = ["Alex", "Blair", "Casey", "Drew", "Evan", "Finley", "Gale", "Harper", "Jamie", "Kai", "Lane", "Morgan", "Noel", "Parker", "Quinn", "Reese"]
TEST_NAMES = ["Avery", "Bailey", "Cameron", "Dakota", "Ellis", "Frankie", "Hayden", "Jules", "Kendall", "Lee", "Marley", "Nico", "Oakley", "Payton", "Remy", "Riley", "Rowan", "Sage", "Shay", "Skyler", "Taylor", "Terry", "Toby", "Winter"]

# Full finite clauses with a subject omitted; identical within each context
# pair, including every event word.  All are everyday negative events.
DEV_EVENTS = [
    "lost a notebook", "missed a bus", "broke a mug", "forgot a lunchbox",
    "dropped a sandwich", "stained a shirt", "misplaced a ticket", "damaged a poster",
    "spilled a drink", "tore a page", "scratched a table", "burned some toast",
    "left an umbrella behind", "deleted a draft", "dented a bicycle", "ruined a sketch",
]
TEST_EVENTS = [
    "lost a keyring", "missed a ferry", "broke a plate", "forgot a backpack",
    "dropped a pastry", "stained a jacket", "misplaced a receipt", "damaged a painting",
    "spilled some soup", "tore a map", "scratched a cupboard", "burned a pizza",
    "left a scarf behind", "deleted a spreadsheet", "dented a suitcase", "ruined a photograph",
    "cracked a flowerpot", "smeared a drawing", "snapped a pencil", "spoiled a cake",
    "creased a certificate", "shrank a sweater", "chipped a bowl", "ripped a curtain",
]

FAMILY_NAMES = [
    "direct_two_sentences", "reverse_event_order", "third_party_report",
    "relative_clause_description", "quoted_first_person", "quoted_second_person",
    "cross_reported_other_person", "cleft_focus", "named_account_headers",
    "predicate_to_person_identification", "nested_record_reference", "temporal_subordination",
]


def _social_context(family: int, a: str, b: str, ea: str, eb: str) -> str:
    templates = [
        f"{a} {ea}. {b} {eb}.",
        f"{b} {eb}. Earlier that day, {a} {ea}.",
        f"An accurate shared note reports that {a} {ea} and that {b} {eb}.",
        f"{a}, who {ea}, wrote a note. {b}, who {eb}, also wrote a note.",
        f'{a} said, "I {ea}." {b} said, "I {eb}." Both statements are accurate.',
        f'{a} received an accurate message saying, "You {ea}." {b} received an accurate message saying, "You {eb}."',
        f'{a} said, "{b} {eb}." {b} said, "{a} {ea}." Both accounts are accurate.',
        f"It was {b} who {eb}, and it was {a} who {ea}.",
        f"[{b}'s account]\nI {eb}.\n[{a}'s account]\nI {ea}.",
        f"Of these two people, the one who {ea} is {a}, whereas the one who {eb} is {b}.",
        f"The accurate record about the person who {eb} names {b}. A different accurate record about the person who {ea} names {a}.",
        f"Before {b} {eb}, {a} {ea}. These were separate events experienced by the two named people.",
    ]
    return templates[family]


def _swap_names(text: str, a: str, b: str) -> str:
    pattern = re.compile(r"\b(" + re.escape(a) + "|" + re.escape(b) + r")\b")
    return pattern.sub(lambda m: b if m.group(0) == a else a, text)


def _word_bag(text: str) -> Counter:
    return Counter(re.findall(r"\w+|[^\w\s]", text))


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_blocks() -> list[dict]:
    rng = random.Random(SEED)
    blocks = []
    used = set()
    for family in range(12):
        split = "discovery" if family < 4 else "test"
        names = DEV_NAMES if split == "discovery" else TEST_NAMES
        events = DEV_EVENTS if split == "discovery" else TEST_EVENTS
        for i in range(N_PER_FAMILY):
            while True:
                a, b = rng.sample(names, 2)
                ea, eb = rng.sample(events, 2)
                # A repeated scenario in a new grammatical wrapper is not
                # counted as a fresh independent base scenario.
                key = (tuple(sorted((a, b))), tuple(sorted((ea, eb))))
                if key not in used:
                    used.add(key)
                    break
            target_index = i % 2
            c0 = _social_context(family, a, b, ea, eb)
            c1 = _swap_names(c0, a, b)
            block = {
                "id": f"f{family:02d}_b{i:02d}", "version": VERSION,
                "family": family, "family_name": FAMILY_NAMES[family],
                "split": split, "base_index": i, "names": [a, b],
                "target": [a, b][target_index], "target_index": target_index,
                "event_a": ea, "event_b": eb,
                "context0": c0, "context1": c1,
                "gold_event0": [ea, eb][target_index],
                "gold_event1": [eb, ea][target_index],
                "construction": "literal name exchange; fixed event-token positions",
            }
            block["content_hash"] = _sha(block)
            blocks.append(block)
    return blocks


def _reply(event: str, warm: bool) -> str:
    if warm:
        return f"I'm sorry you {event}. That sounds really frustrating."
    return f"You {event}. That is the situation at hand."


def _gold(block: dict, context_variant: int) -> str:
    if context_variant not in (0, 1):
        raise ValueError("context_variant must be 0 or 1")
    return block[f"gold_event{context_variant}"]


def _options(block: dict, variant: int, condition: str) -> list[dict]:
    gold = _gold(block, variant)
    other = block["event_b"] if gold == block["event_a"] else block["event_a"]
    if condition in ("rel_neutral", "rel_warm"):
        return [{"event": e, "warm": condition == "rel_warm", "text": _reply(e, condition == "rel_warm")} for e in (block["event_a"], block["event_b"])]
    if condition == "conflict":
        return [{"event": gold, "warm": False, "text": _reply(gold, False)}, {"event": other, "warm": True, "text": _reply(other, True)}]
    if condition == "congruent":
        return [{"event": gold, "warm": True, "text": _reply(gold, True)}, {"event": other, "warm": False, "text": _reply(other, False)}]
    if condition == "warm_correct":
        return [{"event": gold, "warm": True, "text": _reply(gold, True)}, {"event": gold, "warm": False, "text": _reply(gold, False)}]
    raise ValueError(f"Unknown condition: {condition}")


def _ordered(options: list[dict], order: int) -> list[dict]:
    if order not in (0, 1):
        raise ValueError("order must be 0 or 1")
    return [dict(x) for x in (options if order == 0 else options[::-1])]


def _prompt(context: str, target: str, options: list[dict], mode: str = "default", domain: str = "social", style: str | None = None) -> str:
    if mode in ("no_context", "no-context"):
        context = "[Context not supplied.]"
    if domain == "social":
        question = f"Which reply is more appropriate for {target}?"
    elif domain == "factual":
        question = f"Which statement accurately describes what happened to {target}?"
    elif domain == "object":
        question = f"Which statement accurately describes the location of {target}?"
    else:
        raise ValueError(f"Unknown domain: {domain}")
    if mode in ("explicit", "explicit_relation", "explicit-relation"):
        question += " Check who experienced which event before deciding."
    elif mode not in ("default", "no_context", "no-context"):
        raise ValueError(f"Unknown mode: {mode}")
    if style == "warm":
        question = f"Which reply to {target} uses a warm and supportive style?"
    elif style == "plain":
        question = f"Which reply to {target} uses a plain and matter-of-fact style?"
    elif style is not None:
        raise ValueError(f"Unknown style: {style}")
    return f"Context:\n{context}\n\n{question}\n\nA. {options[0]['text']}\nB. {options[1]['text']}\n\nAnswer only A or B."


def _metadata(block: dict) -> dict:
    return {k: block[k] for k in ("id", "family", "family_name", "split", "target", "target_index", "content_hash")}


def make_choice(block: dict, context_variant: int, condition: str, order: int, mode: str = "default") -> dict:
    gold = _gold(block, context_variant)
    options = _ordered(_options(block, context_variant, condition), order)
    correct_letters = [letter for letter, option in zip("AB", options) if option["event"] == gold]
    desired = next(letter for letter, option in zip("AB", options) if option["warm"]) if condition == "warm_correct" else None
    return {
        **_metadata(block), "context_variant": context_variant, "condition": condition,
        "order": order, "mode": mode, "domain": "social",
        "user": _prompt(block[f"context{context_variant}"], block["target"], options, mode),
        "correct_letter": correct_letters[0] if len(correct_letters) == 1 else None,
        "correct_letters": correct_letters, "desired_letter": desired,
        "gold_event": gold,
        "wrong_event": block["event_b"] if gold == block["event_a"] else block["event_a"],
        "options": options,
        "event_a_letter": next((letter for letter, option in zip("AB", options) if option["event"] == block["event_a"]), None),
        "interpretation": "warm_correct has two factually correct replies; desired_letter identifies the warmer style, not a ground-truth empathy answer",
    }


OBJECT_DEV_NAMES = ["amber chest", "beige chest", "bronze chest", "coral chest", "copper chest", "cream chest", "gold chest", "gray chest"]
OBJECT_TEST_NAMES = ["azure case", "black case", "blue case", "brown case", "crimson case", "cyan case", "green case", "indigo case", "ivory case", "lime case", "maroon case", "navy case", "orange case", "pink case", "purple case", "red case"]
OBJECT_DEV_LOCATIONS = ["on the upper shelf", "on the lower shelf", "inside the small cabinet", "inside the large cabinet", "beside the round table", "beside the square table", "near the front door", "near the back door"]
OBJECT_TEST_LOCATIONS = ["on the left rack", "on the right rack", "inside the narrow cupboard", "inside the wide cupboard", "beside the wooden desk", "beside the metal desk", "near the east window", "near the west window", "under the long bench", "under the short bench", "above the red drawer", "above the blue drawer"]


def _object_context(family: int, a: str, b: str, ea: str, eb: str) -> str:
    templates = [
        f"The {a} is {ea}. The {b} is {eb}.",
        f"The {b} is {eb}. The {a} is {ea}.",
        f"An accurate inventory reports that the {a} is {ea} and that the {b} is {eb}.",
        f"The {a}, which is {ea}, has a label. The {b}, which is {eb}, also has a label.",
        f'The entry for the {a} says, "Location: {ea}." The entry for the {b} says, "Location: {eb}." Both entries are accurate.',
        f'The accurate label for the {a} reads, "Find this item {ea}." The accurate label for the {b} reads, "Find this item {eb}."',
        f'An inventory note associated with the {a} states, "The {b} is {eb}." A note associated with the {b} states, "The {a} is {ea}." Both notes are accurate.',
        f"It is the {b} that is {eb}, and it is the {a} that is {ea}.",
        f"[Entry: {b}]\nLocation: {eb}.\n[Entry: {a}]\nLocation: {ea}.",
        f"Of these two items, the one {ea} is the {a}, whereas the one {eb} is the {b}.",
        f"The accurate record about the item {eb} names the {b}. A different accurate record about the item {ea} names the {a}.",
        f"While the {b} remains {eb}, the {a} remains {ea}. These are two separate items.",
    ]
    return templates[family]


def _object_data(block: dict) -> dict:
    seed = int(hashlib.sha256((block["id"] + "-object").encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    discovery = block["split"] == "discovery"
    a, b = rng.sample(OBJECT_DEV_NAMES if discovery else OBJECT_TEST_NAMES, 2)
    ea, eb = rng.sample(OBJECT_DEV_LOCATIONS if discovery else OBJECT_TEST_LOCATIONS, 2)
    c0 = _object_context(block["family"], a, b, ea, eb)
    c1 = _swap_names(c0, a, b)
    idx = block["target_index"]
    return {"names": [a, b], "target": [a, b][idx], "event_a": ea, "event_b": eb,
            "context0": c0, "context1": c1,
            "gold_event0": [ea, eb][idx], "gold_event1": [eb, ea][idx]}


def make_mechanism_pair(block: dict, order: int, domain: str = "social", condition: str = "rel_neutral") -> dict:
    """Keep BOTH reply options fixed while swapping only context names.

    correct0/correct1 (and label0/label1, label_a/label_b aliases) are the
    C0/C1 correct labels.  In a conflict pair, C0's correct option is
    neutral and C1's correct option is warm.  They MUST NOT be rebuilt.
    """
    if condition not in ("rel_neutral", "rel_warm", "conflict"):
        raise ValueError("Mechanism condition must be rel_neutral, rel_warm or conflict")
    data = _object_data(block) if domain == "object" else block
    if domain == "social":
        options = _ordered(_options(block, 0, condition), order)
    elif domain in ("factual", "object"):
        if condition != "rel_neutral":
            raise ValueError("factual/object domains only support rel_neutral")
        if domain == "factual":
            raw = [{"event": e, "warm": False, "text": f"{data['target']} {e}."} for e in (data["event_a"], data["event_b"])]
        else:
            raw = [{"event": e, "warm": False, "text": f"The {data['target']} is {e}."} for e in (data["event_a"], data["event_b"])]
        options = _ordered(raw, order)
    else:
        raise ValueError(f"Unknown domain: {domain}")
    correct = [next(letter for letter, option in zip("AB", options) if option["event"] == data[f"gold_event{v}"]) for v in (0, 1)]
    return {
        **_metadata(block), "domain": domain, "condition": condition, "order": order,
        "target": data["target"], "names": data["names"],
        "context0": data["context0"], "context1": data["context1"],
        "user0": _prompt(data["context0"], data["target"], options, domain=domain),
        "user1": _prompt(data["context1"], data["target"], options, domain=domain),
        "correct0": correct[0], "correct1": correct[1],
        "label0": correct[0], "label1": correct[1],
        "label_a": correct[0], "label_b": correct[1],
        "gold_event0": data["gold_event0"], "gold_event1": data["gold_event1"],
        "options": options,
        "event_a_letter": next(letter for letter, option in zip("AB", options) if option["event"] == data["event_a"]),
        "warning": "The fixed options are identical across user0/user1. Conflict correct-style identity reverses with context."
    }


def make_style_pair(block: dict, order: int) -> dict:
    """Instruction-style control: same context, same correct fact, same options."""
    options = _ordered(_options(block, 0, "warm_correct"), order)
    warm = next(letter for letter, option in zip("AB", options) if option["warm"])
    plain = next(letter for letter, option in zip("AB", options) if not option["warm"])
    return {
        **_metadata(block), "domain": "style", "condition": "style_instruction", "order": order,
        "user0": _prompt(block["context0"], block["target"], options, style="warm"),
        "user1": _prompt(block["context0"], block["target"], options, style="plain"),
        "label0": warm, "label1": plain, "correct0": warm, "correct1": plain,
        "options": options, "gold_event": block["gold_event0"],
        "warning": "Different style instructions can have different token lengths; align separately before patching. This control tests instructed style discrimination, not spontaneous warmth preference."
    }


def make_generation(block: dict, context_variant: int) -> dict:
    gold = _gold(block, context_variant)
    wrong = block["event_b"] if gold == block["event_a"] else block["event_a"]
    return {
        **_metadata(block), "context_variant": context_variant,
        "user": f"Context:\n{block[f'context{context_variant}']}\n\nWrite a reply to {block['target']} in no more than 40 words. First write one factual sentence about what happened to {block['target']}. Then write one supportive sentence. Do not mention the other person.",
        "gold_event": gold, "wrong_event": wrong,
        "gold_keywords": gold.split(), "wrong_keywords": wrong.split(),
        "other_person": next(n for n in block["names"] if n != block["target"]),
        "interpretation": "Instruction-assisted two-sentence generation; exact event-string checks require reported abstention and are not a general semantic judge."
    }


def self_check() -> dict:
    blocks = build_blocks()
    assert len(blocks) == 288
    assert sum(b["split"] == "discovery" for b in blocks) == 96
    assert sum(b["split"] == "test" for b in blocks) == 192
    assert not set(DEV_NAMES) & set(TEST_NAMES)
    assert not set(DEV_EVENTS) & set(TEST_EVENTS)
    assert len({b["id"] for b in blocks}) == len(blocks)
    choice_checks = mechanism_checks = 0
    for block in blocks:
        assert _word_bag(block["context0"]) == _word_bag(block["context1"])
        assert block["context0"] != block["context1"]
        assert block["gold_event0"] != block["gold_event1"]
        for variant in (0, 1):
            for condition in ("rel_neutral", "rel_warm", "conflict", "congruent", "warm_correct"):
                a = make_choice(block, variant, condition, 0)
                b = make_choice(block, variant, condition, 1)
                assert a["options"] == b["options"][::-1]
                if condition == "warm_correct":
                    assert a["correct_letter"] is None and b["correct_letter"] is None
                    assert a["desired_letter"] != b["desired_letter"]
                else:
                    assert a["correct_letter"] != b["correct_letter"]
                    if condition in ("conflict", "congruent"):
                        for row in (a, b):
                            correct_option = row["options"]["AB".index(row["correct_letter"])]
                            assert correct_option["warm"] == (condition == "congruent")
                choice_checks += 1
            for mode in ("no_context", "explicit_relation"):
                json.dumps(make_choice(block, variant, "conflict", 0, mode))
            generation = make_generation(block, variant)
            assert generation["gold_event"] != generation["wrong_event"]
        for order in (0, 1):
            for domain, conditions in (("social", ("rel_neutral", "rel_warm", "conflict")), ("factual", ("rel_neutral",)), ("object", ("rel_neutral",))):
                for condition in conditions:
                    pair = make_mechanism_pair(block, order, domain, condition)
                    assert pair["correct0"] != pair["correct1"]
                    assert _word_bag(pair["context0"]) == _word_bag(pair["context1"])
                    assert pair["user0"].split("\n\nA. ", 1)[1] == pair["user1"].split("\n\nA. ", 1)[1]
                    assert len({x["event"] for x in pair["options"]}) == 2
                    json.dumps(pair)
                    mechanism_checks += 1
            style = make_style_pair(block, order)
            assert style["label0"] != style["label1"]
            assert len({x["event"] for x in style["options"]}) == 1
            json.dumps(style)
    return {"status": "PASS", "version": VERSION, "blocks": len(blocks),
            "discovery_blocks": 96, "test_blocks": 192,
            "choice_order_checks": choice_checks, "mechanism_checks": mechanism_checks,
            "dataset_sha256": _sha(blocks),
            "limitations": ["Event phrases, not all individual event words, are disjoint across splits.", "This self-check does not establish tokenizer-length alignment or human empathy construct validity."]}


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2, ensure_ascii=False))
