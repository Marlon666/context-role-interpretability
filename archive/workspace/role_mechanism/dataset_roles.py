"""Synthetic grammatical-role representation and causal-use dataset.

There is a three-person roster and one event per base scenario. Reporter
and event experiencer independently occupy every roster slot (3 x 3).
Labels are roster positions, not global name classes. This is a narrow
literal attribution task, not a measure of empathy or mental-state reading.

Public API:
  build_blocks(split=None)
  build_contexts(blocks=None, split=None)
  make_question(context, role, order=0)
  build_rows(split, orders=None)  # train/dev: order 0; test: orders 0,1,2
  build_pairs(contexts, variable=None)  # both directed role changes by default
  self_check()

user_prefix includes a fixed '\n\n' after 'End of account.'. context_end
is the exclusive character position of the final punctuation BEFORE that
separator. The exact same prefix is used before all questions and choices.
Tokenization of the selected context-end token must still be audited by the
model runner. Role/roster spans are relative to the full user prefix.
"""
from collections import Counter, defaultdict
import hashlib
import json
import random

VERSION = "three-person-role-binding-v1"
SEED = 20261031
SPLITS = ("train", "dev", "test")
SPLIT_CONFIG = {"train": (range(0, 4), 24), "dev": (range(4, 6), 12), "test": (range(6, 10), 10)}
NAMES = {
    "train": ["Aaron", "Abigail", "Alden", "Amelia", "Arthur", "Audrey", "Benedict", "Bianca", "Caleb", "Camille", "Celia", "Conrad"],
    "dev": ["Delia", "Dominic", "Eleanor", "Esther", "Eugene", "Frances", "Gabriel", "Hazel", "Julian"],
    "test": ["Agnes", "Basil", "Cecilia", "Desmond", "Evelyn", "Florence", "Geoffrey", "Harriet", "Isabel", "Jerome", "Louise", "Vincent"],
}
EVENTS = {
    "train": [
        "missed the morning tram", "lost the parking ticket", "broke the teacup", "spilled ink on a postcard",
        "forgot the lunch voucher", "stained the raincoat", "tore the notebook cover", "damaged the model bridge",
        "scratched the guitar case", "dropped the fruit basket", "cracked the plant tray", "left the shopping trolley behind",
    ],
    "dev": [
        "missed the evening shuttle", "lost the coat check ticket", "broke the sugar bowl", "spilled paint on a folder",
        "forgot the train pass", "stained the seat cushion", "tore the travel brochure", "damaged the toy boat",
    ],
    "test": [
        "missed the village bus", "lost the baggage receipt", "broke the candle holder", "spilled syrup on a placemat",
        "forgot the entry badge", "stained the garden apron", "tore the instruction leaflet", "damaged the scale model",
        "scratched the violin case", "dropped the vegetable basket", "cracked the seed tray", "left the market cart behind",
    ],
}
FAMILY_NAMES = [
    "active_reported_that", "stated_colon", "according_to_after", "account_from_says",
    "wrote_quote_before", "quote_said_after",
    "passive_reported_by_that", "event_then_reporter_clause", "source_header", "quoted_statement_came_from",
]
CONTEXT_SUFFIX = "End of account."
CONTEXT_SEPARATOR = "\n\n"


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _rng(namespace):
    return random.Random(int(hashlib.sha256(f"{SEED}:{namespace}".encode()).hexdigest()[:16], 16))


def _check_split(split):
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS}, got {split!r}")


def build_blocks(split=None):
    if split is not None:
        _check_split(split)
    blocks = []
    for sp in SPLITS if split is None else (split,):
        rng = _rng(sp)
        used = set()
        families, count = SPLIT_CONFIG[sp]
        for family in families:
            for i in range(count):
                while True:
                    names = sorted(rng.sample(NAMES[sp], 3))
                    event = rng.choice(EVENTS[sp])
                    key = (tuple(names), event)
                    if key not in used:
                        used.add(key)
                        break
                permutation = list(range(3))
                rng.shuffle(permutation)
                roster = [names[k] for k in permutation]
                block = {
                    "id": f"role_{sp}_f{family:02d}_b{i:02d}", "split": sp,
                    "family": family, "family_name": FAMILY_NAMES[family],
                    "base_index": i, "names": names, "roster": roster,
                    "roster_permutation_from_sorted_names": permutation,
                    "event": event, "version": VERSION,
                }
                block["content_hash"] = _sha(block)
                blocks.append(block)
    return blocks


def _account(family, reporter, owner, event):
    r = (reporter, "reporter")
    o = (owner, "owner")
    t = lambda text: (text, None)
    return [
        [r, t(" reported that "), o, t(f" {event}.")],
        [r, t(" stated: "), o, t(f" {event}.")],
        [o, t(f" {event}, according to "), r, t(".")],
        [t("The account from "), r, t(" says that "), o, t(f" {event}.")],
        [r, t(' wrote, "'), o, t(f' {event}."')],
        [t('"'), o, t(f' {event}," '), r, t(" said.")],
        [t("It was reported by "), r, t(" that "), o, t(f" {event}.")],
        [o, t(f" {event}; "), r, t(" reported this event.")],
        [t("[Source: "), r, t("]\n"), o, t(f" {event}.")],
        [t('The statement "'), o, t(f' {event}" came from '), r, t(".")],
    ][family]


def _make_context(block, owner_slot, reporter_slot):
    roster = block["roster"]
    # Roster ordering was sampled before enumerating the exhaustive factorial.
    # No identity or gold-role label appears as a numbered tag in the input.
    user = "Context:\nPeople in roster order: "
    roster_spans = []
    for i, name in enumerate(roster):
        if i:
            user += ", "
        start = len(user)
        user += name
        roster_spans.append([start, len(user)])
    user += ".\nAccount:\n"
    role_spans = {}
    for text, role in _account(block["family"], roster[reporter_slot], roster[owner_slot], block["event"]):
        start = len(user)
        user += text
        if role:
            role_spans[role] = [start, len(user)]
    user += "\n" + CONTEXT_SUFFIX
    context_end = len(user)
    prefix = user + CONTEXT_SEPARATOR
    return {
        "id": f"{block['id']}_o{owner_slot}r{reporter_slot}", "block_id": block["id"],
        "split": block["split"], "family": block["family"], "family_name": block["family_name"],
        "base_index": block["base_index"], "roster": list(roster), "names": list(block["names"]),
        "event": block["event"], "owner_slot": owner_slot, "reporter_slot": reporter_slot,
        "owner_name": roster[owner_slot], "reporter_name": roster[reporter_slot],
        "condition": "self" if owner_slot == reporter_slot else "cross",
        "user_prefix": prefix, "user": prefix, "context_text": user[len("Context:\n"):],
        "context_start": len("Context:\n"), "context_end": context_end,
        "context_end_char": context_end, "question_start": len(prefix),
        "context_suffix": CONTEXT_SUFFIX, "context_separator": CONTEXT_SEPARATOR,
        "owner_span": role_spans["owner"], "reporter_span": role_spans["reporter"],
        "owner_spans": [role_spans["owner"]], "reporter_spans": [role_spans["reporter"]],
        "roster_spans": roster_spans, "label_definition": "Zero-based position in this context's randomized roster, not a global name class",
    }


def build_contexts(blocks=None, split=None):
    if blocks is not None and split is not None:
        raise ValueError("Supply blocks or split, not both")
    blocks = build_blocks(split) if blocks is None else list(blocks)
    return [_make_context(block, o, r) for block in blocks for o in range(3) for r in range(3)]


def make_question(context, role, order=0):
    role = {"experiencer": "owner", "source": "reporter"}.get(role, role)
    if role not in ("owner", "reporter"):
        raise ValueError("role must be owner or reporter")
    if order not in (0, 1, 2):
        raise ValueError("order must be a cyclic rotation 0, 1 or 2")
    option_slots = [(order + i) % 3 for i in range(3)]
    options = [context["roster"][slot] for slot in option_slots]
    gold_slot = context[role + "_slot"]
    correct_letter = "ABC"[option_slots.index(gold_slot)]
    question = "Who experienced the event described above?" if role == "owner" else "Who reported the event described above?"
    user = context["user_prefix"] + question + "\n\n" + "\n".join(f"{letter}. {name}" for letter, name in zip("ABC", options)) + "\n\nAnswer only A, B, or C."
    return {
        **context, "id": f"{context['id']}_{role}_a{order}", "context_id": context["id"],
        "user": user, "role": role, "domain": role + "_query", "question_role": role,
        "question": question, "order": order, "option_slots": option_slots,
        "options": options, "correct_slot": gold_slot, "gold_role_slot": gold_slot,
        "correct_letter": correct_letter, "correct_name": context["roster"][gold_slot],
    }


def build_rows(split, orders=None):
    _check_split(split)
    orders = (0, 1, 2) if orders is None and split == "test" else (0,) if orders is None else tuple(orders)
    if not orders or len(set(orders)) != len(orders) or any(o not in (0, 1, 2) for o in orders):
        raise ValueError("orders must contain unique cyclic orders from 0,1,2")
    return [make_question(c, role, order) for c in build_contexts(split=split)
            for role in ("owner", "reporter") for order in orders]


def build_pairs(contexts, variable=None):
    """Directed source(donor)->target(recipient) context counterfactuals.

    Changing one role preserves the other role, event, roster and all other
    bytes. There are 18 directed pairs per role per base (both directions).
    A single changed role name changes token identity/count statistics; no
    bag-of-words invariance is claimed.
    """
    variable = {"experiencer": "owner", "source": "reporter"}.get(variable, variable)
    if variable not in (None, "owner", "reporter"):
        raise ValueError("variable must be owner, reporter or None")
    by_base = defaultdict(dict)
    for context in contexts:
        key = (context["owner_slot"], context["reporter_slot"])
        assert key not in by_base[context["block_id"]], "Duplicate context factorial cell"
        by_base[context["block_id"]][key] = context
    pairs = []
    for block_id in sorted(by_base):
        grid = by_base[block_id]
        if set(grid) != {(o, r) for o in range(3) for r in range(3)}:
            raise ValueError(f"Incomplete 3x3 context grid: {block_id}")
        for role in ("owner", "reporter") if variable is None else (variable,):
            other = "reporter" if role == "owner" else "owner"
            for source_key in sorted(grid):
                source = grid[source_key]
                for new_slot in range(3):
                    if new_slot == source[role + "_slot"]:
                        continue
                    target_key = (new_slot, source["reporter_slot"]) if role == "owner" else (source["owner_slot"], new_slot)
                    target = grid[target_key]
                    pairs.append({
                        "id": f"{block_id}_{role}_{source[role+'_slot']}to{new_slot}_fixed{other}{source[other+'_slot']}",
                        "block_id": block_id, "split": source["split"], "family": source["family"],
                        "variable": role, "source_id": source["id"], "target_id": target["id"],
                        "source_context_id": source["id"], "target_context_id": target["id"],
                        "source_role_slot": source[role + "_slot"], "target_role_slot": new_slot,
                        "preserved_role": other, "preserved_role_slot": source[other + "_slot"],
                        "direction": "Patch donor source state into recipient target state; expected changed-role answer, if transferred, is source_role_slot",
                    })
    return pairs


def self_check():
    expected_blocks = {"train": 96, "dev": 24, "test": 40}
    expected_rows = {"train": 1728, "dev": 432, "test": 2160}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i+1:]:
            assert not set(NAMES[left]) & set(NAMES[right])
            assert not set(EVENTS[left]) & set(EVENTS[right])
            assert not set(SPLIT_CONFIG[left][0]) & set(SPLIT_CONFIG[right][0])
    ids = set()
    report = {}
    for split in SPLITS:
        blocks = build_blocks(split)
        assert len(blocks) == expected_blocks[split]
        assert len({(tuple(sorted(b['roster'])), b['event']) for b in blocks}) == len(blocks)
        contexts = build_contexts(blocks)
        assert len(contexts) == 9 * len(blocks)
        ci = {c["id"]: c for c in contexts}
        by_base = defaultdict(list)
        for c in contexts:
            assert c["id"] not in ids
            ids.add(c["id"])
            by_base[c["block_id"]].append(c)
            assert c["user_prefix"][:c["context_end"]].endswith(CONTEXT_SUFFIX)
            assert c["user_prefix"][c["context_end"]:] == CONTEXT_SEPARATOR
            assert c["question_start"] == c["context_end"] + 2
            assert c["user_prefix"][c["context_start"]:c["context_end"]] == c["context_text"]
            for role in ("owner", "reporter"):
                a,b = c[role + "_span"]
                assert c["user_prefix"][a:b] == c[role + "_name"] == c["roster"][c[role + "_slot"]]
            for slot,(a,b) in enumerate(c["roster_spans"]):
                assert c["user_prefix"][a:b] == c["roster"][slot]
            assert c["owner_span"] != c["reporter_span"]
            json.dumps(c)
        for group in by_base.values():
            assert Counter((c['owner_slot'],c['reporter_slot']) for c in group) == {(o,r):1 for o in range(3) for r in range(3)}
            assert Counter(c['owner_slot'] for c in group) == {0:3,1:3,2:3}
            assert Counter(c['reporter_slot'] for c in group) == {0:3,1:3,2:3}
            assert len({tuple(c['roster']) for c in group}) == 1
            assert len({c['event'] for c in group}) == 1
        pairs = build_pairs(contexts)
        assert len(pairs) == len(blocks) * 36
        directed = {(p['source_id'],p['target_id'],p['variable']) for p in pairs}
        assert len(directed) == len(pairs)
        for pair in pairs:
            source, target = ci[pair['source_id']], ci[pair['target_id']]
            assert (pair['target_id'],pair['source_id'],pair['variable']) in directed
            assert source['roster'] == target['roster'] and source['event'] == target['event']
            changed = pair['variable'];other = pair['preserved_role']
            assert source[changed+'_slot'] != target[changed+'_slot']
            assert source[other+'_slot'] == target[other+'_slot']
            a,b = source[changed+'_span'];x,y = target[changed+'_span']
            assert source['user_prefix'][:a]+'<ROLE_NAME>'+source['user_prefix'][b:] == target['user_prefix'][:x]+'<ROLE_NAME>'+target['user_prefix'][y:]
        rows = build_rows(split)
        assert len(rows) == expected_rows[split]
        label_counts = Counter()
        for row in rows:
            assert row['id'] not in ids
            ids.add(row['id'])
            assert row['user'].startswith(row['user_prefix'])
            assert row['user'][:row['question_start']] == ci[row['context_id']]['user_prefix']
            assert row['correct_slot'] == row[row['role']+'_slot']
            correct_index = 'ABC'.index(row['correct_letter'])
            assert row['option_slots'][correct_index] == row['correct_slot']
            assert row['options'][correct_index] == row['correct_name']
            label_counts[(row['block_id'],row['role'],row['order'],row['correct_letter'])] += 1
            json.dumps(row)
        assert set(label_counts.values()) == {3}
        # Explicitly audit all three cyclic orders even when train/dev emit 0.
        for c in contexts:
            for role in ('owner','reporter'):
                rr = [make_question(c,role,order) for order in range(3)]
                assert {r['correct_letter'] for r in rr} == {'A','B','C'}
                assert len({r['user_prefix'] for r in rr}) == 1
                assert len({r['correct_slot'] for r in rr}) == 1
        report[split] = {'blocks':len(blocks),'contexts':len(contexts),'rows':len(rows),'directed_pairs':len(pairs),
                         'blocks_sha256':_sha(blocks),'contexts_sha256':_sha(contexts),'rows_sha256':_sha(rows),'pairs_sha256':_sha(pairs),
                         'roster_permutation_counts':{str(key):value for key,value in sorted(Counter(tuple(b['roster_permutation_from_sorted_names']) for b in blocks).items())}}
    return {'status':'PASS','version':VERSION,'splits':report,
        'context_suffix':CONTEXT_SUFFIX,'fixed_separator_after_context':repr(CONTEXT_SEPARATOR),
        'labels':'owner_slot/reporter_slot are independent exhaustive roster-slot labels, not name classes',
        'limitations':['Single changed role occurrence changes name-frequency statistics; not a word-bag-preserving intervention.',
                       'Distinct fixed grammar templates and split-disjoint whole names/events do not establish natural-dialogue generalization.',
                       'Context-end token identity/alignment must be checked with the actual model tokenizer.',
                       'Three-person, one-event literal attribution; no empathy or mental-state claim.']}


if __name__ == '__main__':
    print(json.dumps(self_check(), indent=2, ensure_ascii=False))
