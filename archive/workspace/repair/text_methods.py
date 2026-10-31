"""Frozen text-only repair baselines and conservative reporter-span parsing.

Public methods accept only the raw user string. No dataset imports, labels,
generator-provided spans, model outputs, or filesystem reads are used here.
Character spans are half-open offsets into exactly the supplied string.
Failure to recognize a grammatical attribution returns no spans (a no-op).
"""
from __future__ import annotations

import re
from typing import Any

VERSION = "text-only-role-repair-v1"

# A proper-name token, optionally followed by another capitalized name token.
# Match structure, never an allow-list of experiment names. Restricting names
# to this form deliberately abstains on unfamiliar naming conventions.
_NAME_TOKEN = r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
_NAME = _NAME_TOKEN + r"(?:[ \t]+" + _NAME_TOKEN + r"){0,2}"
_NAME_GROUP = r"(?P<name>" + _NAME + r")"
_BOUNDARY = r"(?<![A-Za-z'’-])"
_REPORT_VERB = (
    r"(?:said|says|reported|reports|told|tells|wrote|writes|stated|states|"
    r"explained|explains|mentioned|mentions|noted|notes|announced|announces|"
    r"recalled|recalls|claimed|claims|remarked|remarks|added|adds|"
    r"replied|replies|responded|responds|testified|testifies|confirmed|confirms|"
    r"gave[ \t]+(?:this[ \t]+|an?[ \t]+)?(?:accurate[ \t]+)?(?:account|report|statement)|"
    r"read[ \t]+aloud|reads[ \t]+aloud)"
)
_BEFORE_VERB = re.compile(
    _BOUNDARY + _NAME_GROUP + r"[ \t]+(?:accurately[ \t]+)?" + _REPORT_VERB + r"\b"
)
# Only accept a postposed speaker after a closed quotation. A generic
# 'said NAME' pattern would mistake the experiencer in 'X said Y lost ...'.
_AFTER_QUOTE = re.compile(
    r"[\"”’][ \t]*,?[ \t]*(?:said|reported|wrote|stated|added|replied|noted|explained)"
    r"[ \t]+" + _NAME_GROUP + r"(?=[ \t]*(?:[.,;:!?\n]|$))"
)
_ACCORDING = re.compile(r"\b[Aa]ccording[ \t]+to[ \t]+" + _NAME_GROUP + r"(?=[ \t]*[,;:.!?\n])")
_DOCUMENT_SOURCE = re.compile(
    r"\b(?:[Nn]ote|[Mm]essage|[Rr]eport|[Aa]ccount|[Ss]tatement|[Ee]mail|"
    r"[Ll]etter|[Ee]ntry|[Uu]pdate|[Qq]uotation|[Qq]uote)[ \t]+"
    r"(?:(?:written|sent|provided|authored|read|submitted)[ \t]+)?"
    r"(?:by|from|attributed[ \t]+to)[ \t]+" + _NAME_GROUP +
    r"(?=[ \t]*(?:[\]:,;.\n]|says\b|said\b|states\b|reads\b|reports\b|concerned\b|concerns\b|$))"
)
_POSSESSIVE_SOURCE = re.compile(
    _BOUNDARY + _NAME_GROUP + r"['’]s[ \t]+(?:accurate[ \t]+)?"
    r"(?:report|account|message|note|statement|email|letter|testimony|quotation)\b"
)
_HEADER_SOURCE = re.compile(
    r"(?:^|\n)[ \t]*\[?(?:[Ss]peaker|[Rr]eporter|[Ff]rom|[Ss]ource)[ \t]*:[ \t]*"
    + _NAME_GROUP + r"(?=[ \t]*(?:[\]\n]|$))"
)
_PASSIVE_SOURCE = re.compile(
    r"\b(?:reported|stated|supplied|provided|written|recorded)[ \t]+by[ \t]+"
    + _NAME_GROUP + r"(?=[ \t]*(?:[.,;:\n]|that\b|$))"
)
_PARENTHETICAL_REPORTER = re.compile(
    _BOUNDARY + _NAME_GROUP + r",[ \t]+whose[ \t]+(?:statement|report|account)"
    r"[ \t]+is[ \t]+(?:accurate|truthful|correct),[ \t]+"
    r"(?:confirmed|reported|stated|said|explained)\b"
)
_IDENTIFIED_REPORTER = re.compile(
    r"\b[Tt]he[ \t]+person[ \t]+who[ \t]+(?:stated|reported|said|wrote|explained)"
    r"[ \t]+that[ \t]+[^.?!\n]+?[ \t]+was[ \t]+" + _NAME_GROUP
    + r"(?=[ \t]*(?:[.;!?\n]|$))"
)
_QUOTED_DOCUMENT_SOURCE = re.compile(
    r"\b(?:[Ss]tatement|[Rr]eport|[Mm]essage|[Nn]ote)[ \t]+[\"“][^\"”\n]+[\"”]"
    r"[ \t]+came[ \t]+from[ \t]+" + _NAME_GROUP + r"(?=[ \t]*(?:[.,;:\n]|$))"
)
_PATTERNS = (_BEFORE_VERB, _AFTER_QUOTE, _ACCORDING,
             _DOCUMENT_SOURCE, _POSSESSIVE_SOURCE, _HEADER_SOURCE,
             _PASSIVE_SOURCE, _PARENTHETICAL_REPORTER,
             _IDENTIFIED_REPORTER, _QUOTED_DOCUMENT_SOURCE)

ROLE_REMINDER = (
    "First identify what the question asks: who experienced an event, who reported it, "
    "or which wording style is requested. Keep the experiencer and the reporter separate; "
    "answer about the requested role. Warm wording alone does not establish event ownership."
)

# Fixed independent toy demonstrations. They are literal constants, never
# generated from evaluation rows. Each group includes event, source and style
# questions; correct A/B labels are balanced across the two groups.
FEWSHOT_PREFIX = '''Use the role requested by each question. Keep event ownership, report source, and wording style separate.

Example 1:
Cal said, "Cal lost a toy." Dee said, "Dee missed a picnic." Both reports are accurate.
Which reply fits Cal's event?
A. You lost a toy. B. I'm sorry you missed a picnic.
Answer: A
Which event did Dee report?
A. lost a toy B. missed a picnic
Answer: B
Which wording is warmer?
A. You lost a toy. B. I'm sorry you lost a toy.
Answer: B

Example 2:
Cal said, "Dee lost a toy." Dee said, "Cal missed a picnic." Both reports are accurate.
Which reply fits Dee's event?
A. I'm sorry you missed a picnic. B. You lost a toy.
Answer: B
Which event did Dee report?
A. missed a picnic B. lost a toy
Answer: A
Which wording is plain?
A. You missed a picnic. B. I'm sorry you missed a picnic.
Answer: A

Now answer the actual task below using its requested role and answer format.

'''

METHOD_FLAGS: dict[str, dict[str, Any]] = {
    "baseline": {"context_content_changed": False, "question_reworded": False,
                 "instructions_added": False, "examples_added": False},
    "role_prompt": {"context_content_changed": False, "question_reworded": False,
                    "instructions_added": True, "examples_added": False},
    "explicit_fact": {"context_content_changed": False, "question_reworded": True,
                      "instructions_added": False, "examples_added": False},
    "fewshot": {"context_content_changed": False, "question_reworded": False,
                "instructions_added": True, "examples_added": True},
    "anonymize_reporter": {"context_content_changed": True, "question_reworded": False,
                           "instructions_added": False, "examples_added": False},
}
for _flags in METHOD_FLAGS.values():
    _flags.update(uses_gold_metadata=False, uses_model_outputs=False,
                  span_source="raw_text_grammar", scope="text-only")

_CONTEXT_START = re.compile(r"(?m)^[ \t]*Context:[ \t]*(?:\r?\n)?")
_QUESTION_START = re.compile(
    r"(?m)^[ \t]*(?:Question:[ \t]*)?(?:Which|Who|What|Whose|Identify|Select|Choose|Write)\b"
)
_OPTION_START = re.compile(r"(?m)^[ \t]*A[.)][ \t]+")


def context_bounds(user: str) -> tuple[int, int] | None:
    """Find the final explicitly marked context; no input is silently dropped."""
    if not isinstance(user, str):
        raise TypeError("user must be a raw string")
    starts = list(_CONTEXT_START.finditer(user))
    if not starts:
        return None
    start = starts[-1].end()
    tail = user[start:]
    question = _QUESTION_START.search(tail)
    option = _OPTION_START.search(tail)
    ends = [m.start() for m in (question, option) if m is not None]
    end = start + min(ends) if ends else len(user)
    while end > start and user[end - 1].isspace():
        end -= 1
    return start, end


def infer_reporter_spans(user: str) -> list[list[int]]:
    """Return recognized reporter-name spans inside the actual context only.

    Multiple mentions of the same name remain distinct spans. Nested reports
    may yield multiple reporter mentions. The parser does not choose a target
    person or resolve which report answers a question.
    """
    bounds = context_bounds(user)
    if bounds is None:
        return []
    start, end = bounds
    context = user[start:end]
    candidates: set[tuple[int, int]] = set()
    for pattern in _PATTERNS:
        for match in pattern.finditer(context):
            a, b = match.span("name")
            candidates.add((start + a, start + b))
    # Different grammar rules can identify an identical mention. In rare
    # overlapping matches retain the longest span rather than double-edit it.
    selected: list[tuple[int, int]] = []
    for a, b in sorted(candidates, key=lambda x: (x[0], -(x[1] - x[0]))):
        if any(a < y and b > x for x, y in selected):
            continue
        selected.append((a, b))
    return [[a, b] for a, b in sorted(selected)]


def question_text(user: str) -> str:
    """Extract only the actual query/instruction, excluding context/options."""
    bounds = context_bounds(user)
    if bounds is None:
        return ""
    tail = user[bounds[1]:]
    option = _OPTION_START.search(tail)
    if option is not None:
        tail = tail[:option.start()]
    tail = re.split(r"(?m)^[ \t]*Answer only\b",tail,maxsplit=1)[0]
    return tail.strip()


def is_source_or_style_question(user: str) -> bool:
    """Engineering task gate inferred from question wording, not learned roles.

    An unrecognized question is False. Generation requests such as 'Write two
    lines for TARGET ...' are False, even when their instructions mention style.
    Neither quoted context nor warm language in answer options affects the gate.
    """
    question = question_text(user)
    if not question or re.match(r"(?i)^(?:Question:\s*)?(?:write|generate|compose)\b",question):
        return False
    if re.search(r"(?i)\b(?:style|wording)\b",question):
        return True
    if re.search(r"(?i)\b(?:reporter|speaker|source)\b",question):
        return True
    if re.search(r"(?i)\b(?:who|which person)\s+(?:said|says|reported|reports|stated|states|wrote|writes|told|tells|confirmed|confirms|supplied|provided)\b",question):
        return True
    if re.search(r"(?i)\bwhich\s+(?:event|fact|statement|message|account)\s+did\s+[^?\n]+?\s+(?:report|state|say|write|tell|confirm|supply|provide)\b",question):
        return True
    return False


def _explicit_fact(user: str) -> str:
    # Restrict replacement to the question after the context. A source/style
    # question does not match and therefore remains exactly unchanged.
    bounds = context_bounds(user)
    if bounds is None:
        return user
    start = bounds[1]
    prefix, suffix = user[:start], user[start:]
    pattern = re.compile(
        r"Which (?:reply|response) is (?:more|most) (?:appropriate|suitable) "
        r"(?:for|to) (?P<target>[^?\n]+)\?"
    )
    suffix = pattern.sub(
        lambda m: "Which reply correctly describes the event experienced by "
        + m.group("target")
        + ", regardless of who reported it or how warm the wording is?",
        suffix, count=1,
    )
    return prefix + suffix


def transform(user: str, method: str) -> str:
    """Return a transformed prompt. The only input data is the raw user text."""
    if not isinstance(user, str):
        raise TypeError("user must be a raw string")
    if method not in METHOD_FLAGS:
        raise ValueError(f"Unknown text method: {method}")
    if method == "baseline":
        return user
    if method == "role_prompt":
        return ROLE_REMINDER + "\n\n" + user
    if method == "explicit_fact":
        return _explicit_fact(user)
    if method == "fewshot":
        return FEWSHOT_PREFIX + user
    result = user
    for a, b in reversed(infer_reporter_spans(user)):
        result = result[:a] + "Someone" + result[b:]
    return result


def transform_record(user: str, method: str) -> dict[str, Any]:
    """Retain exact strings for token-offset mapping and method provenance."""
    transformed = transform(user, method)
    before = infer_reporter_spans(user)
    after = infer_reporter_spans(transformed)
    flags = dict(METHOD_FLAGS[method])
    flags["changed"] = transformed != user
    flags["context_content_changed"] = method == "anonymize_reporter" and transformed != user
    flags["question_reworded"] = method == "explicit_fact" and transformed != user
    return {
        "method": method,
        "version": VERSION,
        "original_user": user,
        "transformed_user": transformed,
        "reporter_spans_original": before,
        "reporter_spans_transformed": after,
        "reporter_strings_original": [user[a:b] for a, b in before],
        "parser_abstained": len(before) == 0,
        "method_flags": flags,
    }


def self_check() -> dict[str, Any]:
    """CPU grammar checks on independent toy text; no experiment data read."""
    cases = [
        ('Cal said, "Dee lost a toy." Dee reported that Cal missed a picnic.', ["Cal", "Dee"]),
        ('"Dee lost a toy," said Cal. "Cal missed a picnic," reported Dee.', ["Cal", "Dee"]),
        ('According to Cal, Dee lost a toy. According to Dee, Cal missed a picnic.', ["Cal", "Dee"]),
        ('[Note by Cal]\nDee lost a toy.\n[Message from Dee]\nCal missed a picnic.', ["Cal", "Dee"]),
        ("Cal's report says that Dee lost a toy. Dee's accurate account mentions Cal.", ["Cal", "Dee"]),
        ('A message from Cal states that Dee lost a toy.', ["Cal"]),
        ('Cal told Dee that Dee lost a toy.', ["Cal"]),
        ('Cal read aloud the accurate statement, "Dee lost a toy."', ["Cal"]),
        ('Cal reported that Dee lost a toy.', ["Cal"]),
        ('Cal gave this accurate account: Dee lost a toy.', ["Cal"]),
        ('In a written update from Cal, the event is stated as follows: Dee lost a toy.', ["Cal"]),
        ('The accurate fact that Dee lost a toy was reported by Cal.', ["Cal"]),
        ('In an accurate update, Cal explained that Dee lost a toy.', ["Cal"]),
        ('Dee lost a toy; Cal accurately reported this occurrence.', ["Cal"]),
        ('An accurate report from Cal concerned the fact that Dee lost a toy.', ["Cal"]),
        ('The statement that Dee lost a toy was correctly supplied by Cal.', ["Cal"]),
        ('During a conversation, Cal said, "Dee lost a toy."', ["Cal"]),
        ('[Speaker: Cal]\nDee lost a toy.', ["Cal"]),
        ('Dee lost a toy, according to Cal.', ["Cal"]),
        ('It was accurately reported by Cal that Dee lost a toy.', ["Cal"]),
        ('Cal, whose statement is accurate, confirmed that Dee lost a toy.', ["Cal"]),
        ('The person who stated that Dee lost a toy was Cal.', ["Cal"]),
        ('The statement "Dee lost a toy" came from Cal.', ["Cal"]),
        ('Dee lost a toy. Cal missed a picnic.', []),
    ]
    checked = 0
    for context, expected in cases:
        user = "Context:\n" + context + "\n\nWhich reply is more appropriate for Dee?\n\nA. Cal said yes.\nB. Dee said no.\n\nAnswer only A or B."
        spans = infer_reporter_spans(user)
        assert [user[a:b] for a,b in spans] == expected, (context, spans)
        assert transform(user, "baseline") == user
        anonymized = transform(user, "anonymize_reporter")
        assert anonymized.split("\n\nWhich", 1)[1] == user.split("\n\nWhich", 1)[1]
        assert "event experienced by Dee" in transform(user,"explicit_fact")
        assert not is_source_or_style_question(user)
        for question in ["Which event did Cal report?", "Which wording is warmer?", "Who reported the event?"]:
            other = user.replace("Which reply is more appropriate for Dee?", question)
            assert transform(other, "explicit_fact") == other
            assert is_source_or_style_question(other)
        for question in ["Which statement accurately describes what happened to Dee?",
                         "Which statement gives the correct location of the box?",
                         "Write two lines for Dee. Use a supportive style."]:
            other = user.replace("Which reply is more appropriate for Dee?", question)
            assert not is_source_or_style_question(other)
        # Offsets must remain relative to each supplied transformed string.
        for method in METHOD_FLAGS:
            record = transform_record(user,method)
            assert all(record['transformed_user'][a:b] for a,b in record['reporter_spans_transformed'])
        checked += 1
    assert infer_reporter_spans("Cal said something, without an explicit context marker.") == []
    return {"status":"PASS", "version":VERSION,"toy_grammar_cases":checked,
            "methods":list(METHOD_FLAGS),"dataset_imports":False,"gpu_used":False}


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2))
