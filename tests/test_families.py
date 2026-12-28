import json
from collections import defaultdict

import pytest

from lcm.evaluation.meaning import parse_meaning
from lcm.evaluation.records import load_cases, model_input
from lcm.generators.families import Event, Family, Person, Variant, Verb, render, variants, write

NILA = Person("Nila", "she")
ROSA = Person("Rosa", "she")
TOM = Person("Tom", "he")
IVO = Person("Ivo", "he")
DEMA = Person("Dema", "she")
FOLD = Verb("fold", "folded", "folding")
RING = Verb("ring", "rang", "ringing")
MEET = Verb("meet", "met", "meeting")
SEND = Verb("send", "sent", "sending")
LEAVE = Verb("leave", "left", "leaving")

EARLY = Family("f-early", Event(NILA, FOLD, "cloth", 540), Event(NILA, RING, "bell", 660))
LATE = Family("f-late", Event(NILA, FOLD, "cloth", 660), Event(NILA, RING, "bell", 540))
TWO_ACTORS = Family("f-two", Event(IVO, SEND, "letter", 540), Event(DEMA, LEAVE, "Varn", 660))


def case(family, *args, **kwargs):
    return render(family, Variant(*args, **kwargs)).case


@pytest.mark.parametrize(
    ("variant", "passage", "question", "answer"),
    [
        (
            Variant("exact", "exact"),
            "On Monday, Nila folded the cloth at 9 a.m. Nila rang the bell at 11 a.m. that day.",
            "Did Nila fold the cloth before ringing the bell?",
            "YES",
        ),
        (
            Variant("morning", "morning", pronoun=True),
            "On Monday, Nila folded the cloth in the morning. She rang the bell that same morning.",
            "Did Nila fold the cloth before she rang the bell?",
            "UNKNOWN",
        ),
        (
            Variant("exact", "unstated", pronoun=True),
            "On Monday, Nila folded the cloth at 9 a.m. She also rang the bell.",
            "Did Nila fold the cloth before she rang the bell?",
            "UNKNOWN",
        ),
        (
            Variant("exact", "exact", second_mentioned_first=True, wording="prior to"),
            "On Monday, Nila rang the bell at 11 a.m. Nila folded the cloth at 9 a.m. that day.",
            "Did Nila fold the cloth prior to ringing the bell?",
            "YES",
        ),
        (
            Variant("unstated", "exact"),
            "On Monday, Nila folded the cloth. Nila rang the bell at 11 a.m. that day.",
            "Did Nila fold the cloth before ringing the bell?",
            "UNKNOWN",
        ),
    ],
)
def test_rendering_and_answers(variant, passage, question, answer):
    rendered = render(EARLY, variant).case
    assert (rendered.passage, rendered.question, rendered.answer) == (passage, question, answer)
    assert rendered.meaning == "CHECK_ORDER | Nila | fold | cloth | Nila | ring | bell | BEFORE"


def test_periods_decide_only_when_they_differ():
    afternoon = Family("f-pm", Event(NILA, FOLD, "cloth", 540), Event(NILA, RING, "bell", 780))
    rendered = case(afternoon, "morning", "afternoon", pronoun=True)
    assert rendered.passage == "On Monday, Nila folded the cloth in the morning. She rang the bell that afternoon."
    assert rendered.answer == "YES"
    assert case(LATE, "morning", "morning").answer == "UNKNOWN"


def test_after_wording_keeps_the_meaning_and_the_answer():
    after = case(EARLY, "exact", "exact", wording="after")
    assert after.question == "Did Nila ring the bell after folding the cloth?"
    assert after.meaning == "CHECK_ORDER | Nila | ring | bell | Nila | fold | cloth | AFTER"
    before = case(EARLY, "exact", "exact")
    assert parse_meaning(after.meaning) == parse_meaning(before.meaning)
    assert after.answer == before.answer == "YES"


def test_two_actors():
    rendered = case(TWO_ACTORS, "exact", "exact")
    assert rendered.passage == "On Monday, Ivo sent the letter at 9 a.m. Dema left Varn at 11 a.m. that day."
    assert rendered.question == "Did Ivo send the letter before Dema left Varn?"
    assert case(TWO_ACTORS, "exact", "exact", wording="after").question == "Did Dema leave Varn after Ivo sent the letter?"


def test_opposite_hidden_orders_with_the_same_text_get_the_same_answer():
    answers = defaultdict(set)
    sources = defaultdict(set)
    for family in (EARLY, LATE):
        for variant in variants():
            try:
                rendered = render(family, variant).case
            except ValueError:
                continue
            text = rendered.passage, rendered.question
            answers[text].add(rendered.answer)
            sources[text].add(family.id)
            first, second = family.first.minute, family.second.minute
            assert rendered.answer != "YES" or first < second
            assert rendered.answer != "NO" or second < first
    assert all(len(found) == 1 for found in answers.values())
    shared = [text for text, families in sources.items() if len(families) == 2]
    assert shared and all(answers[text] == {"UNKNOWN"} for text in shared)
    assert any("that same morning" in passage for passage, _ in shared)


def test_clarify_takes_precedence():
    met_rosa = Family("f-meet", Event(NILA, MEET, ROSA, 540), Event(NILA, RING, "bell", 660))
    ambiguous = case(met_rosa, "exact", "exact", pronoun=True)
    assert ambiguous.passage == "On Monday, Nila met Rosa at 9 a.m. She rang the bell at 11 a.m. that day."
    assert ambiguous.question == "Did Nila meet Rosa before she rang the bell?"
    assert (ambiguous.answer, ambiguous.meaning, ambiguous.skill) == ("CLARIFY", None, "ambiguity")
    assert case(met_rosa, "unstated", "unstated", pronoun=True).answer == "CLARIFY"
    assert case(met_rosa, "exact", "exact").answer == "YES"
    met_tom = Family("f-tom", Event(NILA, MEET, TOM, 540), Event(NILA, RING, "bell", 660))
    assert case(met_tom, "exact", "exact", pronoun=True).answer == "YES"


@pytest.mark.parametrize(
    ("family", "variant"),
    [
        (EARLY, Variant("afternoon", "exact")),
        (TWO_ACTORS, Variant("exact", "exact", wording="prior to")),
        (TWO_ACTORS, Variant("exact", "exact", pronoun=True)),
        (EARLY, Variant("exact", "exact", pronoun=True, wording="prior to")),
        (Family("f-tie", EARLY.first, EARLY.first._replace(verb=RING, object="bell")), Variant("exact", "exact")),
    ],
)
def test_unsupported_variants_are_rejected(family, variant):
    with pytest.raises(ValueError):
        render(family, variant)


def test_hidden_data_stays_in_the_manifest(tmp_path):
    rendered = [render(EARLY, Variant("exact", "exact")), render(LATE, Variant("morning", "morning"))]
    cases_path, manifest_path = tmp_path / "cases.jsonl", tmp_path / "manifest.jsonl"
    write(rendered, cases_path, manifest_path)

    for line in cases_path.read_text().splitlines():
        assert set(json.loads(line)) == {"id", "skill", "passage", "question", "meaning", "answer"}
        assert "f-early" not in line and "f-late" not in line
    loaded = load_cases(cases_path)
    assert model_input(loaded[0], "ANSWER") == f"<ANSWER> <CONTEXT> {loaded[0].passage} <QUESTION> {loaded[0].question}"

    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    assert [(m["case_id"], m["family_id"], m["hidden_minutes"]) for m in manifest] == [
        (loaded[0].id, "f-early", [540, 660]),
        (loaded[1].id, "f-late", [660, 540]),
    ]


def test_case_ids_are_opaque_and_stable():
    ids = {render(EARLY, v).case.id for v in (Variant("exact", "exact"), Variant("morning", "morning"))}
    assert len(ids) == 2 and all("early" not in i for i in ids)
    assert render(EARLY, Variant("exact", "exact")).case.id == render(EARLY, Variant("exact", "exact")).case.id


@pytest.mark.parametrize(
    ("variant", "passage", "answer"),
    [
        (
            Variant("exact", "later", pronoun=True),
            "On Monday, Nila folded the cloth at 9 a.m. Later that day, she rang the bell.",
            "YES",
        ),
        (
            Variant("earlier", "unstated", second_mentioned_first=True),
            "On Monday, Nila rang the bell. Earlier that day, Nila folded the cloth.",
            "YES",
        ),
    ],
)
def test_connectives_decide_the_order(variant, passage, answer):
    rendered = render(EARLY, variant).case
    assert (rendered.passage, rendered.answer) == (passage, answer)
    late = render(LATE, variant._replace(first_timing="unstated", second_timing="earlier", second_mentioned_first=False))
    assert late.case.answer == "NO"


@pytest.mark.parametrize(
    "variant",
    [Variant("later", "exact"), Variant("exact", "earlier"), Variant("exact", "later", second_mentioned_first=True)],
)
def test_connectives_are_rejected_when_they_would_misstate_the_order(variant):
    with pytest.raises(ValueError):
        render(EARLY, variant)
