from collections import Counter
from pathlib import Path

import pytest

from lcm.datasets.splits import (
    Reserved,
    SplitError,
    assert_clean,
    assign_splits,
    audit,
    protected_names,
    shuffled,
    split_plan,
)
from lcm.evaluation.records import load_cases
from lcm.generators.families import Event, Family, Person, Variant, Verb, render

ROOT = Path(__file__).parents[1]
PROTECTED = load_cases(ROOT / "benchmarks" / "m1" / "cases.jsonl") + load_cases(ROOT / "M2-Development-Controls.jsonl")

PACK = Verb("pack", "packed", "packing")
PAINT = Verb("paint", "painted", "painting")
NAMES = ["Abel", "Bruna", "Caio", "Dalia", "Enzo", "Fabi", "Gael", "Hilda", "Ivan", "Jana"]
FAMILIES = {
    f"f{i:02}": Family(
        f"f{i:02}",
        Event(Person(name, "he" if i % 2 else "she"), PACK, "crate", 540),
        Event(Person(name, "he" if i % 2 else "she"), PAINT, "fence", 660),
    )
    for i, name in enumerate(NAMES)
}
VARIANTS = [Variant("exact", "exact"), Variant("morning", "morning"), Variant("exact", "exact", wording="after")]


def build(assignment, families=FAMILIES, variants=VARIANTS):
    splits, owners = {}, {}
    for family_id, split in sorted(assignment.items()):
        for variant in variants:
            rendered = render(families[family_id], variant)
            splits.setdefault(split, []).append(rendered.case)
            owners[rendered.case.id] = rendered.manifest["family_id"]
    return splits, owners


def test_assignment_is_reproducible_and_complete():
    ids = [f"f{i:03}" for i in range(100)]
    first = assign_splits(ids, seed=7, fractions={"train": 0.8, "dev": 0.2})
    assert first == assign_splits(reversed(ids), seed=7, fractions={"train": 0.8, "dev": 0.2})
    assert first != assign_splits(ids, seed=8, fractions={"train": 0.8, "dev": 0.2})
    assert sorted(first) == ids
    assert Counter(first.values()) == {"train": 80, "dev": 20}
    plan = split_plan(ids, seed=7, fractions={"train": 0.8, "dev": 0.2})
    assert (plan["seed"], plan["families"]) == (7, first)


def test_fractions_must_add_up():
    with pytest.raises(ValueError):
        assign_splits(["a"], seed=0, fractions={"train": 0.8, "dev": 0.1})


def test_shuffle_ignores_input_order():
    items = [f"c{i}" for i in range(20)]
    assert shuffled(items, 3, str) == shuffled(reversed(items), 3, str) != sorted(items)


def test_generated_splits_are_clean():
    assignment = assign_splits(FAMILIES, seed=1, fractions={"train": 0.6, "dev": 0.2, "test": 0.2})
    report = audit(*build(assignment), protected=PROTECTED, reserved=Reserved(frozenset({"Zora"}), frozenset({"prior to"})))
    assert report["forbidden"] == []
    assert report["cases"] == {"dev": 6, "test": 6, "train": 18}
    assert report["families"] == {"dev": 2, "test": 2, "train": 6}
    assert report["shared_families"] == 0
    assert_clean(report)


def test_family_in_two_splits_is_forbidden():
    splits, owners = build({"f00": "train", "f01": "dev"})
    splits["dev"].append(splits["train"][0])
    report = audit(splits, owners)
    assert report["shared_families"] == 1
    assert "family f00 in dev, train" in report["forbidden"]
    with pytest.raises(SplitError, match="f00"):
        assert_clean(report)


def test_paraphrase_is_caught_when_its_family_id_changes():
    renamed = FAMILIES["f00"]._replace(id="other")
    splits, owners = build({"f00": "train"}, variants=[Variant("exact", "exact")])
    dev, dev_owners = build({"other": "dev"}, {"other": renamed}, [Variant("exact", "exact", wording="prior to")])
    report = audit({**splits, **dev}, {**owners, **dev_owners})
    assert report["shared_families"] == 0
    assert report["forbidden"] == ["dev, train: same meaning abel | pack | crate | abel | paint | fence | before"]


def test_same_input_without_meaning_is_caught():
    clarify = next(c for c in PROTECTED if c.answer == "CLARIFY")
    splits = {"train": [clarify.model_copy(update={"id": "c1"})], "dev": [clarify.model_copy(update={"id": "c2"})]}
    report = audit(splits, {"c1": "a", "c2": "b"})
    assert any(entry.startswith("dev, train: same input") for entry in report["forbidden"])


@pytest.mark.parametrize(("split", "allowed"), [("train", False), ("dev", True), ("test", False)])
def test_protected_cases_stay_out_of_train_and_test(split, allowed):
    mira = next(c for c in PROTECTED if c.id == "mira-yes").model_copy(update={"id": "c1"})
    report = audit({split: [mira]}, {"c1": "a"}, protected=PROTECTED)
    assert (report["forbidden"] == []) == allowed


def test_protected_names_and_reserved_terms():
    assert {"Mira", "Lorn", "The Blue Gate", "Nila", "Davi"} <= protected_names(PROTECTED)
    assert "YOU" not in protected_names(PROTECTED)

    nila = Family("f-nila", Event(Person("Nila", "she"), PACK, "crate", 540), Event(Person("Nila", "she"), PAINT, "fence", 660))
    zora = Family("f-zora", Event(Person("Zora", "she"), PACK, "crate", 540), Event(Person("Zora", "she"), PAINT, "fence", 660))
    reserved = Reserved(frozenset({"Zora"}), frozenset({"prior to"}))
    families = {"f-nila": nila, "f-zora": zora}

    train, owners = build({"f-nila": "train", "f-zora": "train"}, families, [Variant("exact", "exact", wording="prior to")])
    forbidden = audit(train, owners, protected=PROTECTED, reserved=reserved)["forbidden"]
    assert sum("protected name 'Nila'" in entry for entry in forbidden) == 1
    assert sum("reserved 'Zora'" in entry for entry in forbidden) == 1
    assert sum("reserved 'prior to'" in entry for entry in forbidden) == 2

    dev, owners = build({"f-zora": "dev"}, families, [Variant("exact", "exact", wording="prior to")])
    assert audit(dev, owners, protected=PROTECTED, reserved=reserved)["forbidden"] == []


def test_ids_must_not_reveal_family_or_answer():
    case = render(FAMILIES["f00"], VARIANTS[0]).case
    report = audit({"dev": [case.model_copy(update={"id": "f00-yes"})]}, {"f00-yes": "f00"})
    assert report["forbidden"] == ["dev: case ID f00-yes reveals its family or answer"]


def test_repeated_inputs_within_a_split_are_reported():
    case = render(FAMILIES["f00"], VARIANTS[0]).case
    copy = case.model_copy(update={"id": "c-copy"})
    report = audit({"train": [case, copy]}, {case.id: "f00", "c-copy": "f00"})
    assert report["repeated_inputs"] == {"train": 1}
    assert report["forbidden"] == []
