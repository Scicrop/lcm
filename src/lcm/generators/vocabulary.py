"""Invented names, actions and request forms for the generators.

Each split draws names from its own pool, so no name crosses splits. The test pool and the reserved
phrases are kept out of training for unseen-language checks. No name here appears in the M1 cases,
the development controls or the second-writer cases.
"""

import re
from typing import NamedTuple

from lcm.generators.families import Person, Verb


class Action(NamedTuple):
    verb: Verb
    object: str


class Transfer(NamedTuple):
    """An action with a recipient, as in "give the book to Abel" or "give Abel the book"."""

    verb: Verb
    participle: str
    object: str


def _people(pronoun: str, names: str) -> tuple[Person, ...]:
    return tuple(Person(name, pronoun) for name in names.split())


NAMES: dict[str, tuple[Person, ...]] = {
    "train": _people("she", "Alva Brisa Calla Delia Elin Fira Gwen Halla Isla Jessa Kira Lyra Mabel Nadia Pia Rina")
    + _people("she", "Sigrid Talia Una Willa")
    + _people("he", "Abel Bruno Cato Dorian Egon Felix Gus Hugo Igor Jasper Knut Lars Matteo Niko Pavel Rafe")
    + _people("he", "Sten Tobin Ulf Viggo"),
    "dev": _people("she", "Agnes Bettina Clio Dagny Elsa Freya Greer Hedda")
    + _people("he", "Anton Basil Cyril Dmitri Elio Florin Gideon Harald"),
    "test": _people("she", "Ingrid Junia Katja Liesl Maren Noemi Oona Rosalind")
    + _people("he", "Ansgar Bertil Casimir Dario Evert Fabian Gregor Hamish"),
}

# Never generated for training. Kept for checks of language the model has not seen.
RESERVED_PHRASES = frozenset({"prior to", "would you mind"})


def _verbs(rows: str) -> dict[str, Verb]:
    """One "base past gerund" triple per line."""
    return {line.split()[0]: Verb(*line.split()) for line in rows.strip().splitlines()}


VERBS = _verbs(
    """
    fix fixed fixing
    repair repaired repairing
    clean cleaned cleaning
    paint painted painting
    wash washed washing
    open opened opening
    close closed closing
    lock locked locking
    pack packed packing
    carry carried carrying
    check checked checking
    read read reading
    sign signed signing
    fold folded folding
    polish polished polishing
    sweep swept sweeping
    empty emptied emptying
    fill filled filling
    iron ironed ironing
    tune tuned tuning
    dry dried drying
    brush brushed brushing
    """
)

# Every verb takes several objects and every object several verbs, so a verb never gives away the
# object of "Did she fix it?".
VERB_OBJECTS = {
    "fix": "lamp radio clock chair bike fence",
    "repair": "chair radio clock bike fence lamp",
    "clean": "window cup mirror chair bike lamp porch bowl floor piano guitar coat",
    "paint": "fence gate chair shed box door",
    "wash": "cup shirt window dog bowl bike floor",
    "open": "box gate window door bag jar letter",
    "close": "box gate window door shed bag jar",
    "lock": "shed gate door box bike",
    "pack": "bag box crate cup bowl lamp",
    "carry": "crate box bag chair lamp bowl guitar",
    "check": "map form letter clock radio",
    "read": "letter map form card",
    "sign": "form letter card",
    "fold": "cloth shirt map letter card coat",
    "polish": "mirror lamp cup bowl",
    "sweep": "porch shed floor",
    "empty": "bin box bag crate jar",
    "fill": "bin cup bowl jar crate",
    "iron": "shirt cloth coat",
    "tune": "guitar radio piano",
    "dry": "cup shirt dog bowl",
    "brush": "dog coat shirt floor",
}

TRANSFER_VERBS = {
    line.split()[0]: (Verb(*line.split()[:3]), line.split()[3])
    for line in """
    give gave giving given
    send sent sending sent
    hand handed handing handed
    lend lent lending lent
    show showed showing shown
    sell sold selling sold
    pass passed passing passed
    bring brought bringing brought
    throw threw throwing thrown
    mail mailed mailing mailed
    offer offered offering offered
    write wrote writing written
    """.strip().splitlines()
}

TRANSFER_OBJECTS = {
    "give": "book key coat photo cake ticket card map ball guitar",
    "send": "parcel card letter photo ticket note",
    "hand": "key book cup ticket salt note map",
    "lend": "coat book bike guitar",
    "show": "photo map ticket card",
    "sell": "bike guitar ticket book",
    "pass": "salt cup key book ball note bag",
    "bring": "cake soup cup coat",
    "throw": "ball key bag",
    "mail": "card parcel letter",
    "offer": "ticket cake cup soup",
    "write": "note letter card",
}

# Valid pairs kept out of training: new combinations of familiar verbs and objects. Dev uses its
# pairs; the test pairs are never generated. The dev pairs include the Kai control (fix the radio,
# fix the clock) and the letter of the request control.
RESERVED_PAIRS = {
    "dev": frozenset({("fix", "radio"), ("fix", "clock"), ("clean", "guitar"), ("pack", "cup"), ("mail", "letter"), ("lend", "guitar")}),
    "test": frozenset({("paint", "door"), ("wash", "dog"), ("repair", "bike"), ("open", "jar"), ("sell", "ticket"), ("send", "photo")}),
}


def _pool(objects: dict[str, str], make, split: str) -> tuple:
    """The pairs a split may use: training pairs everywhere, plus the split's reserved pairs."""
    held = RESERVED_PAIRS["dev"] | RESERVED_PAIRS["test"]
    own = RESERVED_PAIRS.get(split, frozenset())
    return tuple(
        make(verb, item)
        for verb, items in objects.items()
        for item in items.split()
        if (verb, item) not in held or (verb, item) in own
    )


ACTIONS: dict[str, tuple[Action, ...]] = {
    split: _pool(VERB_OBJECTS, lambda verb, item: Action(VERBS[verb], item), split) for split in NAMES
}
TRANSFERS: dict[str, tuple[Transfer, ...]] = {
    split: _pool(TRANSFER_OBJECTS, lambda verb, item: Transfer(*TRANSFER_VERBS[verb], item), split) for split in NAMES
}


# "{0}" is the base verb phrase, as in "give the book to Abel". None uses a reserved phrase.
REQUESTS = ("{0}.", "Please {0}.", "{0}, please.", "Can you {0}?", "Could you {0}?", "{0}, would you?", "I need you to {0}.")
NEGATIVE_REQUESTS = ("Don't {0}.", "Please don't {0}.", "Do not {0}.", "Please do not {0}.")


def _forms(verb: Verb) -> set[str]:
    """Base, past, gerund and third person of a verb."""
    third = verb.base + "es" if verb.base.endswith(("x", "ch", "sh", "s")) else verb.base + "s"
    if verb.base.endswith("y") and verb.base[-2] not in "aeiou":
        third = verb.base[:-1] + "ies"
    return {verb.base, verb.past, verb.gerund, third}


def pair_patterns(pairs: frozenset[tuple[str, str]]) -> dict[str, re.Pattern[str]]:
    """A lexical screen for each pair: a form of the verb, a determiner, at most one more word and
    the object, singular or plural, as in "opened the big jars". It cannot see paraphrases."""
    verbs = {**VERBS, **{base: verb for base, (verb, _) in TRANSFER_VERBS.items()}}
    determiners = r"(?:a|an|the|my|your|his|her|its|our|their|this|that|these|those|some|\w+'s)"
    patterns = {}
    for base, item in sorted(pairs):
        forms = "|".join(sorted(map(re.escape, _forms(verbs[base]))))
        patterns[f"{base} {item}"] = re.compile(
            rf"\b(?:{forms})\s+{determiners}\s+(?:\w+\s+)?{re.escape(item)}(?:s|es)?\b", re.IGNORECASE
        )
    return patterns
