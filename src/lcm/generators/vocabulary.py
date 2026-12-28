"""Invented names, actions and request forms for the generators.

Each split draws names from its own pool, so no name crosses splits. The test pool and the reserved
phrases are kept out of training for unseen-language checks. No name here appears in the M1 cases,
the development controls or the second-writer cases.
"""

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


def _action(base: str, past: str, gerund: str, item: str) -> Action:
    return Action(Verb(base, past, gerund), item)


ACTIONS: tuple[Action, ...] = (
    _action("fold", "folded", "folding", "cloth"),
    _action("ring", "rang", "ringing", "bell"),
    _action("wash", "washed", "washing", "cup"),
    _action("paint", "painted", "painting", "fence"),
    _action("fix", "fixed", "fixing", "lamp"),
    _action("open", "opened", "opening", "box"),
    _action("close", "closed", "closing", "gate"),
    _action("lock", "locked", "locking", "shed"),
    _action("sweep", "swept", "sweeping", "porch"),
    _action("cook", "cooked", "cooking", "soup"),
    _action("read", "read", "reading", "letter"),
    _action("water", "watered", "watering", "garden"),
    _action("clean", "cleaned", "cleaning", "window"),
    _action("repair", "repaired", "repairing", "chair"),
    _action("carry", "carried", "carrying", "crate"),
    _action("pack", "packed", "packing", "bag"),
    _action("sign", "signed", "signing", "form"),
    _action("bake", "baked", "baking", "bread"),
    _action("feed", "fed", "feeding", "dog"),
    _action("check", "checked", "checking", "map"),
    _action("tune", "tuned", "tuning", "guitar"),
    _action("iron", "ironed", "ironing", "shirt"),
    _action("empty", "emptied", "emptying", "bin"),
    _action("polish", "polished", "polishing", "mirror"),
)


def _transfer(base: str, past: str, gerund: str, participle: str, item: str) -> Transfer:
    return Transfer(Verb(base, past, gerund), participle, item)


TRANSFERS: tuple[Transfer, ...] = (
    _transfer("give", "gave", "giving", "given", "book"),
    _transfer("send", "sent", "sending", "sent", "parcel"),
    _transfer("hand", "handed", "handing", "handed", "key"),
    _transfer("lend", "lent", "lending", "lent", "coat"),
    _transfer("show", "showed", "showing", "shown", "photo"),
    _transfer("sell", "sold", "selling", "sold", "bike"),
    _transfer("pass", "passed", "passing", "passed", "salt"),
    _transfer("bring", "brought", "bringing", "brought", "cake"),
    _transfer("throw", "threw", "throwing", "thrown", "ball"),
    _transfer("mail", "mailed", "mailing", "mailed", "card"),
    _transfer("offer", "offered", "offering", "offered", "ticket"),
    _transfer("write", "wrote", "writing", "written", "note"),
)

# "{0}" is the base verb phrase, as in "give the book to Abel". None uses a reserved phrase.
REQUESTS = ("{0}.", "Please {0}.", "{0}, please.", "Can you {0}?", "Could you {0}?", "{0}, would you?", "I need you to {0}.")
NEGATIVE_REQUESTS = ("Don't {0}.", "Please don't {0}.", "Do not {0}.", "Please do not {0}.")
