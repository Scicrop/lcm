# Event families and evidence rules

Version 0.1, implemented in `src/lcm/generators/families.py`. It covers questions about the order of two events.

## Family

A family is one hidden scenario. It holds two events, and every question in the family asks whether the first happened before the second.

| Part | Content | Example |
|---|---|---|
| Actor | Name and pronoun | Nila, she |
| Verb | Base, past and gerund forms | fold, folded, folding |
| Object | A thing, a person or nothing | cloth, Rosa, none |
| Time | Hidden minute of the day | 540 (9 a.m.) |

Paraphrases, name changes and evidence variants of one scenario stay in one family. Splits are assigned per family (M2-03).

## Variant

A variant decides what the passage shows and how the question is worded.

| Setting | Values |
|---|---|
| Timing of each event | `exact`, `morning`, `afternoon`, `evening`, `unstated`, and for the later sentence only `later` or `earlier` |
| Sentence order | Either event can open the passage |
| Pronoun | Refer to a repeated actor as "he" or "she" in the passage and the question |
| Wording | "before", "prior to" or "after" |

"Prior to" and pronouns need the same actor in both events. "Prior to" takes a gerund, so it does not combine with a pronoun.

## What the passage makes visible

The passage opens with "On Monday". Each event gets a window of possible times.

| Timing | Opening sentence | Later sentence | Window |
|---|---|---|---|
| `exact` | "at 9 a.m." | "at 11 a.m. that day" | That minute |
| Period | "in the morning" | "that same morning" or "that afternoon" | The period (6-12, 12-18, 18-22 h) |
| `unstated` | No time | "also", no time | The whole Monday when opening, any time when later |
| `later`, `earlier` | Not allowed | "Later that day," or "Earlier that day," | None. The connective gives the order |

A variant whose window does not contain the hidden time is rejected, so a passage never misstates the scenario.

## Deriving the answer

1. If a pronoun has more than one candidate person in the passage, the answer is `CLARIFY` and the case has no meaning. Example: "Nila met Rosa at 9 a.m. She rang the bell at 11 a.m. that day."
2. Otherwise, a connective decides: "Later that day" places the later-mentioned event after the opening one, and "Earlier that day" before it. A connective that would misstate the hidden order is rejected.
3. Without a connective, only the windows decide. `YES` if the first window ends before the second starts, `NO` if the second ends before the first starts, and `UNKNOWN` if they overlap.

The hidden times never enter this decision. Two families with opposite hidden orders can therefore render the same text, and they get the same answer. A test checks this for every variant.

## What reaches the model

`render` returns a case in the M1 format and a separate manifest entry. The case ID is an opaque hash. The manifest holds the family ID, the variant and the hidden times. Cases go through the M1 loader, which rejects extra fields, and the model sees only the task tag, passage and question.

Question groups with one YES, one NO and one UNKNOWN are built by the generator, described in [generation.md](./generation.md).
