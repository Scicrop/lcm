# Case generation

Version 0.1, implemented in `src/lcm/generators/generator.py` and run with `lcm generate`.

```bash
uv run lcm generate --seed 13 --output reports/m2
```

## Order of work

1. Assign families to `train` (80%) and `dev` (20%) with the seed, separately for each track ([data splits](./data-splits.md)).
2. Choose names from the pool of the family's split. Each family has its own random generator, seeded by the run seed and the family ID.
3. Render the cases, shuffle each file with the seed and run the audit. The command writes `audit.json` first and writes no case file when the audit finds a forbidden overlap. It then loads every case file with the M1 loader.

## Output

| File | Content |
|---|---|
| `train-temporal.jsonl`, `dev-temporal.jsonl` | Cases in the M1 format |
| `train-actions.jsonl`, `dev-actions.jsonl` | Cases in the M1 format |
| `manifests/*.jsonl` | Private: family, split, track, group, variant and hidden times of each case |
| `plan.json` | Seed, fractions and the split of every family |
| `audit.json` | The split audit report |

Generated files go under `reports/`, which Git ignores. The same seed gives byte-identical files.

## Temporal track

100 families by default, giving 480 train and 120 dev cases. A family has two events, with one actor in about 60% of families and two actors otherwise, and two hidden times between 6 a.m. and 9:30 p.m.

Each family gives two question groups, one with "before" (`BEFORE`) and one with "after" (`AFTER`). Each group has the same question and meaning and three passages:

| Answer | Passage reads |
|---|---|
| `YES` | The family as it is |
| `NO` | The family with the two hidden times exchanged |
| `UNKNOWN` | Either of the two, chosen at random |

For each case the generator first picks the kind of evidence, then the sentence order, then the variant, each uniformly among those that give the required answer. This keeps any single kind of evidence or sentence order from predicting the answer.

| Kind | Example | Answers |
|---|---|---|
| `connective` | "Later that day, she rang the bell." | `YES`, `NO` |
| `timed` | Two clock times or periods | `YES`, `NO`, `UNKNOWN` |
| `untimed` | "She also rang the bell." | `UNKNOWN` |
| `open` | The opening event has no time | `UNKNOWN` |

## Actions track

50 families by default, giving 520 train and 130 dev cases. A family has an actor, a second person with the same pronoun, a bystander, one action and one transfer, such as "give the book". It gives 13 cases:

| Skill | Cases |
|---|---|
| `intent` | A request and a negative request about the transfer, and one question about what "you" did |
| `roles` | A group: "Did A give the book to B?" against active, passive, reversed and wrong-recipient passages |
| `reference` | A group: "Did she fix it?" about a passage with one person and one object |
| `negation` | A group: "Is it true that A did not fix the lamp?" |
| `ambiguity` | Two people with the same pronoun and a question with that pronoun. `CLARIFY` |

Every intent case names a person, so the same message never appears in two splits.

## Held-out language

Names come from three pools in `src/lcm/generators/vocabulary.py`: `train`, `dev` and `test`. The `test` names and the phrases "prior to" and "would you mind" are never generated. The audit treats them as reserved, so a change that puts them in training fails the build. No name in the pools appears in the M1 cases, the development controls or the second-writer cases.

## Known limits

- The keyword rule gets every temporal intent right, because every temporal question uses "before" or "after". Only the meaning score is informative on this track.
- The `open` kind labels "On Monday, A folded the cloth. A rang the bell at 11 a.m. that day." as `UNKNOWN`, because the first event has no time. A reader might infer the order from the narration.
- Two families in one split can share an actor and an action. The audit reports such repeats within a split and allows them.
