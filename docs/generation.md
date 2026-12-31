# Case generation

Version 0.1, implemented in `src/lcm/generators/generator.py` and run with `lcm generate`.

```bash
uv run lcm generate --seed 13 --output reports/m2
```

## Order of work

1. Assign families to `train` (80%) and `dev` (20%) with the seed, separately for each track ([data splits](./data-splits.md)). Only the first 100 temporal and 50 action families can go to dev; later ones train.
2. Choose names, and verb and object pairs, from the pools of the family's split. Each family has its own random generator, seeded by the run seed and the family ID.
3. Render the cases, shuffle each file with the seed and run the audit. The command writes `audit.json` first and writes no case file when the audit finds a forbidden overlap. It then loads every case file with the M1 loader.

## Output

| File | Content |
|---|---|
| `train-temporal.jsonl`, `dev-temporal.jsonl` | Cases in the M1 format |
| `train-actions.jsonl`, `dev-actions.jsonl` | Cases in the M1 format |
| `manifests/*.jsonl` | Private: family, split, track, group, variant and hidden times of each case |
| `plan.json` | Seed, fractions and the split of every family |
| `dev-frozen.json` | The sha256 of each dev case file |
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

50 families by default, giving 800 train and 200 dev cases. A family has an actor, a second person with the same pronoun, a person with the other pronoun, a bystander, one verb with two objects it takes, and one transfer, such as "give the book". It gives 20 cases:

| Kind | Skill | Cases |
|---|---|---|
| `request`, `negative-request`, `you` | `intent` | A request and a negative request about the transfer, and one question about what "you" did |
| `roles` | `roles` | A group: "Did A give the book to B?" against active, passive, reversed and wrong-recipient passages |
| `reference-first`, `reference-second` | `reference` | Two groups with the same question, "Did she fix it?". The passages differ only in the object, so the meanings differ only in the object |
| `pronoun` | `reference` | A group: "Did she fix the lamp?" |
| `negation` | `negation` | A group: "Is it true that A did not fix the lamp?" |
| `ambiguous-object` | `ambiguity` | "Did she fix it?" after a passage with both objects. `CLARIFY` |
| `ambiguous-person` | `ambiguity` | "Did she fix the lamp?" after a passage with two people of that pronoun. `CLARIFY` |

Every intent case names a person, so the same message never appears in two splits.

### Shortcuts the track rules out

The M2-06 package review found two rules that read only the question. The tests in `tests/test_generator.py` run both on every build.

- **The verb gives away the object.** In `src/lcm/generators/vocabulary.py` every verb takes several objects and every object several verbs. The two reference groups ask the same question about different objects, so a rule that maps a verb to one object gets at most half of them. On the first run it gets 3 of the 60 dev "Did she VERB it?" objects.
- **The wording gives away ambiguity.** Each `CLARIFY` question also appears in the same family with `YES`, `NO` and `UNKNOWN` passages. A clear passage can name a second person of the other pronoun, in the same four frames as the ambiguous ones ("A and B looked at the lamp", "A met B near the lamp"), so only the pronoun of the second name tells the cases apart. The review's rule now finds 40 of 80 train `CLARIFY` cases, with 120 false alarms.

### Verb and object pairs

Some valid pairs are kept out of training, as new combinations of familiar verbs and objects. Dev uses its pairs: fix the radio, fix the clock (the Kai control), clean the guitar, pack the cup, mail the letter and lend the guitar. The test pairs are never generated: paint the door, wash the dog, repair the bike, open the jar, sell the ticket and send the photo. The audit fails the build when a reserved pair appears in a training meaning.

Transfer questions always name the object, so a transfer verb seen with a single object in a small run is no shortcut. On the first run 5 of 12 transfer verbs appear in one training family each.

## Stable dev

Only the first 100 temporal and the first 50 action families can go to dev. They are split with the seed as before; every family after them goes to train. Generating more families adds training cases and leaves the dev files byte-identical.

`lcm generate` writes `dev-frozen.json` with the sha256 of each dev case file. The copy in `benchmarks/m2/dev-frozen.json` is the frozen dev set: `lcm package` fails when the dev files differ from it. Change that file only on purpose, with a new review of the dev cases.

## Held-out language

Names come from three pools in `src/lcm/generators/vocabulary.py`: `train`, `dev` and `test`. The `test` names and the phrases "prior to" and "would you mind" are never generated. The audit treats them as reserved, so a change that puts them in training fails the build. No name in the pools appears in the M1 cases, the development controls or the second-writer cases.

## Known limits

- The keyword rule gets every temporal intent right, because every temporal question uses "before" or "after". Only the meaning score is informative on this track.
- The `open` kind labels "On Monday, A folded the cloth. A rang the bell at 11 a.m. that day." as `UNKNOWN`, because the first event has no time. A reader might infer the order from the narration.
- Two families in one split can share an actor and an action. The audit reports such repeats within a split and allows them.
- `ambiguous-person` and the clear passages with a second person differ only in the pronoun of the second name. Dev names never appear in training, so on dev the model must know from other text, such as the stories, that "Basil" is "he". Report these cases separately.
- The ambiguous-object passages are the only ones that name two objects. A rule that reads the passage can still find them; the question alone cannot.
