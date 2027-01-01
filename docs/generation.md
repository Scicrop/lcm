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

50 families by default, giving 880 train and 220 dev cases. A family has an actor, a second person with the same pronoun, a person with the other pronoun, a bystander, one verb with two objects it takes, and one transfer, such as "give the book". It gives 22 cases:

| Kind | Skill | Cases |
|---|---|---|
| `request`, `negative-request`, `you` | `intent` | A request and a negative request about the transfer, and one question about what "you" did |
| `roles` | `roles` | A group: "Did A give the book to B?" against active, passive, reversed and wrong-recipient passages |
| `reference-first`, `reference-second` | `reference` | Two groups with the same question, "Did she fix it?". For each answer both groups use the same passage frame, so the passages differ only in the object |
| `pronoun` | `reference` | A group: "Did she fix the lamp?". The `UNKNOWN` passage names a second person of the other pronoun |
| `negation` | `negation` | A group: "Is it true that A did not fix the lamp?" |
| `ambiguous-person` | `ambiguity` | The `pronoun` group's `UNKNOWN` passage with the second name replaced by one of the actor's pronoun. `CLARIFY` |
| `ambiguous-object` | `ambiguity` | "Did she fix it?" after "A looked at the lamp and the radio." `CLARIFY` |
| `two-objects-named` | `reference` | The same passage with "Did she fix the lamp?". `UNKNOWN`, no group |
| `two-objects-plural` | `reference` | "Did she fix it?" after "A looked at the lamp and the radios." Only the lamp is singular. `UNKNOWN`, no group |

Every intent case names a person, so the same message never appears in two splits.

### Minimal pairs

Each contrast changes one thing, and tests check that nothing else changes:

- **Object.** `reference-first` and `reference-second` share question and frame for every answer. The meaning changes only in the object.
- **Person.** `ambiguous-person` and the `pronoun` group's `UNKNOWN` passage differ in one name: the same pronoun as the actor makes "she" ambiguous, the other pronoun does not.
- **Question and number.** One two-object passage is `CLARIFY` with "it", `UNKNOWN` with the object named, and `UNKNOWN` with "it" when the other object is plural.

`lcm evaluate --manifests reports/m2/manifests` adds paired scores, implemented in `src/lcm/evaluation/contrasts.py`. A pair counts only when every member is right: `object_pairs` (both predicted objects), `person_pairs` (both answers) and `object_contrasts` (all three answers). The family and kind come from the private manifests; they never enter the model input. Report the paired scores next to meaning and evidence scores: a surface rule can pass every object contrast while failing every evidence group, and the person pairs respond to a name spelling cue that the reviews measured.

### Shortcuts the track rules out

The package reviews found rules that read only the question, or the question and one phrase of the passage. The tests in `tests/test_generator.py` run them on every build.

- **The verb gives away the object.** In `src/lcm/generators/vocabulary.py` every verb takes several objects and every object several verbs. The two reference groups ask the same question about different objects, so a rule that maps a verb to one object gets at most half of them. On the first run it gets 6 of the 70 dev "Did she VERB it?" objects.
- **The wording gives away ambiguity.** Each `CLARIFY` question also appears in the same family with `YES`, `NO` and `UNKNOWN` passages. The review's rule now finds 40 of 80 train `CLARIFY` cases, with 160 false alarms.
- **"and the" gives away object ambiguity.** Two-object passages also appear with `UNKNOWN`. Pairing " and the " in the passage with "it?" in the question is right on 50 and wrong on 50 cases across train and dev.

### Verb and object pairs

Some valid pairs are kept out of training, as new combinations of familiar verbs and objects. The test pairs are never generated: paint the door, wash the dog, repair the bike, open the jar, sell the ticket and send the photo. Dev uses its pairs: fix the radio, fix the clock (the Kai control), clean the guitar, pack the cup, mail the letter and lend the guitar. The first dev action families are given these pairs, so all six are evaluated; "fix" gets the radio and the clock in one family, as in the Kai control.

The audit fails the build when a reserved pair appears in a training meaning. `lcm corpus` also drops training stories where a lexical screen finds a reserved pair, such as "opened the big jars", and `lcm package` fails if one remains. The screen cannot see paraphrases, so describe these pairs as held out from supervised meanings and from the visible story text.

Transfer questions always name the object, so a transfer verb seen with a single object in a small run is no shortcut. On the first run 5 of 12 transfer verbs appear in one training family each.

## Stable dev

Only the first 100 temporal and the first 50 action families can go to dev. With the data seed fixed, they are split 80/20 within each track, and every later family goes to train. Generating more families adds training cases and leaves the dev files byte-identical. `plan.json` records the realized family and case counts and fractions next to the nominal ones.

`lcm generate` writes `dev-frozen.json` with the sha256 of each dev case file. The copy in `benchmarks/m2/dev-frozen.json` is the frozen dev set, with its `version`, data `seed`, `previous_version_commit` and `change_reason`. `lcm package` fails when the dev files differ from it and records the version in its manifest.

| Version | Commit | Change |
|---|---|---|
| 1 | `dc4d1db` | First frozen dev set |
| 2 | `fe31a73` | Minimal object and person pairs, two-object contrasts, all six reserved dev pairs. Temporal dev file unchanged |

From the first neural training on, any change to dev makes a new version, so earlier results stay comparable.

## Held-out language

Names come from three pools in `src/lcm/generators/vocabulary.py`: `train`, `dev` and `test`. The `test` names and the phrases "prior to" and "would you mind" are never generated. The audit treats them as reserved, so a change that puts them in training fails the build. No name in the pools appears in the M1 cases, the development controls or the second-writer cases.

## Known limits

- The keyword rule gets every temporal intent right, because every temporal question uses "before" or "after". Only the meaning score is informative on this track.
- The `open` kind labels "On Monday, A folded the cloth. A rang the bell at 11 a.m. that day." as `UNKNOWN`, because the first event has no time. A reader might infer the order from the narration.
- Two families in one split can share an actor and an action. The audit reports such repeats within a split and allows them.
- `ambiguous-person` and its clear twin differ only in the pronoun of the second name. Dev names never appear in training, and the stories that mention them are dropped, so on dev the model must guess that "Basil" is "he" from the name alone. Report `person_pairs` separately.
- Plural objects are formed by adding "s" or "es". The vocabulary has no irregular plural.
