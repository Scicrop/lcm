# PARSE and ANSWER contract

Version 0.1, used by `lcm evaluate`. Case and prediction files are UTF-8 JSONL, one record per line. Extra fields are rejected.

## Case record

| Field | Required | Content |
|---|---|---|
| `id` | Yes | Unique case ID |
| `group_id` | No | Shared by the three cases of a group |
| `skill` | Yes | `time_order`, `intent`, `roles`, `reference`, `negation` or `ambiguity` |
| `passage` | No | Evidence supplied with the question |
| `question` | Yes | The user message |
| `meaning` | See below | Reference `PARSE` sequence |
| `answer` | See below | `YES`, `NO`, `UNKNOWN` or `CLARIFY` |

The labels present decide which tasks apply. A case with `meaning` is scored on `PARSE`, and a case with `answer` is scored on `ANSWER`. Every case needs at least one.

- A request for action has no `answer`.
- An ambiguous message has no `meaning`, since no single reading is correct. Its answer is `CLARIFY`.

A group has exactly three cases with the same question and meaning. Their answers are `YES`, `NO` and `UNKNOWN`.

```json
{"id": "mira-unknown", "group_id": "mira", "skill": "time_order", "passage": "Mira wrote The Blue Gate. She also moved to Lorn.", "question": "Did Mira write The Blue Gate before she moved to Lorn?", "meaning": "CHECK_ORDER | Mira | write | The Blue Gate | Mira | move to | Lorn | BEFORE", "answer": "UNKNOWN"}
```

## PARSE sequence

Fields are separated by `|`, in a fixed order for each intent. All of them are required.

| Intent | Fields |
|---|---|
| `CHECK_ORDER` | actor 1, action 1, object 1, actor 2, action 2, object 2, relation |
| `CHECK_ACTION` | actor, action, object, recipient, polarity |
| `REQUEST_ACTION` | actor, action, object, recipient, polarity |

- **Relation** is `BEFORE` or `AFTER`, read as "event 1 RELATION event 2". `A | AFTER | B` equals `B | BEFORE | A`, so the scorer accepts either form. Changing only the relation reverses the meaning.
- **Polarity** is `POSITIVE` or `NEGATIVE`. "Is it true that Jo did not close the gate?" is `NEGATIVE`, and `YES` confirms that statement.
- **Actors, objects and recipients** use the name or phrase that a pronoun refers to. Omit the leading article, except in a title such as `The Blue Gate`. The person addressed is `YOU`.
- **Actions** use the base form and keep a preposition that belongs to them, as in `move to`.
- **`-`** marks an object or recipient that the message does not mention.

The comparison ignores case and repeated or surrounding spaces. It does not ignore articles or accept synonyms.

## ANSWER text

| Label | Use |
|---|---|
| `YES`, `NO` | The passage settles the question |
| `UNKNOWN` | The question is clear and the needed fact is missing |
| `CLARIFY` | A reference has more than one candidate, so the message has no single reading |

`CLARIFY` takes precedence over `UNKNOWN`. While a reference is unresolved, the answer is `CLARIFY`, even if the passage also lacks the needed fact. Once the reference is clear, the answer is `UNKNOWN` if the fact is still missing.

The scorer ignores case, extra spaces and one final period. It also accepts "I cannot tell" and "I cannot tell which came first" as `UNKNOWN`. Any other text is malformed.

## Prediction record

| Field | Required | Content |
|---|---|---|
| `id` | Yes | ID of the case |
| `source` | Yes | `simulated`, `model` or `baseline`, the same in the whole file |
| `parse` | No | Output of the `PARSE` run |
| `answer` | No | Output of the `ANSWER` run |

A missing or malformed output counts as an error on its task only. A malformed parse also fails the intent score. The tool stops with exit code 2 when it cannot match the file to the cases: invalid JSON, duplicate IDs, unknown IDs or an incomplete reference group. Low scores do not change the exit code.

## Keyword baseline

`lcm baseline --cases FILE --output FILE` writes predictions from a fixed keyword rule in `src/lcm/evaluation/baselines.py`. It reads only the question, guesses the intent from words such as "before" and "please", and fills the other fields with dummy values. It never answers. A dataset that lets this rule score well on intent cannot show understanding through intent alone.

## What stays separate

- The meaning score never reads the answer or the evidence status.
- A model sees only the task tag, the passage and the question, as built by `model_input` in `src/lcm/evaluation/records.py`. IDs, skills and labels stay out.
