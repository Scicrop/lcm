# Brief for the second writer

Thank you for helping. You will write short English test cases for a small language model. Each case is a short passage, a question about it, and the reference labels a careful reader would give.

Write the questions the way you would naturally ask them. Do not try to trick anything, and do not try to make the cases easy. We want to see ordinary variety in how people phrase things.

## Before you start

This brief is everything you need. Please do not open other files in the repository while you write, especially anything under `src/`, the M2 documents and the existing benchmark files. Your cases are useful because they were written without seeing earlier examples or tools.

## What to write

Write 20 to 30 cases. Aim for roughly this mix:

| Kind | `skill` | About |
|---|---|---|
| Which of two events happened first | `time_order` | 4 groups of 3 (12 cases) |
| Requests that someone do something | `intent` | 3 |
| Who did what to whom | `roles` | 3 |
| Pronouns such as "she" or "it" | `reference` | 2 |
| Statements with "not" or "never" | `negation` | 2 |
| Messages with two possible readings | `ambiguity` | 2 |

Use invented names and everyday objects. Keep each passage to one to three sentences.

## File format

Save the cases as `benchmarks/m2/second-writer.jsonl`: plain text, one JSON object per line, no blank lines. Use straight quotes.

| Field | When | Content |
|---|---|---|
| `id` | Always | Any unique short name, such as `w2-01` |
| `group_id` | Groups only | The same value for the three cases of a group |
| `skill` | Always | One of the six values in the table above |
| `passage` | Usually | The text the question is about. Leave it out for a bare request |
| `question` | Always | The message to the model |
| `meaning` | See below | What the question asks, in the fixed format below |
| `answer` | See below | `YES`, `NO`, `UNKNOWN` or `CLARIFY` |

- A request has a `meaning` and no `answer`.
- An ambiguous message has an `answer` of `CLARIFY` and no `meaning`.
- Every other case has both.

## Meaning format

Fields are separated by ` | `. There are three kinds of question:

```
CHECK_ORDER | actor 1 | action 1 | object 1 | actor 2 | action 2 | object 2 | BEFORE or AFTER
CHECK_ACTION | actor | action | object | recipient | POSITIVE or NEGATIVE
REQUEST_ACTION | YOU | action | object | recipient | POSITIVE or NEGATIVE
```

- `CHECK_ORDER` asks whether event 1 happened before or after event 2, in the order the question states them.
- `CHECK_ACTION` asks whether something happened. Use `NEGATIVE` when the question itself asks about a negated statement, as in "Is it true that Pell did not lock the shed?".
- `REQUEST_ACTION` asks the listener to do something. The actor is always `YOU`. Use `NEGATIVE` when the request is to not do something.
- Write actions in the base form ("lock", not "locked"). Keep a preposition that belongs to the verb, as in `move to`.
- Write people and things by name, never as a pronoun. Drop a leading "the" or "a", except in a title such as `The Red Lamp`.
- Write `-` for an object or recipient that the question does not mention.

## Answer labels

| Label | Use |
|---|---|
| `YES` or `NO` | The passage settles the question |
| `UNKNOWN` | The question is clear, but the passage does not say |
| `CLARIFY` | A name or pronoun could point to more than one person or thing, so the question has no single reading |

If a reference is unclear, use `CLARIFY` even when the fact is also missing.

## Groups

A `time_order` group is three cases with the same question and the same meaning but different passages: one where the answer is `YES`, one `NO` and one `UNKNOWN`. Give the three cases the same `group_id`. Change only what the passage says about the order of events.

## Examples

These show the format only. Please use your own names, events and wording.

```json
{"id": "w2-ex1", "group_id": "w2-ex", "skill": "time_order", "passage": "Dara watered the plants. An hour later, she fed the cat.", "question": "Did Dara water the plants before feeding the cat?", "meaning": "CHECK_ORDER | Dara | water | plants | Dara | feed | cat | BEFORE", "answer": "YES"}
{"id": "w2-ex2", "skill": "negation", "passage": "Pell never locked the shed.", "question": "Is it true that Pell did not lock the shed?", "meaning": "CHECK_ACTION | Pell | lock | shed | - | NEGATIVE", "answer": "YES"}
{"id": "w2-ex3", "skill": "intent", "question": "Hand the keys to Oren.", "meaning": "REQUEST_ACTION | YOU | hand | keys | Oren | POSITIVE"}
```

## Check the file

From the repository root, run:

```bash
uv run python -c "from pathlib import Path; from lcm.evaluation.records import load_cases; print(len(load_cases(Path('benchmarks/m2/second-writer.jsonl'))), 'cases OK')"
```

If something is wrong, the message names the problem, with the line number when a single line is at fault. Fix it and run the command again.

## When you finish

Send the file back with your name and the date. Please also note any case where you were unsure of the label.
