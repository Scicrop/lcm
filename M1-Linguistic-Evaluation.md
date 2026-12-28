# M1 - Linguistic Evaluation v0.1

**Epic: Score question meaning and evidence independently**

Build a CPU-only tool that compares predictions with 100 reviewed examples. It must tell us when a system reads a question correctly but answers it incorrectly, and when it gets the answer right for the wrong reason.

**Time estimate:** One week for one developer with part-time review help. The titles and acceptance criteria below are drafts for [Scicrop/lcm](https://github.com/Scicrop/lcm). M1-01 through M1-06 are local planning IDs.

## Closing demo

> Did Mira write *The Blue Gate* before she moved to Lorn?

Use the same question and expected interpretation for all three passages. Mira is the actor in both events. The question asks whether writing the book came before moving to Lorn.

| Passage | Expected answer | Deliberately flawed prediction |
|---|---|---|
| Mira wrote *The Blue Gate*. Later, she moved to Lorn. | YES | YES |
| Mira moved to Lorn. Later, she wrote *The Blue Gate*. | NO | NO |
| Mira wrote *The Blue Gate*. She also moved to Lorn. | UNKNOWN | YES |

The last passage leaves the order open. A system can read the question correctly and still guess. Use the following hand-written controls to verify the report. A group passes a measure only if all three cases pass that measure.

| Control | Correct parses | Correct answers | Meaning group | Evidence group |
|---|---:|---:|---:|---:|
| All predictions match the answer key | 3/3 | 3/3 | 1/1 | 1/1 |
| Correct parses and the flawed answers above | 3/3 | 2/3 | 1/1 | 0/1 |
| Reverse the relation in one parse and keep all answers correct | 2/3 | 3/3 | 0/1 | 1/1 |
| Combine both errors on the third case | 2/3 | 2/3 | 0/1 | 0/1 |

Run a separate control for "Sam told Alex that they had won. Who won?" With no further context, the expected response is CLARIFY. This differs from the third Mira case, where the question is clear and the necessary fact is missing.

## Issue drafts

### M1-01 - Define the PARSE and ANSWER contracts

**Depends on:** None. Start here.

Write a short specification for the case record, reference labels and prediction record. Use the Mira group as the first worked example.

- [ ] Define case ID, optional group ID, skill, question, optional passage, required meaning fields and expected answer where applicable.
- [ ] Define how to read the compact `CHECK_ORDER` sequence. Identify both actors, actions, objects and the direction of the relation. Document how to compare case and whitespace.
- [ ] Define `YES`, `NO`, `UNKNOWN` and `CLARIFY`. Mark which tasks apply to each case. Do not force a yes/no answer on a request for action.
- [ ] Exclude evidence status from the meaning score. Keep IDs and reference labels out of the text presented to the model.

### M1-02 - Set up a CPU-only evaluation package

**Depends on:** None. Can run alongside M1-01.

Create the smallest Python environment that can run the scorer and its tests.

- [ ] Add Python 3.12, `pyproject.toml`, `uv.lock`, Pydantic and pytest. Create `src/lcm/evaluation/`, `src/lcm/cli/` and `tests/`.
- [ ] Register the `lcm` command. Run `uv sync --locked`, `uv run lcm --help` and a smoke test with `uv run pytest` from a clean checkout.
- [ ] Keep the evaluation command usable without CUDA, a model checkpoint or a network service.

### M1-03 - Review 100 English examples and their answer keys

**Depends on:** M1-01.

Create `benchmarks/m1/cases.jsonl`. This is a proposed distribution for development and scorer tests.

| Cases | Coverage |
|---:|---|
| 60 | 20 groups of three passages, each covering YES, NO and UNKNOWN |
| 10 | Requests versus questions about actions |
| 10 | Actor, recipient and pronoun reference |
| 10 | Negation |
| 10 | Ambiguous references that require CLARIFY |

- [ ] Include the Mira group. Vary the order in which events appear in the text. Use fictional names and include paraphrases.
- [ ] Check that all 100 IDs are unique and every triplet has one question, a shared interpretation and three distinct answer labels.
- [ ] Have a second reader check the labels. Resolve disagreements and record the review. Reserve these cases and their variants for development only. Keep them out of the final test.

### M1-04 - Implement independent meaning and evidence scores

**Depends on:** M1-01 and M1-02. Use the Mira examples while the full set is under review.

- [ ] Match predictions by case ID. Reject duplicate IDs, unknown IDs and incomplete reference groups. Count missing or malformed predictions as errors on the affected tasks.
- [ ] Report intent accuracy, exact agreement on required meaning fields and answer accuracy. Use separate denominators for applicable tasks.
- [ ] Compute two group measures. Check each parse against the reference, since three identical wrong parses must fail. Score the answers independently.
- [ ] Report unsupported definite answers among cases labeled UNKNOWN. Report confusion between UNKNOWN and CLARIFY separately. Show counts and denominators, with unavailable metrics marked as such.

### M1-05 - Test the scorer with controlled mistakes

**Depends on:** M1-04.

- [ ] Turn the four controls in the closing demo into automated tests. Compare every score with the expected counts.
- [ ] Verify that changing only a prediction's answer leaves its meaning score unchanged, and that changing only its parse leaves its answer score unchanged.
- [ ] Test an unresolved pronoun, a missing prediction, a malformed parse and three identical wrong parses. Check that shuffling input rows preserves the scores.
- [ ] Add a control that always answers YES. It must pass zero complete evidence groups, even though it gets one answer right per group.

### M1-06 - Ship a reproducible CLI report and CI check

**Depends on:** M1-03, M1-04 and M1-05.

Include a file of simulated predictions with known mistakes. Document the command below and run it in a CPU-only GitHub Actions job.

```bash
uv run lcm evaluate \
  --cases benchmarks/m1/cases.jsonl \
  --predictions benchmarks/m1/predictions.jsonl \
  --output reports/m1.json
```

- [ ] Print a readable summary and write a JSON report with scores by skill, case IDs for errors, expected values and predictions.
- [ ] Show the three Mira passages, their interpretations and answers side by side. Label all simulated results clearly.
- [ ] Verify that the same inputs produce the same scores on a fresh checkout. Fail CI when a control score differs from its expected value.

## Definition of done

Close M1 when the team can reproduce the four demo rows, explain every injected error and run the full 100-case report on CPU. The model accuracy targets in the architecture apply after training. M1 checks the evaluator itself.

The next milestone can use this scorer to check a generated dataset and tokenizer. Keep training, the two-GPU experiment and the inference API outside M1.
