# Linguistic Core Model (LCM)

**How small can a language model be and still understand a question about a subject it has never studied?**

Consider the question "Did Shakespeare write *Hamlet* before he wrote *Macbeth*?" You can tell who "he" refers to, which events to compare and what "before" means. You may still need to look up the dates.

LCM is a research project to train a small English Transformer from scratch. We will score how well the model reads the question and how well it uses the facts in a short passage. A correct reading should still earn credit when the model lacks enough information to answer.

**Project status:** Research design. The [six-week work plan](./Linguistic-Core-Model-Work-Plan.md) describes the proposed experiments. The examples below show expected behavior. The M1 scorer runs on simulated predictions. Training and model evaluation are still ahead.

## One question, three possible answers

> Did Mira write *The Blue Gate* before she moved to Lorn?

Mira, the book and the town are fictional. We can change the facts and keep the question exactly the same.

In `PARSE` mode, the model should identify the two events, connect "she" to Mira and extract the relation to check. The expected output stays the same across all three passages.

```text
CHECK_ORDER | Mira | write | The Blue Gate | Mira | move to | Lorn | BEFORE
```

In `ANSWER` mode, the model should use the passage to decide what happened.

| Passage | Expected answer |
|---|---|
| Mira wrote *The Blue Gate*. Later, she moved to Lorn. | Yes. |
| Mira moved to Lorn. Later, she wrote *The Blue Gate*. | No. |
| Mira wrote *The Blue Gate*. She also moved to Lorn. | I cannot tell which came first. |

The third passage mentions both events in the same order as the question. A model that relies on word order alone could easily say "yes." We count the group as correct only if the model gets **all three answers right**.

Now ask "Did Mira move to Lorn after writing *The Blue Gate*?" The events appear in reverse order, but the three answers should stay the same.

## What the first model will learn

The pilot covers short English messages with one or two events. It will practice identifying intent, tracking who did what, resolving pronouns, and reasoning about negation, conditions, time and cause.

Two cases deserve separate scores. If the question is clear but a fact is missing, the model should signal `UNKNOWN`. If the question itself is unclear, it should ask for clarification. For example, after "Sam told Alex that they had won," the model may need to ask who "they" refers to.

## How we will test the architecture

Both versions use an encoder to read the message and any supplied passage. A decoder produces either the structured interpretation or a short English answer. We run each mode separately.

- **A - Baseline** trains the decoder to restore missing text, interpret messages and answer questions.
- **B - Linguistic Core** adds small prediction layers to the last two encoder layers during training. They use the same labels to teach the encoder to identify intent, roles and relations directly.

We will compare the decoder outputs on the same examples. This lets us test whether the extra feedback helps the model handle unfamiliar names and new combinations of familiar words.

| Planned configuration | Pilot | Reference |
|---|---:|---:|
| Parameters, estimated | 7.3 million | 46.1 million |
| Encoder / decoder layers | 4 / 2 | 8 / 4 |
| Hidden size | 256 | 512 |
| Attention heads per layer | 4 | 8 |

Both sizes share an English vocabulary of 8,192 word pieces. The local setup uses Python, PyTorch and two RTX 3070 GPUs with 8 GB each. We plan to run one experiment per GPU and measure memory use before full training.

## Run the scorer

The M1 scorer needs only a CPU and [uv](https://docs.astral.sh/uv/). It compares predictions with 100 reviewed cases and scores meaning and evidence separately.

```bash
uv sync --locked
uv run pytest
uv run lcm evaluate \
  --cases benchmarks/m1/cases.jsonl \
  --predictions benchmarks/m1/predictions.jsonl \
  --output reports/m1.json
```

The supplied predictions are simulated and contain [known errors](./benchmarks/m1/README.md). `uv run lcm baseline --cases FILE --output FILE` writes predictions from a keyword rule that reads only the question. Score a new dataset against it before drawing conclusions about intent. The [evaluation contract](./docs/evaluation-contract.md) defines the file formats and labels.

`uv run lcm generate --seed 13 --output reports/m2` generates the M2 training and development cases and stops if the [split audit](./docs/data-splits.md) finds a leak. See [generation](./docs/generation.md).

`uv run lcm corpus --output data/corpus` fetches the restoration stories, and `uv run lcm tokenizer --corpus data/corpus --cases reports/m2 --output data/tokenizer` trains the tokenizer on training text only. See [corpus and tokenizer](./docs/tokenizer.md). `uv run lcm package --corpus data/corpus --cases reports/m2 --tokenizer data/tokenizer --output data/m3 --seed 13` builds the M3 training and development examples, the training mix and the memorization set, and runs the CPU checks. See [M3 data package](./docs/package.md).

`uv run lcm memorize --package data/m3 --output runs/m3-01-a-seed0 --seed 0` trains the pilot from scratch on the 100 memorization examples and checks that it reproduces every target after reloading. PyTorch is in the default `train` dependency group; `uv sync --no-group train` installs the evaluation tools without it. See [model and training](./docs/training.md).

## First milestones

1. **M1, scoring tests (done).** Start with 100 reviewed examples. Verify that the scorer can recognize a correct interpretation even when the answer is wrong.
2. **M2, data (done).** Allocate 40% of training tokens to restoring text, 30% to interpretation and 30% to answering from evidence. Keep related examples together when splitting the data.
3. **M3, first neural model and training validation (done).** Memorize a small set, train A and B on one paired stream, profile both sizes and evaluate two pilots on the development set. See the [M3 report](./docs/m3-report.md). The pilots did not transfer roles to names outside training, so M3-07 studies generalization to unfamiliar words before M4.
4. **M4, full comparison (on hold).** Train both versions at both sizes with three random seeds. Compare checkpoints at 10 million and 30 million processed tokens.
5. **Test on unseen cases.** Use 300 groups, including 100 written by people outside the template process. Remove the passage, swap names and rephrase questions to check for shortcuts.

The first targets are a correct, stable interpretation in **80% of groups** and three correct answers in **75% of groups**. When the evidence is incomplete, the model should give a definite yes or no in **at most 5%** of cases.

## Where this could lead

If the pilot succeeds, we will freeze the model weights and supply facts from an external source. A farm record could then help answer a new question.

> Did the team irrigate Field 7 before harvesting it?

We can compare a record selected by a person with one found by a search tool. If the model answers correctly only with the first record, we know where to start looking for the error.

Language and world knowledge overlap. Our goal is to report the **smallest model and training budget we tested that met the targets**, along with examples of where it still needed help.
