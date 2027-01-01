# M3 data package

Version 0.1, implemented in `src/lcm/datasets/package.py` and the `lcm package` command.

```bash
uv run lcm generate --seed 13 --output reports/m2
uv run lcm corpus --output data/corpus
uv run lcm tokenizer --corpus data/corpus --cases reports/m2 --output data/tokenizer
uv run lcm package --corpus data/corpus --cases reports/m2 --tokenizer data/tokenizer --output data/m3 --seed 13
```

The last command takes about 25 seconds on CPU and needs no network. It writes to `data/m3`, which stays out of Git. The same inputs and seed give byte-identical files. The manifest records the sha256 of every input and output, so two builds can be compared with `diff`.

## Files

| File | Contents |
|---|---|
| `train.jsonl`, `dev.jsonl` | One example per line: `id`, `task`, `source`, `input`, `target` and `tokens` (input, target) |
| `memorization.jsonl` | The 100 training examples for the first M3 test: 40 restoration, 30 PARSE, 30 ANSWER. PARSE is taken in turn from each intent and ANSWER from each label, so CLARIFY is covered (10 per intent; 8 CLARIFY, 8 NO, 7 UNKNOWN, 7 YES on the first run) |
| `samples.json` | The first 4 batches of 8 examples of the training order, with token IDs |
| `tokenizer.json` | A copy of the tokenizer the counts were made with |
| `manifest.json` | Inputs, counts, dropped examples, mix plan, memorization IDs, audit, checks and output hashes |

Only `input` goes into the model. `id` and `source` (the story or case ID) stay in the record. Development cases from `M2-Development-Controls.jsonl`, the M1 cases and the second-writer cases are not in either file. There is no final test data yet; it will be built separately.

## Examples

| Task | Input | Target |
|---|---|---|
| RESTORE | `<CONTEXT> ` and a story passage with short phrases replaced by `<MASK>` | The hidden phrases in order, separated by ` <MASK> ` |
| PARSE | `model_input(case, "PARSE")`, the same text the scorer uses | The meaning |
| ANSWER | `model_input(case, "ANSWER")` | YES, NO, UNKNOWN or CLARIFY |

Restoration passages are runs of whole sentences of at most 192 tokens. A long story is cut into passages of about equal length, so it does not leave a short tail. One phrase of 1 to 4 words is hidden for every 20 words. Phrases never touch each other and never cross a line break. The phrases depend only on the seed and the story ID.

The target token count includes the `<EOS>` the decoder must produce. In `samples.json` the target IDs end with `<EOS>`; the decoder input is `<BOS>` followed by the target IDs without the last one. Padding is never counted.

## Training mix

The training order is the same for A and B. Each next example comes from the task that is furthest below its share of processed tokens: 40% RESTORE, 30% PARSE and 30% ANSWER. Each task goes through its own examples in a new shuffle on every pass. `mix_stream` in `package.py` produces the order from the seed and the examples alone.

The manifest separates stored examples, distinct texts (with hidden phrases put back) and tokens per pass, and gives the share of decoder target positions, `<EOS>` included, that the plan leaves to each task. For a run of 30 million processed tokens:

| Task | Stored examples | Distinct texts | Tokens per pass | Planned tokens | Passes | Share of target tokens |
|---|---:|---:|---:|---:|---:|---:|
| RESTORE | 83,310 | 83,301 | 13,756,563 | 12,000,000 | 0.87 | 31.8% |
| PARSE | 1,280 | 1,280 | 52,714 | 9,000,000 | 170.73 | 57.4% |
| ANSWER | 1,280 | 1,280 | 36,032 | 9,000,000 | 249.78 | 10.8% |

The generated cases are small, so the model sees each one more than 150 times. More families lower the number of passes without changing the mix or the frozen dev set. PARSE gets more than half of the target positions and ANSWER a tenth, so log the loss and accuracy of each task separately in M3.

`train.jsonl` lists all restoration examples first. Train with the order from `mix_stream`, never by reading the file from the top.

`unseen_target_tokens` lists the tokens of dev PARSE and ANSWER targets that no training target contains, with the number of examples that need each one. On the first run it is the token `da` of the dev name Hedda, in 35 of 320 dev PARSE targets. Report that slice separately in M3.

## Checks

The build writes the manifest, then exits with code 2 if `forbidden` is not empty. A loader must refuse a package whose manifest lists failures. It checks:

- Train and dev each have RESTORE, PARSE and ANSWER examples, and the memorization set has exactly 40, 30 and 30.
- The split audit of the cases again, with the protected development files and the reserved names, phrases and verb and object pairs.
- The dev case files match the hashes in `--frozen`, by default `benchmarks/m2/dev-frozen.json`. The manifest records the frozen `dev_version`.
- No training restoration passage shows a reserved verb and object pair, by the same lexical screen as `lcm corpus`.
- Every case example fits 256 input and 64 target tokens. A restoration passage over the limit is dropped and counted (1 in train and 1 in dev on the first run).
- No input shows its case ID, group ID or meaning label. Every restoration input has one `<MASK>` per target phrase.
- No text is shared between train and dev, with hidden phrases put back. Dev passages identical to a training passage are dropped and counted (3 on the first run).
- The M1 benchmark still gives `benchmarks/m1/expected_report.json`.
- Copies of the reference labels score 100% on the train, dev and protected cases, and on every paired score of train and dev. This checks the software, not the English.
- Each action family gives 3 object pairs, 1 person pair and 1 object contrast. A manifest row missing its kind would drop a pair from the score, so the build fails when a total differs.

The keyword rule is scored again on the same files for reference. Its intent scores are 1,236/1,280 on train, 311/320 on dev, 90/90 on M1, 7/11 on the controls and 18/22 on the second writer. Its meaning score is 0 on all of them.

The tests build a package from a few short stories written in the tests, so CI never downloads the corpus.
