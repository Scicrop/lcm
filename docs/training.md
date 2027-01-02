# Model and training

This page describes the first neural model of the LCM and the memorization check of M3-01. The code is in `src/lcm/model/transformer.py` and `src/lcm/training/`.

## Model

The model is an encoder-decoder Transformer built from PyTorch encoder and decoder layers.

| Setting | Pilot | Reference |
|---|---:|---:|
| Encoder layers | 4 | 8 |
| Decoder layers | 2 | 4 |
| Width | 256 | 512 |
| Attention heads | 4 | 8 |
| Feed-forward width | 1,024 | 2,048 |
| Input and target tokens | 256 and 64 | 256 and 64 |

- One token table serves as the encoder input, the decoder input and the output projection. The pilot has 7,446,016 parameters with the 8,192-entry tokenizer. The work plan's 7.3 million leaves out biases, normalization and positions.
- Layers normalize before attention and feed-forward, and a final normalization closes the encoder and the decoder. Positions are learned. Dropout is 0.1.
- The encoder ignores padded inputs. The decoder sees only earlier target tokens. Padding follows the target, so the causal mask keeps it away from real positions.

## Training

- Only the `input` text of an example reaches the encoder. The decoder reads `<BOS>` and the target shifted by one.
- The loss is the cross-entropy over every target token, including the final `<EOS>`. Padding is excluded.
- An optimizer update gathers microbatches of 8 examples until they hold 4,096 processed tokens, counted as input plus target tokens without padding. The gradient is the mean over the target tokens of the update.
- The optimizer is AdamW with betas 0.9 and 0.98. Weight decay is 0.01 on matrices only, and gradients are clipped at norm 1.0. The learning rate warms up over the first 5% of updates, then follows a cosine decay to zero.
- On a GPU, training uses BF16 autocast where the card supports it, and FP16 with gradient scaling otherwise. On CPU it runs in full precision.
- With FP16, the scaler skips the optimizer step when the gradients overflow. A skipped step is counted apart and does not advance the learning rate schedule. The update count still includes it, so the stream, the logs and the checkpoints keep one boundary per step.
- The peak learning rate of 1e-3 and the dropout of 0.1 are settings for the memorization check. The settings of the full training runs are fixed separately before M4.
- PyTorch is in the default `train` dependency group, with CUDA wheels from PyPI. CI installs the CPU build of the same locked version, and the tests run on CPU.

## Memorization check

```bash
uv run lcm memorize --package data/m3 --output runs/m3-01-a-seed0 --seed 0 --device cuda:1
```

The command builds the model from scratch and trains it on `memorization.jsonl`. It stops when greedy generation reproduces all 100 targets, or after `--max-updates` updates. It then saves the model, reloads it and generates again. Generation starts from `<BOS>` alone, with no reference tokens supplied, and compares token IDs through `<EOS>` within 64 tokens. `<MASK>` separators in restoration targets are single tokens, so they are compared like any other token.

Before training, the loader checks the package and the sample independently.

- The manifest must have an empty list of failed checks and hashes for exactly the five package outputs.
- Each file must match its recorded hash.
- The sample must contain 100 distinct IDs in manifest order, with 40 RESTORE, 30 PARSE and 30 ANSWER examples.
- Each sample row must match the full training row for that ID.

It writes `model.pt` and `report.json` to a new directory under `runs/`, which Git ignores. The report records:
- the package hashes, the code revision and the software versions;
- the model and training settings, the seed and the first-pass example order;
- the number of updates and processed tokens, and the loss and exact matches at each check;
- the exact matches by task after reload, with every failure decoded.

## First result

On one RTX 3070, the pilot with seed 0 reproduced all 100 targets after reload: RESTORE 40/40, PARSE 30/30 and ANSWER 30/30. It took 250 updates and 1,114,700 processed tokens, in about 30 seconds.

A second run with the same seed needed 200 updates. GPU kernels do not add numbers in a fixed order, so runs with one seed are close but not identical. M3-04 makes the training stream repeatable and tests resumption on CPU.

## Auxiliary targets of Model B

Model B adds heads on the final two encoder layers. `src/lcm/training/targets.py` derives their targets from a PARSE example, reading only its input text and its target. The targets stay on the loss side of training and never enter the model input.

| Head | Kind | Label |
|---|---|---|
| `intent` | Class | CHECK_ORDER, CHECK_ACTION or REQUEST_ACTION |
| `relation` | Class | BEFORE or AFTER, as written. The scorer rewrites AFTER as BEFORE; training does not |
| `polarity` | Class | POSITIVE or NEGATIVE |
| `actor`, `object`, `recipient` | Span | First and last input token of the field. In CHECK_ORDER, the first event written |
| `second_actor`, `second_object` | Span | The second event of CHECK_ORDER |

A span is active only when its value has a unique place in the input:
- the value is looked up in the question first;
- when the question does not name it, as with a pronoun, the value is looked up in the passage, so a pronoun points to the name it refers to;
- the span is skipped when the value is named twice where it is looked up, appears nowhere, or does not start and end on token boundaries;
- the addressee YOU and empty fields have no span.

RESTORE and ANSWER examples have no auxiliary targets, so a CLARIFY answer never gets a meaning.

```bash
uv run lcm targets --package data/m3 --output reports/m3/targets.json
```

On the training set of the package, the 1,280 PARSE examples give:

| Head | Active | Skipped |
|---|---:|---|
| `intent` | 1,280 | none |
| `relation` | 480 | 800 not in the intent |
| `polarity` | 800 | 480 not in the intent |
| `actor` | 1,160 | 120 addressee YOU |
| `object` | 1,280 | none |
| `recipient` | 240 | 560 empty, 480 not in the intent |
| `second_actor`, `second_object` | 480 each | 800 not in the intent |

Every active span decodes to its field value. 2,920 spans point into the question and 720 into the passage. No span is skipped for a repeated or missing mention; the tests cover those cases with hand-written examples.

## Model B

`src/lcm/model/semantic_heads.py` holds the heads. They read the outputs of the final two encoder layers, joined and normalized:
- each classifier reads the mean over the real input tokens;
- each span head scores every input token as the first and the last token of its field, and padded tokens never win.

The heads add 9,745 parameters to the pilot, for 7,455,761 in all. They are built after the shared layers, so A and B built from one seed start from the same shared weights. The report records a hash of those weights as `initial_shared_weights`. The decoder never sees the predictions of the heads, and generation uses the decoder alone.

The loss of B is `L_B = L_dec + 0.2 * L_aux`:
- `L_dec` is the decoder loss of A, the mean per target token of the update;
- `L_aux` is the mean over the heads with at least one label in the update of each head's mean loss over its labeled examples;
- a span example scores the mean of its first and last token losses;
- `L_aux` is zero when no head has a label, as in an update of RESTORE and ANSWER examples only.

```bash
uv run lcm memorize --package data/m3 --output runs/m3-03-b-seed0 --version B --seed 0 --device cuda:1
```

For B, the report adds the auxiliary parameter count and the coverage of each head on the 100 examples. At each check, the history records the decoder loss by task, and the loss and the number of labeled examples of each head.

The tests check five properties:
- with weight 0, B gives the decoder logits, the loss and the shared gradients of A;
- active heads send gradients into the encoder and not into the decoder;
- unlabeled examples change nothing;
- `L_aux` follows the definition above;
- A and B from one seed start from the same weights and example order.

### M3-03 paired memorization results

The official runs used [commit 01c5b67](https://github.com/Scicrop/lcm/commit/01c5b67e1341675cb9edaa6c360af6b6c132314e) with no tracked changes, model seed 0, data seed 13 and BF16 training on an RTX 3070. Both reports record the same initial shared weights hash, five package hashes and first-pass order.

Each pilot generated all 100 targets exactly after reloading its own saved weights. Both scored 40/40 on RESTORE, 30/30 on PARSE and 30/30 on ANSWER. We checked every 50 updates and stopped each run at its first recorded 100/100.

| Update | Processed tokens | A exact | B exact | B auxiliary loss |
|---:|---:|---:|---:|---:|
| 50 | 222,558 | 0 | 0 | 0.140400 |
| 100 | 445,595 | 31 | 33 | 0.004981 |
| 150 | 668,852 | 95 | 97 | 0.001181 |
| 200 | 892,562 | 100 | 99 | 0.008949 |
| 250 | 1,114,700 | Stopped | 99 | 0.001542 |
| 300 | 1,338,127 | Stopped | 100 | 0.000499 |

Update 200 is the last shared check. The losses below cover the training microbatches in that update. Exact matches above cover all 100 examples generated from `<BOS>`.

| Decoder loss at update 200 | A | B |
|---|---:|---:|
| RESTORE | 0.085839 | 0.079812 |
| PARSE | 0.038512 | 0.033131 |
| ANSWER | 0.016946 | 0.012292 |
| All target tokens | 0.067055 | 0.061297 |

All eight heads had labels at every logged update. Coverage counts how many of the 30 PARSE examples supply a label for each head. Each loss uses just the labeled examples in that update.

| Head | Coverage | Loss at 50 | Loss at 200 | Loss at 300 |
|---|---:|---:|---:|---:|
| `intent` | 30/30 | 0.109361 | 0.000906 | 0.001306 |
| `relation` | 10/30 | 0.126985 | 0.000975 | 0.000249 |
| `polarity` | 20/30 | 0.078911 | 0.000096 | 0.000408 |
| `actor` | 20/30 | 0.277678 | 0.000501 | 0.001026 |
| `object` | 30/30 | 0.327689 | 0.000666 | 0.000029 |
| `recipient` | 12/30 | 0.018441 | 0.000152 | 0.000017 |
| `second_actor` | 10/30 | 0.039168 | 0.051563 | 0.000903 |
| `second_object` | 10/30 | 0.144968 | 0.016733 | 0.000055 |

In an earlier run with local changes, both pilots reached 100/100 at update 200. The stopping point varied across runs. This check establishes memorization. Comparing generalization requires evaluation on unseen examples at matched token budgets.

## Training stream and resumption

`lcm train` trains A or B on the full training set of a package. The order comes from `mix_stream` with the data seed of the package (13), kept apart from the model seed. Microbatches are runs of 8 consecutive examples of the stream.

- **Sample check.** The file `samples.json` must contain exactly 4 batches of 8 examples. Before training, the command checks all example IDs, input token IDs and target token IDs against the stream.
- **Updates.** An optimizer update gathers microbatches until they hold 4,096 processed tokens. Processed tokens count input and target tokens without padding, with the target `<EOS>` included.
- **Mix.** The mix is tracked by task: processed examples, distinct examples, repeats, input and target tokens, and their share of processed tokens.
- **Running hash.** A running SHA-256 hash covers every processed example ID and every update boundary. It goes into each log row and each checkpoint.
- **Learning rate.** The cosine schedule spans `ceil(budget / 4096)` updates.

```bash
uv run lcm train --package data/m3 --output runs/pilot-a-seed0 --version A --seed 0 --device cuda:1
uv run lcm train --package data/m3 --output runs/pilot-b-seed0 --version B --seed 0 --device cuda:1
uv run lcm pair runs/pilot-a-seed0 runs/pilot-b-seed0
```

The run ends at the last value of `--checkpoints`, which defaults to 10 and 30 million processed tokens. At the first update boundary past each value, the command saves `checkpoint-<tokens>.pt` and adds a log row with the mix. Every `--save-every` updates, and when the run stops, it saves `last.pt`.

A checkpoint holds the model in the layout `load_model` reads, plus:
- the optimizer, scheduler and gradient scaler state;
- the update and token counters;
- the stream position, counters and running hash;
- the CPU and CUDA random states;
- the settings.

`--resume` continues a run from `last.pt`. It checks the package, configuration, seeds and precision. It uses the recorded example lengths to replay the stream and recompute its hash, including the update boundaries. The position, task counts, hash, update count and token count must match the saved state. Only then does it drop any log rows written after the save.

`lcm pair` checks a completed A run and a completed B run in either order. Keep the same logging interval for both runs and keep the numbered checkpoint files beside the logs.

- The runs must share the initial weights of the common layers, model size, training settings, seeds, precision, package and checkpoint schedule.
- The logs must match in order on update number, token count, stream hash and checkpoint threshold. One update can cross several thresholds.
- Every planned checkpoint must appear once. For each file, the command checks the saved settings against `run.json` and the update number, token count and stream hash against the log. Learned weights and losses can differ.

The CPU tests use small token budgets in place of 10M and 30M. For each version, a run stopped after 3 updates and resumed must match the uninterrupted run in counters, stream hash, logs and checkpoint weights. Tests also check the next batch, independence from the model seed and rejection of inconsistent saved state or incomplete pairs.

On the real package, short A and B runs with checkpoints at 200,000 and 400,000 tokens took 93 updates and 400,857 processed tokens each. The original log comparison passed. The mix came out at 40.0, 30.0 and 30.0% of processed tokens. An A run stopped at update 30 and resumed ended with the same stream hash as the uninterrupted run.

## Speed and memory

`lcm profile` measures one model on the training stream of a package, from fresh weights:
- it runs 20 warmup updates, resets the peak memory counters and times the next 500 completed optimizer updates;
- the timing includes data loading and training, with CUDA synchronized at both ends, and excludes the log and the final `last.pt`, written afterwards;
- the learning rate follows the schedule of a full 30M-token run;
- steps the FP16 scaler skips are counted apart and do not count toward the 500.

`profile.json` records the device and its PCI bus, the Python, PyTorch, CUDA, cuDNN and driver versions, the precision, the microbatch, the mean number of microbatches per update, processed tokens per second, peak allocated and reserved GPU memory, skipped steps, and the mean losses by task over the first and last 50 timed updates. The estimate for a full run is `30,000,000 / tokens_per_second / 3,600` hours. A configuration that runs out of memory gets a report with `fits` false. Rerun both members of the pair with a smaller `--microbatch`; the update keeps 4,096 processed tokens.

The precision check runs on the requested CUDA device. The environment records both `bf16_supported` (including emulation) and `bf16_native`. Training uses BF16 only with native support.

The profile records the initial shared weights hash, final stream hash, warmup and total tokens, and skipped steps in warmup and timing separately. The timing includes all attempts and their processed tokens. Loss windows use only completed updates. A skipped attempt has a log row with its number, token count and skip flag.

`lcm profiles` calculates the total from the reported speeds before rounding. It labels incomplete sets as subtotals. Use `--strict` for the M4 estimate. It requires one successful 500-update profile of each configuration from a common clean revision and package, with matching GPU bus, training settings, initial shared weights hash and stream within each pair. GPU-hours cover training. Elapsed time depends on the assignment to the cards, concurrent speed and time spent on checkpoints and evaluation.

Run all four profiles one at a time on the same card. Keep the two pilot checkpoints from this directory for the diagnostic evaluation.

```bash
(
    set -e
    mkdir -p runs
    out=$(mktemp -d "runs/m3-05-$(git rev-parse --short HEAD)-XXXXXXXX")
    for size in pilot reference; do
        for version in A B; do
            uv run --locked lcm profile --package data/m3 --output "$out/$size-$version" \
                --size "$size" --version "$version" --seed 0 --device cuda:1
        done
    done
    uv run --locked lcm profiles --strict "$out/pilot-A" "$out/pilot-B" "$out/reference-A" "$out/reference-B"
)
```

### M3-05 results

Official profiles at revision `f8a9aa7`, with no local changes. All four ran one at a time on `cuda:1`, an RTX 3070 with 8 GB at PCI bus `0000:07:00.0`. The software was PyTorch 2.16.0+cu132, CUDA 13.2, cuDNN 92801 and driver 595.112.13. Both cards support BF16 natively. Every profile used model seed 0, data seed 13, BF16, 8 examples per microbatch, and 20 warmup updates followed by 500 timed updates. The timed updates averaged 10.94 microbatches and processed 2,148,831 tokens. No step was skipped.

| Configuration | Parameters | Tokens per second | Peak allocated | Peak reserved | Hours for 30M |
|---|---:|---:|---:|---:|---:|
| Pilot A | 7,446,016 | 30,043 | 252 MiB | 300 MiB | 0.28 |
| Pilot B | 7,455,761 | 24,257 | 256 MiB | 310 MiB | 0.34 |
| Reference A | 46,395,392 | 14,319 | 1,185 MiB | 1,302 MiB | 0.58 |
| Reference B | 46,414,865 | 12,888 | 1,194 MiB | 1,324 MiB | 0.65 |

- `lcm profiles --strict` accepted the matrix: 1.85 hours for one seed and 5.55 GPU-hours for the three seeds of M4. Elapsed time is lower with one job per card.
- Within each size, A and B shared the initial shared weights hash and ended with the same stream hash.
- Every configuration fits with 8 examples per microbatch. The largest peak, 1,324 MiB reserved, is about 17% of the card.
- B is 19% slower than A at the pilot size and 10% slower at the reference size. The extra time for 30M tokens is about 4 minutes at both sizes.
- The GPUs were 40 to 47% busy during the pilot runs. The small models seem limited by the host, not by the card. Speed work waits until after M4.

Mean losses over the last 50 timed updates:

| Configuration | RESTORE | PARSE | ANSWER | Auxiliary |
|---|---:|---:|---:|---:|
| Pilot A | 3.733 | 0.046 | 0.188 | |
| Pilot B | 3.731 | 0.056 | 0.178 | 0.026 |
| Reference A | 3.720 | 0.049 | 0.192 | |
| Reference B | 3.704 | 0.045 | 0.203 | 0.023 |

After about 2.2M processed tokens, the model has seen the PARSE and ANSWER examples many times and only a small part of the restoration stories. Low training loss on PARSE and ANSWER therefore says little about unseen cases. The dev evaluation of M3-06 measures that.

Both cards ran together in a short check, with one pilot A job per card and 200 timed updates each. The check ran with local changes made before revision `87df24b`. Each card ran at about 28,700 tokens per second, against about 30,000 alone, with no bus errors on the x1 link of `cuda:0`.

The two pilot `last.pt` files of the official profiles are the starting point of M3-06.

## Segmentation variants (M3-07 E1a)

E1a trains on PARSE and ANSWER inputs whose BPE segmentation varies. RESTORE examples, all targets and all evaluation keep the ordinary tokenizer. The feature is opt-in: without `--variants`, the stream, settings and hashes are those of E0.

BPE-Dropout uses the vocabulary, merges and special tokens of the package tokenizer. At each merge step it drops every candidate merge with probability p and applies the lowest-ranked one left. With p = 0 it gives the ordinary IDs and offsets; this was checked on 27,096 texts of the real package. The policy reads only the text, never the target, a name list or capitalization.

`lcm variants` writes a bank of sampled segmentations:

```bash
uv run lcm variants --package data/m3 --output runs/m3-07-e1a/bank-p010-8.jsonl --dropout 0.1 --count 8
```

- **Samples.** Every PARSE and ANSWER row gets 8 samples of its input. Each sample has its own random source, keyed by the data seed, the row ID, the side and the sample number. Natural duplicates and ordinary outcomes are kept.
- **Limit.** A sample over the 256-token input limit is stored as null. The row then reads its ordinary encoding, counted as a fallback. Targets are not sampled in E1a.
- **Header.** The first line records the settings, the hashes of `train.jsonl` and `tokenizer.json`, and a summary: fallbacks, samples equal to the ordinary encoding, distinct encodings per row, the token ratio and the fraction of person and object mentions split into more pieces than usual.
- **Reproducibility.** Writing the bank twice gives the same bytes.

`lcm train --variants <bank>` loads the bank and checks it against the package: hashes, data seed, one entry per row in ID order, 8 samples each, and every sample decoding to its input within the limit. Then:

- **Selection.** Occurrence n of a row takes a sample from a shuffled cycle of 8. The cycle is keyed by the data seed, the row ID, the side and n // 8, so each cycle uses every sample once.
- **One encoding.** The sampled IDs and offsets feed the encoder and the span targets of Model B alike.
- **Lengths.** Actual token counts drive the task mix, the update boundaries and the replay on resume.
- **Hash.** The running hash also covers the sample number and a hash of the token IDs of each sampled input.
- **Settings.** `run.json` records the bank hash, dropout, count and seed under `variants`. Resume rejects another bank or a missing one, and `lcm pair` rejects two runs with different banks.
- **Exposure.** Checkpoint log rows and the command output give the number of sampled inputs, fallbacks and distinct rows.

The bank of the real package at p = 0.10 has 2,560 rows, 20,480 samples and no fallbacks. 608 samples equal the ordinary encoding, a row has 7.93 distinct encodings on average, and sampled inputs are 23% longer. About 26% of person mentions and 26% of object mentions have more pieces than usual; with the ordinary encoding none has more than one.

The CPU tests check the equality at p = 0, text recovery and offsets under dropout, bank reproducibility and rejection of altered banks, the sampling cycles and the span targets on sampled inputs. For A and B, a run with variants stopped after 3 updates and resumed matches the uninterrupted one. A pair with a shared bank passes; a pair with another bank, or without one, fails.
