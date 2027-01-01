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

With seed 0 on one RTX 3070, A and B started from the same shared weights and the same example order. Both reproduced all 100 targets after reload in 200 updates and 892,562 processed tokens. At the last update, the auxiliary loss of B was 0.0008.
