# Linguistic Core Model (LCM) - Architecture

**Status:** Proposed design for the first English prototype

[Project overview](./README.md) - [Six-week work plan](./Linguistic-Core-Model-Work-Plan.md)

## 1. What we want to measure

Can a small Transformer understand a question about an unfamiliar subject and recognize when the evidence is incomplete?

LCM will train from scratch on short English messages. It will produce two outputs that we can score independently. The first describes what the speaker wants to know. The second answers the question using the supplied passage.

The first experiment tests whether direct feedback on **intent, roles, references and logical relations** helps a small encoder handle new names and sentence patterns. We will also compare two model sizes and two training budgets. The results will tell us which tested configuration meets the targets for these tasks. Everyday English carries some world knowledge, so this experiment cannot establish a complete separation between language and knowledge.

## 2. One question, two outputs

> Did Shakespeare write *Hamlet* before he wrote *Macbeth*?

A reader can identify the two events and resolve "he" to Shakespeare without knowing the dates. To measure this ability, we give the model a task tag, an optional passage and the question. We run each task separately.

| Task | Expected behavior with no passage |
|---|---|
| `<PARSE>` | Identify the author, works, actions and time relation. |
| `<ANSWER>` | Say that the available evidence does not establish the order. |

The decoder writes a short sequence in a fixed field order for `<PARSE>`.

```text
CHECK_ORDER | Shakespeare | write | Hamlet | Shakespeare | write | Macbeth | BEFORE
```

The application converts that sequence into named fields. It adds `evidence_status` from the separate answer. The combined result below is an example of the interface.

```json
{
  "intent": "CHECK_TEMPORAL_ORDER",
  "subject": "Shakespeare",
  "events": [
    {"id": "E1", "action": "write", "object": "Hamlet"},
    {"id": "E2", "action": "write", "object": "Macbeth"}
  ],
  "reference_resolution": {"he": "Shakespeare"},
  "relation": {"type": "BEFORE", "source": "E1", "target": "E2"},
  "evidence_status": "INSUFFICIENT"
}
```

The example uses a display rule that maps `CHECK_ORDER` to `CHECK_TEMPORAL_ORDER`. Here the second actor fills the pronoun position in the original question. The scorer checks the predicted actors and relation directly. It excludes the evidence status from the interpretation score.

For a clear question with missing facts, the answer is `UNKNOWN`. For an ambiguous question, the model should ask for clarification (`CLARIFY`). A wrong answer can coexist with a correct interpretation. We keep both results.

## 3. Model design

Use native PyTorch so we can inspect intermediate states, change the training objective and keep the two model versions comparable.

```mermaid
flowchart TD
    Q["Question and task tag"] --> T["Shared tokenizer"]
    P["Optional passage"] --> T
    T --> E["English encoder"]
    E --> H["Final two encoder layers"]
    H --> D["Shared decoder"]
    H -.-> A["Auxiliary heads in B"]
    D --> M["PARSE"]
    D --> R["ANSWER"]
    M --> S["Meaning score"]
    R --> V["Evidence score"]
    A --> L["Extra training loss"]
```

The model uses one encoder. Its final two layers count toward the encoder total. The dashed branch runs during training for version B. Both versions use the same decoder interface at evaluation time.

### Encoder and decoder

- **Tokenizer.** Train a byte-level BPE tokenizer on the training split with Hugging Face Tokenizers. Include special tokens in the 8,192-token vocabulary. Start with `<PAD>`, `<BOS>`, `<EOS>`, `<MASK>`, `<CONTEXT>`, `<QUESTION>`, `<PARSE>`, `<ANSWER>`, `<UNKNOWN>` and `<CLARIFY>`.
- **Encoder.** Add positional information to token embeddings. Use bidirectional self-attention, feed-forward layers, residual connections and layer normalization. Mask padding and keep the last two layers accessible.
- **Auxiliary heads.** Predict intent and relation types with classifiers. For people, objects and references, predict the start and end of a phrase in the input. This gives the model a way to point to an unfamiliar name.
- **Decoder.** Use causal self-attention and cross-attention to the final encoder states. Share the token embedding weights with the encoder and output projection. The decoder receives the task through the encoded input. Each mode runs without the other mode's answer.

| Setting | Pilot | Reference |
|---|---:|---:|
| Approximate parameters | 7.3 million | 46.1 million |
| Encoder layers | 4 | 8 |
| Decoder layers | 2 | 4 |
| Hidden size | 256 | 512 |
| Attention heads per layer | 4 | 8 |
| Feed-forward size | 1,024 | 2,048 |
| Maximum input tokens | 256 | 256 |
| Maximum output tokens | 64 | 64 |

Log the exact parameter count for each build. The estimates cover the main Transformer weights and shared embeddings. The application formats the full JSON outside the model, keeping the decoder target short.

### Baseline and experimental model

| Version | Training objective |
|---|---|
| A - Baseline | The decoder restores text, interprets messages and answers questions. |
| B - Linguistic Core | The decoder learns the same tasks. The encoder also receives feedback from the auxiliary heads. |

Let $L_{dec}$ be the decoder's token loss, excluding padding. Let $L_{aux}$ be the mean loss across heads with labels in the current batch. Set it to zero when there are no labels.

$$
L_A = L_{dec}
\qquad
L_B = L_{dec} + 0.2\,L_{aux}
$$

The first comparison uses one shared weight for the auxiliary tasks. Later experiments can vary each weight separately to find out which tasks help.

$$
L = \lambda_1 L_{dec} + \lambda_2 L_{intent} + \lambda_3 L_{semantic} + \lambda_4 L_{logic} + \lambda_5 L_{reference}
$$

Here, semantic labels describe who did what to whom. Logic labels cover negation, conditions, time and cause. Reference labels connect expressions such as "he" to the person they refer to. Tune weights on development data and freeze them before the final test.

## 4. Software stack

| Area | Proposed tools | Responsibility |
|---|---|---|
| Runtime | Ubuntu 26.04, Python 3.12, uv | Manage the environment and pin packages in `uv.lock`. |
| Model and training | PyTorch 2.x with NVIDIA CUDA | Build layers, compute gradients and run AdamW. |
| Tokenization | Hugging Face Tokenizers | Train BPE, preserve text offsets and export the vocabulary. |
| Data | NumPy, Polars, PyArrow | Generate examples and prepare JSONL and Parquet files. |
| Validation and configuration | Pydantic, PyYAML | Check records and experiment settings before training. |
| Evaluation | Project-specific scorers, pytest | Test interpretation, evidence use and scoring rules. |
| Monitoring | TensorBoard | Compare losses, task scores, throughput and memory use. |
| Model files | Safetensors and PyTorch checkpoints | Export weights and preserve the state needed to resume training. |
| Source control | Git and GitHub | Version code, tests, configurations and dataset manifests. |

The ten proposed direct Python dependencies for the first prototype are listed below. Use `pyproject.toml` to declare them and commit the lockfile after testing the selected CUDA build.

```text
torch
tokenizers
numpy
polars
pyarrow
pydantic
pyyaml
tensorboard
safetensors
pytest
```

**What LCM owns.** Implement the event generator, meaning format, model assembly, prediction heads, training loop, loss functions, evaluation rules and tests for dependence on outside knowledge. Use PyTorch for tensor operations, attention primitives, automatic differentiation and optimizers.

**Optional tools.** Use JupyterLab, Matplotlib, Seaborn and scikit-learn for exploratory analysis. Hugging Face Transformers can provide a later comparison model. FastAPI, Gradio and Docker can support an API, an interactive demo and a reproducible runtime once the command-line workflow works.

## 5. Data and evaluation

**Build the scorer first.** Start with 100 reviewed examples. Test it with hand-written predictions, including a correct interpretation paired with a wrong answer. This checks whether the scores measure different skills before we spend GPU time.

Generate a small event record first. Use it to derive the passage, the question and the answer key. Store each case with its ID, group ID, skill, input text and targets. Keep IDs, hidden events and target labels out of the model input.

| Share of processed tokens | Training task | Example source |
|---|---|---|
| 40% | Restore missing text | Short stories and original dialogue |
| 30% | Extract meaning | Questions, requests and statements with labels |
| 30% | Answer from a passage | Event records with controlled changes to the facts |

Split event families before generating variations. Keep every variation in the same split. Train the tokenizer on training text only. Count both input and target tokens, excluding padding. Record unique examples separately from repeated training passes.

### Test for shortcuts

Use fictional names and titles in the main test. Keep the question fixed and change only the evidence.

> Did Mira write *The Blue Gate* before she moved to Lorn?

| Passage | Expected answer |
|---|---|
| Mira wrote *The Blue Gate*. Later, she moved to Lorn. | `YES` |
| Mira moved to Lorn. Later, she wrote *The Blue Gate*. | `NO` |
| Mira wrote *The Blue Gate*. She also moved to Lorn. | `UNKNOWN` |

Count a group as correct only when all three answers are right. Score the meaning separately across those same passages. Repeat with the passage removed, the names changed and the question rephrased. An invalid output counts as an error.

The final test has 300 groups. Reserve 100 for new names, 100 for new combinations of familiar patterns and 100 for examples written by people outside the template process. Add 200 short messages and 50 checks each for negation, conditions and cause.

| Measure | Proposed target |
|---|---:|
| Correct intent on the 200 messages | At least 90% |
| All required meaning fields correct on clear messages | At least 80% |
| Correct interpretation across all three passages | At least 80% of groups |
| All three answers correct | At least 75% of groups |
| Definite answers when the order is unknown | At most 5% |
| All three answers correct on human-written cases | At least 65% of those groups |

These are targets. Report the mean, range and individual scores across seeds. Use development scores to select the smallest qualifying model and earliest qualifying checkpoint. Confirm that choice once on the final test.

## 6. Training on two RTX 3070 cards

Run one independent experiment per 8 GB GPU. For the first pair, train A on GPU 0 and B on GPU 1. One card uses a PCIe x1 riser. Separate runs avoid exchanging gradients across that link. Each model must fit on its own card.

Use the same examples, order, initial weights for shared layers, tokenizer and token budget within each pair. Repeat with three seeds. Two sizes, two versions and three seeds give **12 runs**. Save checkpoints at 10 million and 30 million processed tokens within each run, for a total of 360 million processed tokens.

The following YAML shows the proposed starting settings for version B. Measure memory use and speed before committing to the full run.

```yaml
model:
  size: pilot
  version: B
  auxiliary_loss_weight: 0.2
training:
  optimizer: AdamW
  schedule: cosine
  warmup_fraction: 0.05
  max_gradient_norm: 1.0
  microbatch_examples: 8
  target_tokens_per_update: 4096
  checkpoint_tokens: [10000000, 30000000]
  precision: auto
```

1. Check that the pilot can learn the 100 reviewed training examples. Keep these examples out of the final test.
2. Use PyTorch automatic mixed precision. Try BF16 after checking native support on each device. Use FP16 with gradient scaling as the fallback.
3. Measure tokens per second and peak GPU memory over 500 updates for each size. Reduce the microbatch if needed. Accumulate gradients until the batch contains about 4,096 non-padding tokens.
4. Log the code revision, data version, tokenizer, full configuration, seed and hardware with each run. Keep model weights, optimizer and scheduler state, random generator states, data position and token count in the resume checkpoint. Include gradient scaler state when used.
5. Export the selected weights, tokenizer and model configuration together. Store training logs and large checkpoints outside Git.

## 7. Repository layout and command line

The paths and commands below describe the planned implementation.

| Path | Contents |
|---|---|
| `pyproject.toml`, `uv.lock` | Python package, dependencies and CLI entry point |
| `configs/` | `pilot.yaml`, `reference.yaml` and shared `training.yaml` |
| `src/lcm/tokenizer/` | Vocabulary training, special tokens and text alignment |
| `src/lcm/datasets/`, `src/lcm/generators/` | Event records, text generation, split rules and data loaders |
| `src/lcm/model/` | `embeddings.py`, `attention.py`, `encoder.py`, `decoder.py`, `semantic_heads.py` and `transformer.py` |
| `src/lcm/training/` | `trainer.py`, `losses.py` and `checkpoint.py` |
| `src/lcm/evaluation/` | Field checks, group metrics and error reports |
| `src/lcm/inference/`, `src/lcm/cli/` | Decoding, output validation and commands |
| `tests/`, `benchmarks/` | Unit tests, reviewed fixtures and evaluation protocols |
| `experiments/`, `notebooks/` | Run definitions and analysis |
| `docs/`, `scripts/` | Design notes and repeatable tasks |
| `Makefile`, `Dockerfile` | Optional shortcuts and container build |

The CLI should support the full experiment without requiring a notebook.

```bash
lcm dataset generate
lcm tokenizer train
lcm model inspect
lcm train --config configs/pilot.yaml
lcm evaluate
lcm compare
lcm infer
```

Reserve `lcm serve` for the later API. The first demo should show the input, predicted meaning, answer and scores for all three passages side by side.

## 8. External knowledge and later integrations

After the core meets the targets, freeze its weights and test it with a new domain.

> Did the team irrigate Field 7 before harvesting it?

Run the same question with no record, a passage selected by a person and a passage returned by a lookup table. Then reverse the order of the recorded events. Comparing these cases helps identify whether an error came from the selected evidence or from the model's interpretation.

A lookup table is enough for this first test. Consider PostgreSQL, vector search, retrieval-augmented generation, LangChain or LlamaIndex if finding evidence becomes a separate research goal. Java and Spring Boot can consume the inference API later. Agents, LoRA, QLoRA, DeepSpeed, Ollama and Kubernetes are outside the initial experiment.

## Implementation references

- [PyTorch encoder layers](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) and [decoder layers](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerDecoderLayer.html)
- [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/main/en/quicktour)
- [PyTorch automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html) and [BF16 support check](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html)
- [PyTorch distributed data parallelism](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [PyTorch and TensorBoard](https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)
- [Using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)
