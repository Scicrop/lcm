# Linguistic Core Model (LCM)

*Work plan for a small English language model - Six-week pilot*

**Research question.** How small can a model be and still understand what someone is asking, who did what, and which facts would answer the question?

Build an English Transformer from scratch. Give it short messages and, when available, a short passage with facts. Measure how well it reads the message and how well it uses the facts. Keep these two scores separate.

**First milestone.** Build a demo that can read the same question in three different situations. Then test it on names, sentence patterns and topics that were left out of training.

## 1. Start with one question

> Did Mira write *The Blue Gate* before she moved to Lorn?

The model should recognize a question about the order of two events. It should connect "she" to Mira even when it has no facts about her life.

| What the model reads with the question | Expected answer |
|---|---|
| Mira wrote *The Blue Gate*. Later, she moved to Lorn. | Yes. |
| Mira moved to Lorn. Later, she wrote *The Blue Gate*. | No. |
| Mira wrote *The Blue Gate*. She also moved to Lorn. | I cannot tell which came first. |

The meaning of the question stays the same in all three cases. Only the evidence changes. The demo should show both outputs side by side.

| Reading the question | Expected value |
|---|---|
| What does the user want? | Check the order of events |
| Event A in the question | Mira writes *The Blue Gate* |
| Event B in the question | Mira moves to Lorn |
| Relation to check | Did A happen before B? |
| Who does "she" refer to? | Mira |

As a second check, rephrase the question as "Did Mira move to Lorn after writing *The Blue Gate*?" The wording changes, but each passage should still lead to the same answer.

Use invented people, titles and places. This lets the team change the facts without asking the model to forget a real biography. Everyday English still carries knowledge about the world. This experiment measures how much the model can do with the facts supplied in a passage.

## 2. Define the skills

Start with short, everyday English. Give each skill its own test so a high overall score cannot hide a weak area.

| Skill | Example | What to check |
|---|---|---|
| Intent | "Please send the map." / "Did you send the map?" | A request for action versus a question about an action |
| Roles | "The key was given to Jo by Lee." | Lee gave the key. Jo received it. |
| Reference | "Nina packed a cup. It was blue." | "It" means the cup. |
| Ambiguity | "Sam told Alex that they had won." | Ask who won if the passage gives no clue. |
| Negation | "Jo did not close the gate." | A claim that Jo closed it is false. |
| Conditions | "If the light is green, the gate opens. The gate opened." | The color is unknown. Other causes are possible. |
| Time and cause | "It rained after the alarm rang." | The order is known. The cause is unknown. |

Limit the first version to one or two events per question. Leave open-ended chat, web search and long documents for later.

## 3. Build the model

Use one encoder-decoder Transformer. The three parts below describe jobs we want the model to learn. The tests will show how well it learns each job.

1. **Language encoder.** Read the passage and the user message together. Mark where each starts. Let each word use the words on both sides to find its meaning.
2. **Meaning and inference.** Use the last two encoder layers to predict intent, roles and relations. Add small prediction layers, called *heads*, during training. For names and objects, predict the first and last token of the relevant phrase. This lets the model point to a new name.
3. **Decoder.** Read the encoder output and write a short result. In `PARSE` mode, return the meaning in a fixed field order. In `ANSWER` mode, return a short English answer. Run the two modes separately so we can score each one.

The last two layers are part of the encoder total. The decoder can use all the final encoder outputs. The extra heads let us test whether direct feedback on meaning helps. Other layers can also learn these skills.

| Setting | Pilot | Reference model |
|---|---:|---:|
| Encoder layers | 4 | 8 |
| Decoder layers | 2 | 4 |
| Hidden size | 256 | 512 |
| Attention heads per layer | 4 | 8 |
| Feed-forward size | 1,024 | 2,048 |
| Approximate parameters | 7.3 million | 46.1 million |

Use one English tokenizer with 8,192 word pieces. Fit it on training text only. Share the word weights across the encoder, decoder and output layer. Start with up to 256 input tokens and 64 output tokens. The estimates exclude small heads, biases and normalization. Log the exact count for each build.

## 4. Prepare the data

Count input and target tokens together. Skip padding. Use this starting mix throughout training so that the early and late checkpoints cover the same skills.

| Share | Training task | How to build it |
|---|---|---|
| 40% | Restore missing words | Hide short phrases in simple stories and everyday dialogue. Train the model to restore the text. |
| 30% | Read the message | Write short requests and questions. Label intent, participants, actions, references and relations. |
| 30% | Answer from evidence | Create a small set of events first. Generate passages and questions from those events. Compute the answer from the event record. |

Use [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) as a possible source of simple stories. Add original dialogue written by people. Record the source, version and terms of use for each collection. Leave out biographies, encyclopedias and specialist manuals in this first experiment.

For each case, save the passage, message, expected meaning, answer, skill and IDs for the case and its group. Only the passage, message and task tag go into the model.

For the Mira example, one possible target for `PARSE` is `CHECK_ORDER | Mira | write | The Blue Gate | Mira | move to | Lorn | BEFORE`. Use the same field order for every question of this type.

### Keep the final test independent

- Split the data **before** making variations. Keep every version of the same event record in one split. Reserve separate sentence patterns and invented names for testing.
- Build a smaller development set with the same types of tests. Use it to choose settings. Keep the final test closed until the settings and scoring rules are fixed.
- Build 300 final test groups like the Mira example. Use 100 with new names, 100 with new combinations of familiar patterns and 100 written by people outside the template process. Each group has three passages, for 900 answers.
- Balance the order of events in the text. Sometimes describe the later event first. Include unrelated facts and vary how evidence is missing. Check for duplicate text and have a second reader check the human examples.
- Add 200 messages for intent, roles, reference and ambiguity. Include indirect requests and informal wording. Add 50 checks each for negation, conditions and cause. Report those three scores separately.

## 5. Run a fair comparison

Train both versions below at both sizes. Use the same tokenizer, examples, order, random starting weights for shared layers and token budget within each pair.

| Version | What the model learns |
|---|---|
| A - Baseline | The decoder learns to restore text, parse messages and answer questions. |
| B - Linguistic Core | The decoder learns the same tasks. The encoder also predicts the meaning fields from the same labels. |

For B, start with the decoder loss plus 0.2 times the average loss of the extra heads. Apply the extra loss only where labels exist. Compare the two versions using **decoder outputs**. This tests the value of teaching meaning directly inside the encoder.

Save each run at **10 million and 30 million processed tokens**. Repeat with three random seeds. The full plan has 12 runs and 360 million processed tokens. Record how many unique examples each run saw. Count repeated text only once when measuring the size of the dataset.

### Local setup

- Use Python, PyTorch and two RTX 3070 cards with 8 GB each. Run one experiment per card. Each model must fit on one card.
- Start with mixed precision, AdamW and small batches. Accumulate gradients across batches to reach about 4,096 tokens per update.
- First, check that the pilot can learn 100 examples almost perfectly. Then measure speed and peak memory over 500 updates for each size. Estimate hours per run by dividing 30 million by measured tokens per second and then by 3,600.
- If memory runs out, reduce the batch size and accumulate more steps. If time is tight, finish the paired pilot runs first. Mark any missing comparisons in the report.

## 6. Decide what counts as progress

These are proposed targets for the first prototype. Set them before opening the final test. Report each seed, the average and the range.

| Measure | How to score it | Initial target |
|---|---|---:|
| Intent accuracy | Correct intent on the 200 messages | 90% |
| Meaning accuracy | All required fields correct together on clear messages | 80% |
| Stable interpretation | Correct meaning for the same question in all three passages | 80% of groups |
| Evidence use | All three answers correct in the same group | 75% of groups |
| Unsupported answers | A definite yes or no when the order is unknown | At most 5% |
| Human-written cases | All three answers correct in a human-written group | 65% of groups |

Map approved short answers to `YES`, `NO` or `UNKNOWN`. Score an invalid answer as wrong. Ignore case and extra spaces when comparing text fields. Use the answer key to check every required field. For an unclear reference, expect `CLARIFY`. For missing evidence, expect `UNKNOWN`. Track both mistakes separately.

**Check for shortcuts.** Remove the passage and repeat the test. The model should still read the question correctly and should now say that the answer is unknown. Then replace names consistently and check that the answer stays the same. Review 30 failures by hand.

**Choose the next model.**

1. Use average development scores. Find the smallest model size that meets every target, then the earliest checkpoint that passes at that size.
2. If only one version passes there, select it. If both pass, prefer the simpler A unless B raises the evidence score by at least five percentage points on average, wins on at least two seeds and makes no more unsupported claims.
3. Confirm the choice once on the final test. Report both versions at the chosen size and budget. If no model passes, identify the weakest skill and review the data before adding more parameters.

## 7. Six-week work plan

This is a planning estimate for one developer with part-time review help. Update the schedule after the speed test.

| Week | Main work | Deliverable |
|---|---|---|
| 1 | Define the fields, answer rules and examples. Write the scoring tests. | 100 reviewed examples and a working scorer |
| 2 | Build the event generator, collect text, split the data and fit the tokenizer. | Versioned data, source list and overlap report |
| 3 | Implement A and B. Check the 100 examples, memory use and speed. | Working pilot, first demo and training time estimate |
| 4 | Run the paired experiments. Save checkpoints and logs. | Results by size, training budget and seed |
| 5 | Review development errors, select the model and freeze the settings. | Decision record and a fixed test script |
| 6 | Run the final evaluation and repeat the demo with new passages. | Model weights, tokenizer, demo, scorecard and short research report |

## 8. Try external knowledge next

Once the core passes, freeze its weights. Use a small lookup table to supply a passage. Start with a new topic such as sugarcane farming.

> Did the team irrigate Field 7 before harvesting it?

Run the question with no record, with a record that confirms the order, and with one that reverses it. Compare a passage chosen by a person with one found by the lookup system. If the model succeeds only with the first passage, inspect what the lookup system returned.

The final report should name the smallest **tested** model and training budget that passed, show where it failed, and state whether the extra heads helped. The result applies to the tasks and English samples in this plan.

## Research starting points

- [BART](https://aclanthology.org/2020.acl-main.703/) explains how to train an encoder and decoder by restoring damaged text.
- [TinyStories](https://arxiv.org/abs/2305.07759) explores small models trained on simple English stories.
- [COGS](https://aclanthology.org/2020.emnlp-main.731/) tests how models combine familiar language patterns in new ways.
- [HANS](https://aclanthology.org/P19-1334/) shows how to check whether a model relies on word overlap and other shortcuts.
