# M2 - Linguistic data and tokenizer

**Epic: Build reproducible training data that tests how meaning changes with context.**

**Starting point:** [M1 at ccf072b](https://github.com/Scicrop/lcm/tree/ccf072b4e2dd1d3d8a3b052f7bac41b03a941bef) - [Evaluation contract](https://github.com/Scicrop/lcm/blob/ccf072b4e2dd1d3d8a3b052f7bac41b03a941bef/docs/evaluation-contract.md) - [Development controls](./M2-Development-Controls.jsonl)

M1 can score an interpretation and an answer separately. M2 should produce the training examples, tokenizer and checks that the first Transformer will use. The six issue drafts below are proposals. Keep M1 unchanged so its regression tests remain useful.

## First experiment

Change one thing at a time. In some cases the interpretation should stay fixed. In others it must change.

| Change | What the model should do |
|---|---|
| Replace "before" with "prior to" in Nila's question. | Keep the same actors, actions and direction of time. |
| Switch the two times printed in the passage. | Keep the question interpretation and reverse YES and NO. |
| Move "please" to the end of a request. | Keep REQUEST_ACTION. |
| Replace "radio" with "clock" in the passage for "Did Kai fix it?" | Change the object in PARSE even though the answer stays YES. |

The Kai cases distinguish four behaviors with exactly the same question.

| Passage | Object in PARSE | ANSWER |
|---|---|---|
| Kai fixed the radio. | radio | YES |
| Kai fixed the clock. | clock | YES |
| Kai inspected the radio. | radio | UNKNOWN |
| Kai inspected the radio and the clock. | No single referent. Skip PARSE. | CLARIFY |

The 12 controls are for development only. They include six temporal cases in two groups, two requests, three clear reference cases and one ambiguous case. These provide 11 PARSE targets and 10 ANSWER targets. Keep both temporal groups in the same family. They are paraphrases of one scenario.

## Proposed GitHub issues

### M2-01 - Define event families and evidence rules

**Depends on** M1. Start here.

- [ ] Define a family as one underlying scenario with its paraphrases, name changes and evidence variants. Specify actors, actions, objects, relations and what the passage makes visible.
- [ ] Derive the answer from the visible evidence. If the generator knows the exact times but the passage says only "that morning," use UNKNOWN when either order is possible.
- [ ] Add a test with two opposite hidden orders that produce the same text. They must produce the same answer. Apply CLARIFY first when the reference is ambiguous.
- [ ] Keep family IDs, split assignments, templates and private events in a separate manifest. The M1 case schema rejects extra fields. Pass only the task tag, passage and question to the model.

### M2-02 - Add contrast cases and a fixed shortcut baseline

**Depends on** M1. Can run alongside M2-01.

- [ ] Load the 12 supplied cases with the current scorer. Pin the counts and the two triplets in tests. Preserve the original M1 files.
- [ ] Reproduce the rule below. It sees only the question. Check which paraphrases cause it to fail.
- [ ] Verify that a wrong object on the clock example affects PARSE alone. Check that hiding a fact keeps UNKNOWN separate from CLARIFY.
- [ ] Add examples from a second writer before drawing conclusions about generalization. Preserve these 12 examples as regression controls.

### M2-03 - Assign families to splits before generating text

**Depends on** M2-01.

- [ ] Assign each family to one split using a recorded seed before rendering any examples. Reserve names and sentence patterns for unseen-language checks.
- [ ] Exclude the M1 cases, these 12 controls and their variants from training and final testing. Include an automated check that would catch a paraphrase crossing splits even when its group ID changes.
- [ ] Use opaque case IDs. Shuffle output deterministically. Report shared families, repeated input pairs and unintended reuse of held-out patterns. Fail the build on a forbidden overlap.

### M2-04 - Generate English training and development cases

**Depends on** M2-01 and M2-03.

- [ ] For the first end-to-end run, generate 100 new temporal families. As a starting proposal, assign 80 to training and 20 to development. Use two question forms and three evidence states per family. This gives 480 training cases and 120 development cases.
- [ ] Vary sentence order independently of event order. Include both BEFORE and AFTER, and vary how a passage leaves the order unknown. For every question, check one YES, one NO and one UNKNOWN with one shared parse.
- [ ] Extend the generator with requests, role reversals, pronoun references, negation and ambiguity. Track these separately from the first 600 temporal cases.
- [ ] Validate each split with the existing case loader. Independently review samples of rendered passages and labels. Copying reference labels into predictions checks the software but cannot verify that the English supports the labels.

### M2-05 - Train a byte-level BPE tokenizer on training text

**Depends on** M2-03 and M2-04.

- [ ] Collect simple English text and original dialogue for restoration. Record source, version, permitted use, document IDs and split. Keep related documents together.
- [ ] Fit one tokenizer for both model sizes using training data only. Aim for 8,192 tokens including the special tokens in the [architecture](https://github.com/Scicrop/lcm/blob/ccf072b4e2dd1d3d8a3b052f7bac41b03a941bef/ARCHITECTURE.md). Record the actual size. Expand the training corpus if the small pilot cannot support the target.
- [ ] Export the tokenizer and a manifest of all training inputs. Test encoding and decoding of unseen names, punctuation and the pipe separator. Verify that offsets recover the correct actor and object spans.
- [ ] Report lengths over 256 input or 64 target tokens. Flag or regenerate affected examples so truncation never silently removes decisive evidence.

### M2-06 - Export the M3 data package and run CPU checks

**Depends on** M2-02, M2-04 and M2-05.

- [ ] Publish a repeatable local build command, a source manifest, split counts, overlap checks, tokenizer and small sample batches. Rebuild twice with the same inputs and compare the outputs.
- [ ] Prepare the planned training mix by non-padding input and target tokens. Aim for 40% text restoration, 30% PARSE and 30% ANSWER. Report unique examples and repeated passes separately.
- [ ] Run the existing M1 checks and the new controls on CPU. Keep the small CI run independent of large corpus downloads.
- [ ] Reserve 100 examples from the new training split for the first M3 memorization test. Keep development and final evaluation data separate.

## Reproduce the shortcut check

Place the companion JSONL file in the repository root for this example. Run the following from that directory. This diagnostic uses the scorer only for intent and meaning. It does not predict answers.

```bash
uv run python - <<'PY'
import re
from pathlib import Path
from lcm.evaluation.records import Prediction, load_cases
from lcm.evaluation.scoring import evaluate

def shortcut(question):
    q = question.lower()
    if re.search(r"\b(before|after)\b", q):
        return "CHECK_ORDER | X | do | - | Y | do | - | BEFORE"
    request = q.startswith(("please ", "could you ", "i need you ", "would you "))
    intent = "REQUEST_ACTION" if request else "CHECK_ACTION"
    return intent + " | X | do | - | - | POSITIVE"

for filename in ("benchmarks/m1/cases.jsonl", "M2-Development-Controls.jsonl"):
    cases = load_cases(Path(filename))
    rows = {
        c.id: Prediction(id=c.id, source="simulated", parse=shortcut(c.question))
        for c in cases
    }
    scores = evaluate(cases, rows)["scores"]
    for key in ("intent_accuracy", "meaning_accuracy"):
        s = scores[key]
        print(filename, key, f"{s['count']}/{s['total']}")
PY
```

| Input | Correct intent | Correct full meaning |
|---|---:|---:|
| Original M1 development set | 90/90 | 0/90 |
| M2 development controls | 7/11 | 0/11 |

The four missed intents are three passages paired with one question using "prior to" and one request ending in "please." These are two wording changes. The cases were deliberately designed to expose this rule. The full meaning fields are dummy values. These results measure the behavior of the rule, not the ability of a trained model.

## When to start M3

Start the 7.3-million-parameter pilot when the data build is reproducible, the split audit passes, labeled examples have been checked against their passages, and the tokenizer preserves the required text. First verify that the pilot can learn the 100 training examples. Then measure performance on unseen development families.
