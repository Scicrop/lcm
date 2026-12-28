# LCM - M1 benchmark review

**28 December 2026** - AI-assisted review of 100 English cases - [Scicrop/lcm at 565c9fb](https://github.com/Scicrop/lcm/tree/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/benchmarks/m1)

**Decision.** The scorer reproduces the intended results. Keep the data for development. Before closing the label review, clarify one passage in `roles-02` and record the resolution in the benchmark README.

All predictions are hand-written test inputs. The percentages below describe controlled tests of the evaluator. The project still needs a separate test set to measure a trained model.

## 1. File checks

All four attachments matched their counterparts in the pinned GitHub revision byte for byte. I ran the repository's Python evaluator on the attached cases and predictions. Its output matched the supplied report byte for byte. I also checked the counts, per-skill breakdown, cross-tabulation and individual errors independently.

| File | Finding |
|---|---|
| [cases.jsonl](https://github.com/Scicrop/lcm/blob/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/benchmarks/m1/cases.jsonl) | 100 unique IDs and 100 distinct passage-question pairs. All 20 temporal groups share a question and meaning within the group and contain one YES, one NO and one UNKNOWN. |
| [predictions.jsonl](https://github.com/Scicrop/lcm/blob/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/benchmarks/m1/predictions.jsonl) | 99 unique predictions, all marked `simulated`. The missing `kessa-no` row is deliberate. |
| [expected_report.json](https://github.com/Scicrop/lcm/blob/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/benchmarks/m1/expected_report.json) | All eight aggregate metrics, every skill breakdown and all 15 task errors matched. Shuffling the input order preserved the JSON report. |
| [Benchmark README](https://github.com/Scicrop/lcm/blob/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/benchmarks/m1/README.md) | The list of 12 affected cases is accurate. Both equivalent variants pass. The review log still says "pending." |

## 2. What the numbers mean

Five action requests have only a PARSE target. Ten ambiguous questions have only an ANSWER target. The other 85 cases have both. That gives 90 interpretations and 95 answers to score.

| Simulated control | Result |
|---|---:|
| Correct intent | 87/90 (96.7%) |
| All required meaning fields correct | 82/90 (91.1%) |
| Correct answer | 88/95 (92.6%) |
| All three interpretations correct in a group | 16/20 (80%) |
| All three answers correct in a group | 16/20 (80%) |
| Both measures pass in the same group, calculated separately | 14/20 (70%) |
| Definite answer when evidence is insufficient | 2/26 (7.7%) |
| UNKNOWN answered as CLARIFY | 1/26 (3.8%) |
| CLARIFY answered as UNKNOWN | 1/10 (10%) |

The two 80% scores cover different groups. Only the meaning check fails for `tovin` and `ivo-dema`. Only the evidence check fails for `mira` and `runa`. Both fail for `sela-orrin` and `kessa`.

| Cases with both tasks | Answer correct | Answer incorrect |
|---|---:|---:|
| Meaning correct | 76 | 2 |
| Meaning incorrect | 4 | 3 |

The four cases with a correct answer and an incorrect parse show that the metrics can disagree. These observations alone cannot identify why an answer was correct.

### All injected errors accounted for

| Failed task | Case IDs |
|---|---|
| PARSE only | `tovin-no`, `ivo-dema-yes`, `intent-03`, `roles-01`, `reference-02` |
| ANSWER only | `mira-unknown`, `runa-unknown`, `ambiguity-02`, `ambiguity-04` |
| Both | `sela-orrin-unknown`, `kessa-no`, `negation-02` |

The 12 affected cases account for 8 PARSE errors and 7 ANSWER errors. By status, 11 outputs are wrong, 2 are malformed and 2 are missing. The missing prediction costs one error per task.

Two positive controls also passed. In `mira-after-yes`, swapping the events and changing AFTER to BEFORE preserves the relation. In `lior-unknown`, "I cannot tell which came first." maps to UNKNOWN.

## 3. Label review

### Resolve before sign-off: roles-02, line 72

[Original case](https://github.com/Scicrop/lcm/blob/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/benchmarks/m1/cases.jsonl#L72)

> The key was given to Jo by Lee. No other key changed hands.

The question asks whether Jo gave the key to Lee. The second sentence rules out a different key. It allows Jo to give the same key back. Under the [evaluation contract](https://github.com/Scicrop/lcm/blob/565c9fbcba3cb72ccd5ce50141fe55be0f4d1a3b/docs/evaluation-contract.md), the current passage supports UNKNOWN. The intended answer is NO.

**Recommended replacement passage**

> The key was given to Jo by Lee. That was the only time it changed hands.

This preserves the passive voice and the role reversal. I tested the replacement in memory. It preserves the entire simulated report. The original files remain unchanged.

### Optional refinements

- **tess-milo-no, line 38.** "At five" and "at six" rely on an implicit common time frame. Use "Milo reached the station at five in the afternoon. Tess called Hana at six that same evening." This keeps NO.
- **ambiguity-05, line 95.** The word "reply" favors reading the nurses as the group awaiting a response. A stronger test would make both candidate groups plausible. Pair an ambiguous question with two versions that name the groups explicitly and have different answers.
- **Ambiguity policy.** Several questions lack both a clear referent and a supporting fact. State that CLARIFY takes precedence while the referent is unresolved. After clarification, use UNKNOWN if the needed fact is still missing.

## 4. Checks before using new data for research

**A surface rule scored 90/90 on intent and 0/90 on full meaning.** I designed the rule after reading this file. It uses only the question text and fills the remaining fields with dummy values. This shows a shortcut in these examples. It says nothing about performance on unseen text.

```python
import re

def shortcut(question):
    q = question.lower()
    if re.search(r"\b(before|after)\b", q):
        return "CHECK_ORDER | X | do | - | Y | do | - | BEFORE"
    request = q.startswith(("please ", "could you ", "i need you ", "would you "))
    intent = "REQUEST_ACTION" if request else "CHECK_ACTION"
    return intent + " | X | do | - | - | POSITIVE"
```

Try "Send the map, please." and "Did Mira write The Blue Gate prior to moving to Lorn?" in a separate development set. Both preserve familiar intentions while breaking this rule. Keep full meaning and evidence scores visible alongside intent.

**Protect the split.** All 60 temporal IDs end in the answer, and all 20 groups follow the same YES, NO, UNKNOWN row order. The current input builder excludes IDs and labels. Keep this safeguard, shuffle rows for inference, and use opaque IDs in future test sets. Keep `mira` and `mira-after` in the same split. They express the same underlying event relation. Reserve the entire M1 set and its variants for development.

**Additional controls.** Perfect predictions passed every applicable item. A system that always says YES scored 29/95 answers and passed zero evidence groups. Always saying UNKNOWN scored 26/95 answers and also passed zero groups. The latter produced zero unsupported answers, illustrating why that metric needs a companion accuracy measure.

## 5. Reproduce the check

From a checkout of the pinned revision with the project environment set up, run the following commands.

```bash
uv run lcm evaluate \
  --cases benchmarks/m1/cases.jsonl \
  --predictions benchmarks/m1/predictions.jsonl \
  --output reports/m1-review.json
cmp benchmarks/m1/expected_report.json reports/m1-review.json
```

The benchmark README can record the review date, scope and resolution once the wording change is accepted. This report records an AI-assisted review. A human sign-off remains a separate decision for the project.
