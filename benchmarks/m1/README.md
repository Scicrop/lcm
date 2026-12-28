# M1 benchmark

100 short English cases for development and scorer tests. The format is in the [evaluation contract](../../docs/evaluation-contract.md).

**Development only.** Keep these cases and their variants out of the final test.

## Review status

**Second review: pending.** The labels are a first draft. A second reader still needs to check them. Record the reader, the date and any resolved disagreement here.

| Reader | Date | Cases | Disagreements and resolution |
|---|---|---|---|
| | | | |

## Coverage

| Cases | IDs | Coverage |
|---:|---|---|
| 60 | `<group>-yes`, `-no`, `-unknown` | 20 groups about the order of two events |
| 10 | `intent-*` | Requests versus questions about actions |
| 10 | `roles-*`, `reference-*` | Actor, recipient and pronoun reference |
| 10 | `negation-*` | Negation |
| 10 | `ambiguity-*` | Ambiguous references that require `CLARIFY` |

## Injected errors

`predictions.jsonl` is simulated. It copies the reference labels, except for these 12 cases.

| Case | Injected error |
|---|---|
| `mira-unknown` | Correct parse, but guesses `YES` |
| `tovin-no` | Reversed relation, correct answer |
| `sela-orrin-unknown` | Swapped actors and an unsupported `NO` |
| `runa-unknown` | `CLARIFY` instead of `UNKNOWN` |
| `ivo-dema-yes` | Truncated parse |
| `kessa-no` | No prediction |
| `intent-03` | Request read as a question |
| `roles-01` | Actor and recipient swapped |
| `reference-02` | Pronoun left unresolved |
| `negation-02` | Negation lost in the parse and in the answer |
| `ambiguity-02` | `UNKNOWN` instead of `CLARIFY` |
| `ambiguity-04` | Unapproved answer text |

Two more rows use a different but equivalent form and must still pass: `mira-after-yes` and `lior-unknown`.

`expected_report.json` is the report for this file. CI fails when the output differs. After an intended change to the cases or scoring rules, check the new report by hand before replacing it.
