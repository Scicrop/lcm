# M2 second-writer controls

24 short English cases written by a second writer from the [brief](../../docs/second-writer-brief.md), without seeing the keyword rule, the M1 cases or the [development controls](../../M2-Development-Controls.jsonl). The format is in the [evaluation contract](../../docs/evaluation-contract.md).

**Development only.** Keep these cases and their variants out of training and the final test, like the M1 cases and the development controls.

## Review status

**Human sign-off: approved on 2026-12-28.** All labels are kept as written. Record any later label change here.

| Reader | Date | Cases | Notes |
|---|---|---|---|
| Jose Damico | 2026-12-28 | 24 | Approved as written. `w2-05`: "the day before" is read relative to Wednesday, so `NO`. `w2-18`: the passage does not say who lent Uma the bicycle, so `UNKNOWN`. `w2-22`: the negation is in the passage and the question is positive, so `UNKNOWN`. |

## Coverage

| Cases | IDs | Coverage |
|---:|---|---|
| 12 | `w2-01` to `w2-12` | 4 groups about the order of two events |
| 3 | `w2-13` to `w2-15` | Requests |
| 3 | `w2-16` to `w2-18` | Actor and recipient |
| 2 | `w2-19`, `w2-20` | Pronoun reference |
| 2 | `w2-21`, `w2-22` | Negation |
| 2 | `w2-23`, `w2-24` | Ambiguous references that require `CLARIFY` |

## Keyword baseline

The frozen keyword rule scores 18/22 on intent and 0/22 on meaning, against 7/11 and 0/11 on the development controls. It misses the question form "Had Nessa already sliced the pears when Olin turned on the oven?" (group `w2-a`) and the request "Pass Nori the salt, would you?" (`w2-13`). Even on text written without knowledge of the rule, intent accuracy alone does not show understanding. Meaning and group scores do.

```bash
uv run lcm baseline --cases benchmarks/m2/second-writer.jsonl --output reports/w2-baseline.jsonl
uv run lcm evaluate --cases benchmarks/m2/second-writer.jsonl --predictions reports/w2-baseline.jsonl --output reports/w2.json
```
