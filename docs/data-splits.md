# Data splits

Version 0.1, implemented in `src/lcm/datasets/splits.py`.

## Assign families first

`assign_splits(family_ids, seed, fractions)` places each family in exactly one split before any text is rendered. The result depends only on the set of IDs, the seed and the fractions, not on their order. `split_plan` returns the assignment with the seed and fractions, so the plan can be recorded next to the private manifest. The first run proposes 80% train and 20% dev.

Names are part of a family. To keep names out of training, choose them after the assignment, from the pool of the family's split (M2-04).

## Shuffle and IDs

Case IDs are opaque hashes from the generator. `shuffled(items, seed, key)` sorts by key and then shuffles with the seed, so the output order never depends on how the rows were produced.

## Audit

`audit(splits, families, protected, reserved)` compares normalized content, not IDs. Every entry under `forbidden` stops the build through `assert_clean`.

| Check | Rule |
|---|---|
| Family | A family appears in one split only |
| Same input | The same passage and question never appear in two splits |
| Same meaning | The same normalized meaning never appears in two splits. This catches "before", "prior to" and "after" paraphrases even when the family ID changes |
| Protected cases | M1 cases and M2 controls, by input or meaning, stay out of train and test. They may appear in dev |
| Protected names | Names, titles and places from protected meanings stay out of train and test |
| Reserved terms | Names, phrases and verb and object pairs reserved for unseen-language checks stay out of train |
| Opaque IDs | A case ID never contains its family ID or an answer label |

The report also counts cases and families per split, families shared between splits and repeated inputs within a split. Repeats within one split are reported but allowed.

## Limits

The audit cannot see a paraphrase that changes both the wording and the names of a protected case. Protected names reduce that risk, because the generator must avoid them in train and test. Names that appear only in ambiguous protected passages are not extracted.
