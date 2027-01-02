# M3 report: first neural model and training validation

M3 built the encoder-decoder, trained it, and checked memorization, paired training, speed and a first evaluation on frozen dev v2. The infrastructure works. The first dev evaluation found a common failure that keeps M4 on hold: neither pilot writes a person name it did not see in training.

Details of the model, the training stream and the profiles are in [model and training](./training.md).

## Setup

| Item | Value |
|---|---|
| Package | `data/m3`, data seed 13, dev version 2 |
| `train.jsonl` | `60f649a7be165c6a0144a9dea270de67256cb50a9e9181aee2a57c526d98d1a1` |
| `dev.jsonl` | `4977968caa1e4580ad8aa7e85ad5b9950e6a4f4433701a44b8b7e972265036f0` |
| `tokenizer.json` | `5c06ff2ac1421bfbe0006b5b40e596eb6f983b6cce4b8b90c65e96188cb4a487` |
| `dev-temporal.jsonl` | `8560140aba85f0eeb1dfe3316aefd16f8499d29f501414b9094871196514dc0d` |
| `dev-actions.jsonl` | `95351c66a9124412ba38a7b05ddf05ae8ab1578ed5eb221b99762b673389fc89` |
| Model seed | 0 |
| Pilot | 4 encoder and 2 decoder layers, width 256, 7,446,016 parameters (B adds 9,745) |
| Training | AdamW, peak learning rate 1e-3, 5% warmup then cosine decay, 4,096 processed tokens per update, 8 examples per microbatch, BF16 |
| Mix | 40% RESTORE, 30% PARSE, 30% ANSWER by processed tokens |
| Hardware | RTX 3070, 8 GB, `cuda:1` at PCI bus `0000:07:00.0` |

## Results by issue

| Issue | Result |
|---|---|
| M3-01 (#14) | Pilot A memorized the 100 examples: 100/100 after reload. |
| M3-02 (#15) | Model B targets come from PARSE labels only, with no span mismatch on the training set. |
| M3-03 (#16) | A and B from one seed both reached 100/100, at updates 200 and 300. See [the paired results](./training.md#m3-03-paired-memorization-results). |
| M3-04 (#17) | The training stream is deterministic and resumable. A pair shares the stream hash at every logged update and checkpoint. |
| M3-05 (#18) | All four configurations fit. The three-seed matrix needs 5.55 GPU-hours. See [the profiles](./training.md#m3-05-results). |
| M3-06 (#19) | Dev evaluation of the two pilot profiles, below. |

## Dev evaluation

The pilots are the `last.pt` files of the official M3-05 profiles at revision `f8a9aa7`: 520 updates and 2,234,497 processed tokens. Their learning rate followed the start of a 30M-token schedule. No further training was done. The final test was not used.

| File | sha256 |
|---|---|
| Pilot A `last.pt` | `a7696aa5b892e2c1d2968478e744a4011d2aa151945ed05dc396c9971cbc0e9c` |
| Pilot B `last.pt` | `d893fee993fa8e38a01f2689f51b8d2ce0aff3d8fdf9f8aeda332d4ce0d178b9` |

```bash
profiles=runs/m3-05-f8a9aa7-KXUln3LC
for model in A B; do
  for track in temporal actions; do
    uv run --locked lcm predict --checkpoint "$profiles/pilot-$model/last.pt" --package data/m3 \
      --cases "reports/m2/dev-$track.jsonl" --output "reports/m3/dev/pilot-$model-$track.jsonl" --device cuda:1
    uv run --locked lcm evaluate --cases "reports/m2/dev-$track.jsonl" --package data/m3 \
      --predictions "reports/m3/dev/pilot-$model-$track.jsonl" --manifests reports/m2/manifests \
      --output "reports/m3/dev/pilot-$model-$track.json"
  done
done
```

The predictions came from revision `fedadcf`. PARSE and ANSWER were generated independently. All 640 outputs of each pilot ended with `<EOS>`, and none was malformed. A second run gave byte-identical files.

| Score | A temporal | B temporal | A actions | B actions |
|---|---:|---:|---:|---:|
| Intent | 120/120 | 120/120 | 183/200 | 181/200 |
| Meaning | 0/120 | 0/120 | 0/200 | 0/200 |
| Answer | 63/120 | 55/120 | 112/200 | 105/200 |
| Meaning groups | 0/40 | 0/40 | 0/50 | 0/50 |
| Evidence groups | 0/40 | 2/40 | 8/50 | 4/50 |
| Unsupported answers | 17/40 | 16/40 | 16/73 | 1/73 |
| Object pairs | | | 28/30 | 28/30 |
| Person pairs | | | 0/10 | 0/10 |
| Object contrasts | | | 0/10 | 0/10 |

The dev set reserves 16 names; 14 appear. Of the 320 PARSE targets, 35 need the token `da`, which no training target contains. Both pilots scored 0/35 on those and 0/285 on the rest.

### One temporal group

The group was chosen before reading predictions: the smallest `group_id` among complete temporal groups, `g00288b50f660`. The question is "Did Cyril brush the dog before Elsa locked the shed?" and the expected meaning is `CHECK_ORDER | Cyril | brush | dog | Elsa | lock | shed | BEFORE`.

| Passage | Expected | A meaning, answer | B meaning, answer |
|---|---|---|---|
| On Monday, Elsa locked the shed at 3:30 p.m. Earlier that day, Cyril brushed the dog. | YES | `Jessa, brush, dog, Abel, clean, shed`, YES | `Isla, brush, bowl, Alva, lock, shed`, UNKNOWN |
| On Monday, Elsa locked the shed at 6:30 a.m. Later that day, Cyril brushed the dog. | NO | `Jessa, brush, dog, Abel, clean, shed`, YES | `Matteo, brush, bowl, Alva, lock, shed`, NO |
| On Monday, Elsa locked the shed at 3:30 p.m. Cyril also brushed the dog. | UNKNOWN | `Jessa, brush, dog, Jessa, polish, shed`, UNKNOWN | `Abel, brush, bowl, Jessa, lock, shed`, UNKNOWN |

Every predicted meaning is `CHECK_ORDER` with relation BEFORE. Both pilots replace both names with training names.

### Diagnostics

These measures are diagnostic. The official scores above are unchanged.

- **Names.** The 320 meanings have 470 named person slots: 360 with the name in the question and 110 only in the passage. Both pilots wrote 0/470 correctly. A wrote a training name absent from the input in 403 slots, B in 359.
- **Other fields.** Ignoring the actor fields, 121/320 meanings of A and 159/320 of B are right. Also requiring recognized names and the same pattern of equal or different people gives 124 and 127. The gap between A and B mostly disappears.
- **Temporal fields, as written.** First verb 117 and 116 of 120, second verb 43 and 48, first object 79 and 81, second object 52 and 57, BEFORE or AFTER 110 and 120. The second event is the weak part.
- **Answers on actions.** On the 107 cases with a definite YES or NO, A is right on 59 and answers UNKNOWN on 16. B is right on 37 and answers UNKNOWN on 61. B gave UNKNOWN 139 times out of 200. CLARIFY recall is 0/20 for A and 5/20 for B.
- **Person pairs** use ANSWER alone. With a perfect meaning and every name replaced, the score stays 10/10. Their 0/10 comes from the answers to ambiguous person cases, not from the names.

### Familiar name controls

Two diagnostic copies of the 340 dev cases replace each dev name with a distinct training name with the same pronoun, in the passage, question and reference meaning. The two name lists are disjoint. No copy input matches a training input. The copies are not dev results, since they share its families.

| Correct name in the required role | A | B |
|---|---:|---:|
| Original dev names | 0/470 | 0/470 |
| Training names, first list | 374/470 | 412/470 |
| Training names, second list | 381/470 | 370/470 |
| Same slot correct under both lists | 340/470 | 336/470 |

With the first list, action meanings rise to 165/200 for A and 159/200 for B, and action evidence groups to 39/50 and 37/50. Temporal meanings reach only 22/120 and 31/120. Person pairs stay at 0/10.

With a leading space, as in the templates, every training name is one token and every dev name is two to four. The span heads of B find both ends of 0/470 dev names and 456/470 familiar ones. The controls change both familiarity and segmentation, so they do not separate the two causes.

## Decision

**The full matrix is not ready. M4 stays on hold.**

- **Blocking.** Neither pilot transfers a role to a name outside the training list. Every meaning needs a name, so meaning and meaning groups would score 0 for A and B at any seed, and M4 would compare nothing. The next test is M3-07: separate familiarity from segmentation on the pilot checkpoints, then train a matched baseline and a run with varied BPE segmentation of the training inputs.
- **Open, not blocking.** The second event of temporal questions and the answers to ambiguous person cases are weak even with familiar names. Report them as separate findings.
- **Before M4.** Align the cosine decay with the actual number of updates and freeze the learning rate. Start M4 from fresh weights.

The M4 seeds and paired settings are set after M3-07.

## Files

Predictions, scores, profiles and checkpoints stay outside Git, under `reports/m3/dev/` and `runs/m3-05-f8a9aa7-KXUln3LC/`.

| Predictions | sha256 |
|---|---|
| `pilot-A-temporal.jsonl` | `aa2b97e5c61da132459d78faef044cafd0ba89a756c54092f11a83a965552440` |
| `pilot-A-actions.jsonl` | `8e3a455bc75336b8d12865f15933d0de2e7adc9928d02241f59e23410bcbf420` |
| `pilot-B-temporal.jsonl` | `7b481e420c05976f7b954783d3147229e15a3d87846c95089570bcbdd71b764a` |
| `pilot-B-actions.jsonl` | `195af69aafed0c277053ed55d8ddcf4c83d0fc0affae71cf1b206787d30f30a9` |
