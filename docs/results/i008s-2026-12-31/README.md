# I-008s • Semantic checkpoint selection on fresh nouns

**Measured on 2026-12-31. The registered comparison failed.** Epoch 12 answered 160/240 quartets
correctly against 152/240 at epoch 1. The paired gain was **+3.33 percentage points**
(95% interval **−0.83 to +7.92**). The lower endpoint had to exceed zero. Epoch 12 also missed
four of the six legacy PASS checks. The legacy verdict is **PARTIAL** and the decision is
`stop_for_review`. The formal report is complete. Exit code 1 records the failed gate.

**P0.1 decision.** Semantic selection alone did not establish recovery of the native late-to-early
bridge. Keep [R-018](../../research/ideas/r-018.md) conditional. Stop this comparison here, with
no reroll, inventory edits, alternate checkpoint search or conditional rescue. The interval still
allows a modest improvement. This one trajectory cannot settle the broader bridge hypothesis.

## What changed

The [protocol](../../exp-i008s.md) replayed the [tfb2f recipe](../../adapter-stage2-trained-foldback-v2.md)
on frozen Qwen2.5-1.5B-Instruct, with the P1 receiver and pinned RES-RECON. A 5,906,176-parameter bridge
reads layers 26 and 28 and writes to the Hop-2 block-10 slot. Training used the original 4,000 words,
8,000 contexts, ridge initialization (λ = 300), optimizer and shuffle seeds (training seed 281). The run saved the
initializer and epochs 1–12. The receiver stayed frozen.

- **New selection split.** The 80 word-disjoint selection words supplied 160 contexts. All 12 trained
  epochs were eligible, with 158–159 correct copies, zero WRONG-Q old-gold hits and exact reorder
  checks. The lowest mean semantic teacher KL was **0.554797 at epoch 12**, just below 0.555109 at
  epoch 10. Epoch 1 scored 0.665237. Both compared epochs copied 158/160 here.
- **Original validation split.** The historical copy-CE rule chose epoch 1. On these separate 160
  contexts the epoch-1 and epoch-12 semantic KL values were 0.625025 and **0.532352**.
  Epoch 12 passed reload, copy (160/160) and WRONG-Q (0/160 old gold). The original KL does not
  enter the new selection rule. See [selection scores](selection.json) and [original scores](val_epochs.json).
- **Replay audit.** The runner reports bitwise equality between historical and replayed epoch 1,
  maximum absolute difference zero, SHA-256 `6438cd1996fbaef48a86f7ecce53a925f31f141bfb430e5f23904b80cf72130c`.
  The historical adapter served only for this check. The selected epoch-12 digest is
  `bad769f2703d0d34afb38877349985f1b75cd8946068eeb65ee02aa1f30a74b6`.

## Paired evaluation on the fresh panel

Both epochs saw the same 120 fresh single-token nouns in 30 banks. The historical template keeps
category pairing, positions and rotations fixed while replacing nouns within category. One quartet
requires full-vocabulary top-1 copy and category success for **both** members of a pair at one
rotation. Four rotations per pair and two pairs per bank give eight quartets per bank.
The last column counts pairs that passed all four rotations. Only the two folded epochs enter the
primary contrast. The remaining controls accompany the selected bridge.

| Arm | Copy /480 | Category /480 | Joint /240 | Joint lower bound | All rotations /60 |
|---|---:|---:|---:|---:|---:|
| Epoch 1 | 476 | 390 | 152 | 55.83% | 16 |
| **Epoch 12** | **476** | **395** | **160** | **59.17%** | **19** |
| PERM-H1, permuted targets | 476 | 401 | 161 | 59.17% | 22 |
| WRONG-Q, original targets | 0 | 16 | 0 | 0% | 0 |
| GOLD-H2 | 480 | 455 | 216 | 84.58% | 43 |
| TEXT-CHAIN | 480 | 455 | 216 | 84.58% | 43 |
| ORACLE-U | 480 | 438 | 200 | 77.08% | 32 |
| N | 0 | 120 | 0 | 0% | 0 |
| NULL-H1 | 96 | 119 | 0 | 0% | 0 |
| HEAD | 0 | 0 | 0 | 0% | 0 |

Epoch 12 gained 14 quartets and lost 6. The epochs shared 146 successes and 74 failures.
Eight banks improved, five worsened and 17 tied. The registered bootstrap uses 200,000 common
resamples of 30 whole banks with replacement (PCG64 seed 242). Bounds use the 2.5th percentile.
The paired interval also uses the 97.5th percentile. Its uncertainty concerns banks on this
trajectory, with no replication across training seeds.

### Why the gates failed

All 13 reported integrity checks passed. The full legacy gate and a strictly positive lower endpoint
for the paired gain were both required. Neither condition held.

| Legacy PASS check | Epoch 12 statistic | Requirement | Result |
|---|---:|---:|---|
| Copy lower bound | 97.50% | ≥80% | Pass |
| Category lower bound | 78.125% | ≥80% | Miss |
| Joint lower bound | 59.17% | ≥70% | Miss |
| Joint difference from TEXT-CHAIN, lower bound | −31.67 pp | >−15 pp | Miss |
| PERM-H1 joint lower bound | 59.17% | ≥70% | Miss |
| WRONG-Q exact reorder and old-gold joint rate | Exact, 0% | Exact, <5% | Pass |

The PARTIAL rule uses 40% lower bounds for joint and PERM-H1 plus the same WRONG-Q check.
All three passed. WRONG-Q preserved 160 quartets under the switched targets. TEXT-H1 copied
120/120, and TEXT-CHAIN matched GOLD-H2 top tokens. The selected bridge lost 57 quartets that
TEXT-CHAIN solved and gained one, a net difference of −23.33 pp. HEAD sends the same vector to
final norm and the LM head for both tasks without a task cue. One shared top token cannot pass
both tasks. Its forced scores (44/480 copy and 144/480 category) are descriptive. A zero joint
score here cannot demonstrate reasoning in the remaining layers.

## Lexical transfer and the remaining gap

**Measured across panels.** The [historical I-008 result](../../history.md?plain=1#L3555-L3616)
and the fresh epoch-1 result use the same bridge weights. The 29-quartet drop is **−12.08 pp**.
Comparing selected epoch 12 with historical epoch 1 would mix checkpoint and panel changes.

| Arm | Historical copy → fresh | Historical category → fresh | Historical joint → fresh |
|---|---:|---:|---:|
| Epoch 1 | 480 → 476 | 420 → 390 | 181 → 152 |
| TEXT-CHAIN | 480 → 480 | 470 → 455 | 230 → 216 |

The text reference also lost 14 quartets. The epoch-1 deficit to text widened from 49 to 64
quartets. The fresh panel challenged both routes, with a larger observed drop for the bridge.
This is a fixed-template lexical comparison. It does not isolate a cause for individual errors
or estimate performance on arbitrary new vocabularies.

**Descriptive breakdown on the fresh panel.** Each category has 30 nouns × four rotations.
These are full-vocabulary category hits. The predeclared pooled gate includes every item.

| Intended category | Epoch 1 /120 | Epoch 12 /120 | TEXT-CHAIN /120 |
|---|---:|---:|---:|
| Animal | 114 | 114 | 116 |
| Food | 91 | 93 | 116 |
| Occupation | 112 | 111 | 119 |
| Vehicle | 73 | 77 | 104 |

- Both bridges missed the same four copy rows, all rotations of `RV`. Of 80 epoch-12 quartet
  failures, 76 missed only category, three only copy and one both. Even perfect copy with
  unchanged category decisions would yield just 163/240. Category errors affected 84 of 88
  epoch-1 failures.
- Epoch 12 corrected 15 category rows and lost 10. Repeating the noun on a category prompt
  accounted for 24 of 85 misses, down from 30 of 90. Forced category accuracy among the four
  candidates fell from 417 to 411 correct, even as full-vocabulary hits rose from 390 to 395.
  Both bridges scored 480/480 on forced copy.
- Vehicles account for 43 of the 85 selected category misses and food for 27. The text route
  also missed 16 vehicle rows. The [inventory caveat](../../exp-i008s.md#pre-draw-inventory-review-and-replay)
  covers ambiguous labels and acronyms. It provides no basis to relabel errors, exclude items or
  attribute the full gap to ambiguity.

**Implication for P0.1.** Lower selection KL and strong copying left a substantial category and
text-chain gap. Any future receiver or carrier comparison would need its own review, fresh evidence
and matched controls. This run tested neither modification, multi-hop reasoning, ordinary language
retention nor an end-to-end efficiency advantage.

## Provenance and recount

- Run `5a5193f`, formal seed 891834 after the dispatcher abort of 891831. One GB10 run took
  1,719.57 s with peak allocation 16.50 GB (17.80 GB reserved). The trained weights, full
  manifest and raw score arrays stay outside this results directory.
- [study.json](study.json), [selection.json](selection.json) and [val_epochs.json](val_epochs.json)
  are unchanged archive files. [SHA256SUMS](SHA256SUMS) also covers the derived
  [outcomes.csv](outcomes.csv). The results archive SHA-256 is
  `50cbb6b8bf2d8587642476008bf0c7a9d37beee8c29233d279a2448f0816c2f8`.
- Review verified all 87 archive checksums, the 84 included evidence files pinned in the report,
  the runner, inputs, helper and 470 adapter source hashes. The archive omits the manifest,
  epoch files and selected adapter copy. The weight comparison above is the runner’s recorded audit.
  Review used saved predictions and selection scores without rerunning training or evaluation.
- The CSV has one row per member and rotation. IDs are zero-based. The first six columns describe
  the original targets. The five binary fields per arm record copy and category hits, forced hits
  for each task and whether the category output repeated the target noun. `TRAINED-FOLD-26-28`
  means epoch 12. PERM-H1 uses its own targets and WRONG-Q uses the original ones. Noun labels
  follow the verified candidate order. Bank IDs come from TEXT-H1 gold tokens in groups of four.
  Group by pair and rotation, require both task hits on both rows, then average the eight
  quartets within each bank. Resampling paired bank differences reproduces the primary interval.
