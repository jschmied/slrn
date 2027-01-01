# I-040 · Typed K/V reads and receiver LoRA in frozen Qwen

**Measured in SLRN, 2027-01-01 · [R-018](../../research/ideas/r-018.md) · CLOSE_BOTH.**
Receiver LoRA solved 13 more quartets than the concurrent bridge, but
31 fewer than TEXT-CHAIN. It missed the text comparison and every one
of its 52 misses involved a category error. The typed carrier failed
copy validation before the held panel was opened. Retire these two
one-epoch recipes at this budget. The broader receiver question stays open.

## What counted

The [registration](../../plan/r-018-carrier.md) compared one fit per arm
on Qwen2.5-1.5B-Instruct. B wrote the latent record into residual slot
44 after block 10. C let the suffix read the typed record column at
blocks 11 and 19. L kept B's write and traded half the residual bridge
rank for rank-16 query and output adapters in blocks 11–16. L changes
both capacity allocation and receiver weights.

All fits used the same 8,000 training contexts, 160 validation contexts,
125 updates and example order. The held panel had 30 banks, two opposing
noun pairs per bank and four cyclic option orders. A quartet requires
both nouns copied and both categories correct at full-vocabulary top 1
in one order. The 120 records supplied 960 predictions. Two labels and
the scoring precision changed since [I-008s](../i008s-2026-12-31/README.md).
The baseline here is B on these same nouns with FP32 head scoring.

| Route | Copy /480 | Category /480 | Quartets /240 | Joint 95% interval | Joint gate lower bound | PERM-H1 /240 (lower bound) |
|---|---:|---:|---:|---:|---:|---:|
| B · matched bridge | 480 | 409 | 175 | 67.50–77.92% | 66.67% | 172 (65.00%) |
| C · typed carrier | 75 | 141 | 2 | 0–2.08% | 0% | 0 (0%) |
| L · receiver LoRA | 480 | 427 | 188 | 73.33–82.92% | 72.50% | 187 (71.67%) |
| TEXT-CHAIN | 480 | 458 | 219 | 87.50–94.58% | 86.67% | — |
| Literal GOLD-H2 | 480 | 458 | 219 | 87.50–94.58% | 86.67% | — |
| ORACLE-U | 480 | 421 | 187 | 72.50–82.92% | 71.67% | — |
| Neutral N | 0 | 120 | 0 | 0% | 0% | — |

TEXT-H1 supplied the correct intermediate 120/120 times. The bounds
use 200,000 paired resamples of whole banks, with empirical quantiles
0.025 and 0.975 for conventional intervals and 0.0125 or 0.9875 for
decisions. They describe this panel conditional on the fitted weights.

| Paired comparison | Wins / losses / ties | Change, pp | 95% interval, pp | Gate lower bound, pp |
|---|---:|---:|---:|---:|
| C − B joint | 0 / 173 / 67 | −72.08 | −76.67 to −67.08 | −77.50 |
| L − B joint | 14 / 1 / 225 | +5.42 | +2.50 to +8.75 | +2.08 |
| L − B category | 19 / 1 / 460 | +3.75 | +2.08 to +5.83 | +1.875 |
| L − B copy | 0 / 0 / 480 | 0 | 0 to 0 | 0 |
| L − TEXT-CHAIN joint | 5 / 36 / 199 | −12.92 | −17.92 to −8.33 | −18.75 |

**Why L failed.** L cleared the minimum net gains of 12 on both joint
and category, the paired copy guard, the category floor (85.83% lower
bound), the copy floor (100%) and both 70% joint floors. Its paired
lower bound against TEXT-CHAIN had to exceed −15 pp. It missed by
3.75 pp. With E = M = 52, both E ≥ 36 and 4E ≥ 3M hold, triggering
the separate category-dominance veto. All 65 B misses and 222 of 238 C
misses also involved category errors. The result gives no promotion
over explicit text.

## Did the K/V path fail?

**Assessment from the implementation and receipts.** C was a registered
validation miss. The [validation rule](../../plan/r-018-carrier.md#matched-fitting-and-accounting)
requires at least 80 copies, fewer than 16 old-target hits with the
wrong query and exact reorder. B scored 159/160, C 20/160 and L 160/160.
Each had zero old-target hits and exact reorder. A weak B would have
invalidated the comparison. A weak C triggers L. The saved `valid=false`
for C describes that copy screen. The shared controls and compute checks
passed. The evidence supports a failure of this trained recipe without
isolating why it learned so little.

- [The column path](../../../slrn/r018_model.py) uses the evolving slot's
  native self-read before the output projection. For the suffix it replaces
  column 44 with neutral K/V at closed blocks. At 11 and 19 it adds the
  word-minus-unknown key offset and restores each KV head's norm before
  rotation. Values come from the donor. Earlier reads can persist in later
  suffix states.
- The 16-row pre-update audit recorded zero maximum logit gap and zero
  relative gradient gap against the split forward using native projection
  hooks. All-open untyped versus ordinary write and all-closed versus
  neutral had zero logit gap too. The audit required nonzero gradients,
  sensitivity to detaching each read, closed invariance and detection of
  planted column, rotation and residual faults. All 125 C updates had
  finite losses and positive finite gradient norms. First and last batch
  losses were 5.594 and 2.755.
- A separate synthetic CPU check with a small BF16 Qwen (28 blocks, width
  96, 12 query and two KV heads) reproduced identical suffix states against
  the split implementation for both reads, each singleton, 28 alone,
  untyped, all-open untyped and closed. All six open cases matched
  gradients of cross-entropy with respect to the record. These checks do
  not establish equivalence for every trained GB10 input.
- All-open untyped uses **C's trained bridge**. Equality to B's computation
  at fixed weights does not predict the accuracy of B's separately trained
  bridge. Opening every block recovered only 102 copies. The failed
  validation already rules out delivery before any held-panel diagnosis.

**Implementation defect in the two mixed-read diagnostics.**
[The swap code](../../../slrn/r018_model.py#L200-L204) flips adjacent rows
(`i ^ 1`). The [panel order](../../../slrn/r018_data.py#L258-L274) is
A-copy, A-category, B-copy, B-category. Adjacent rows use the same donor.
Both `swap11` and `swap19` matched C/main on **960/960 logit digests**
each. Their apparently zero effects are uninterpretable. Exclude both.
This branch runs only for those two diagnostics, which the plan labels
separately from the required full-record swap. Training, validation, the
main path, site ablations and decision checks never request it. The
[whole-record control](../../../slrn/r018_eval.py#L152-L166) uses `i ^ 2`
and changed all 960 C digests. The recorded decision therefore stands
with two missing diagnostic contrasts. No corrected measurements are
claimed.

## What changed when the record changed?

| C checkpoint, intervention | Copy | Category | Quartets | Main minus intervention, net quartets |
|---|---:|---:|---:|---:|
| Typed 11 + 19 | 75 | 141 | 2 | — |
| 11 alone | 59 | 237 | 0 | +2 |
| 19 alone | 0 | 188 | 0 | +2 |
| 28 alone | 0 | 120 | 0 | +2 |
| Untyped 11 + 19 | 70 | 151 | 0 | +2 |
| All open, untyped | 102 | 193 | 1 | +1 |
| Closed | 0 | 120 | 0 | +2 |
| Type only | 0 | 120 | 0 | +2 |

The joint lower bounds versus 28 and type only were both zero. The
typed-minus-untyped comparison gained five copies and lost ten category
answers. Block 11 alone beat 19 alone by 59 copies and 49 category
answers, with no complete quartets for either. These are interventions
on a single checkpoint. Mean traced K norm, V norm and final-query
attention mass were 26.69, 18.55, 6.78% at 11 and 32.03, 14.21, 18.51%
at 19. Attention mass alone cannot identify causal benefit.

| Control, copy / category / quartets | B | C | L |
|---|---:|---:|---:|
| Absent | 0 / 120 / 0 | 0 / 120 / 0 | 0 / 120 / 0 |
| Head only | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Cue-aware head | 0 / 161 / 0 | 0 / 148 / 0 | 0 / 188 / 0 |
| WRONG-Q, original gold | 0 / 20 / 0 | 0 / 33 / 0 | 0 / 16 / 0 |
| WRONG-Q, replacement gold | 480 / 409 / 175 | 75 / 141 / 2 | 480 / 427 / 188 |
| NULL | 107 / 120 / 0 | 6 / 57 / 0 | 110 / 120 / 0 |

All arms had eight-way record reuse, exact opposing NULL symmetry and
exact WRONG-Q reorder. NULL had zero complete quartets and zero pairs
complete across all four rotations for every arm. Single endpoints
correct on both tasks numbered 54, 0 and 59 respectively.

| Label, copy / category out of 120 | B | C | L |
|---|---:|---:|---:|
| Anatomy | 120 / 97 | 17 / 79 | 120 / 103 |
| Building | 120 / 111 | 23 / 20 | 120 / 117 |
| Food | 120 / 81 | 3 / 10 | 120 / 87 |
| Occupation | 120 / 120 | 32 / 32 | 120 / 120 |

| Pair, quartets out of 40 | B | C | L |
|---|---:|---:|---:|
| Anatomy / building | 30 | 0 | 34 |
| Anatomy / food | 22 | 1 | 24 |
| Anatomy / occupation | 29 | 1 | 30 |
| Building / food | 29 | 0 | 30 |
| Building / occupation | 36 | 0 | 39 |
| Food / occupation | 29 | 0 | 31 |

**Novel relation diagnostic.** With a new label-to-code mapping per
bank and a distractor, B, C and L got 46, 3 and 49 of 120 endpoints
and 6, 0 and 8 of 60 complete pairs. Literal text and TEXT-CHAIN each
got 62 endpoints and 12 pairs, ORACLE-U 41 and 4, neutral 27 and 0.
The weak literal ceiling limits any inference about relation transfer.
[Bank scores and paired contrasts](metrics.csv) include these outcomes,
the primary controls and both interval levels. The final 30 columns
are rates or paired differences in bank order. For absolute rates,
wins count successes and ties count misses. For contrasts they count
positive and zero differences respectively. Invalid mixed swaps are omitted.

## Retention and compute

B and C bypassed the record exactly on unrelated prose. Disabling L
restored the frozen logits. With L active on 32 disjoint 128-token
chunks per book, 127 predictions each, the 0.9875 upper bounds were
0.000691 nats/token extra NLL and 0.0861 pp accuracy loss, below the
0.02 and 1 pp limits. Mean KL was 0.000440 nats versus 0.02 allowed.
These four books support a narrow retention check.

| Gutenberg ID | ΔNLL, nats | Accuracy loss, pp | KL, nats | Disagreement, % |
|---|---:|---:|---:|---:|
| 1342 | +0.000013 | −0.0492 | 0.000385 | 1.427 |
| 1661 | +0.000010 | +0.0246 | 0.000379 | 1.230 |
| 11 | +0.000792 | 0 | 0.000568 | 1.427 |
| 2701 | −0.000494 | −0.0246 | 0.000430 | 0.984 |
| Equal-weight mean | +0.000080 | −0.0123 | 0.000440 | 1.267 |
| Worst chunk per metric | +0.008117 | +1.5748 | 0.001096 | 4.724 |

| GB10, batch 64 | Parameters | Update FLOPs / B | Standalone FLOPs / B | Median update wall / B | Single ms | Panel s |
|---|---:|---:|---:|---:|---:|---:|
| B | 5,906,176 | 1 | 1 | 1 | 114.49 | 5.815 |
| C | 5,906,176 | 1.0078 | 1.0039 | 1.1617 | 102.47 | 6.278 |
| L | 5,906,048 | 1.0010 | 1.0005 | 1.0491 | 122.24 | 5.969 |

All passed the ±5% arithmetic and ±25% steady wall limits.
[Cost data](costs.csv) separate traced update arithmetic, logical
tensor traffic and summed CPU, GPU event and wall time across updates.
Standalone estimates include shared preparation, ridge search and
validation. Logical bytes are estimates. One record took 6,144 bytes.
The measured batch cache including records took 56,778,240 bytes.
Timings cover a first query and the 960-row panel from prepared IDs,
including sender and cache work. They omit prompt rendering, external
retrieval and text emission costs. No end-to-end speed claim follows.

The resumed report carries forward the original peaks. Sampled host
PSS reached 3.90 GB, device 22.27 GB and their sum 26.17 GB. The
controller charged 747.09 s before resume including 167.42 s of smoke,
then 316.78 s, totaling 1,063.87 s against 9,000 s.

## Evidence and limits

The [runner](../../plan/r-018-run.md) at `d22caa2` used 891857 once for
training and 891858 once for evaluation. It stopped after C evaluation
because a NULL check incorrectly required zero single endpoints. Before
score inspection the 17 original files were hashed. The amendment at
`60515c6` retained the two registered zeros and exact symmetry. The
controller verified the prefix, rescored saved B/C evaluations and
wrote `RUN_L`. Only L was then fitted, once, on the saved training rows
with the selected ridge initializer reconstructed. L used the same saved
panel and resamples. No new exposure. The dispatcher returned exit 0
and a passing disk recount.

The review matched all 11 supplied evidence-file hashes against
`resume.json`, checked the runner source map, seal entries, paired orders,
validation, opposing digests and record reuse, and reproduced both
decisions from the stored metrics and fits. The review subset excludes
the original prompts, resamples, text outputs and weights. The full
prediction-to-score recount took place on the dispatcher. Preserve both
reports and evidence directories with the original manifest.

| Artifact | SHA-256 |
|---|---|
| Original 17-file manifest | `fd28db6243bc7dbf3f2f7d04cd6220e2429ce2ca6bd6988d2923b6ec64608892` |
| Training rows | `4357a1f0a6bd2c8d27f74f0f713388c71d52bcc8169fe768093249fd73feca38` |
| Evaluation panel | `4d6bd1004352bb64a3d357c0874e595995721594aa3614da8dbc96a36db40aad` |
| Resumed report | `a831e9cadeec71fae45b1706a872ac94ece24556c237427a4235b1019e1cb1c2` |
| Scores | `d348b794cf014fded822aff4cde19195be5aad16727ba119372decdff22aa6a5` |
| Review archive | `2f7e02c201884d08f07b4acec1c4da5d7475f0ab0286468b939e6074d3288b5e` |
