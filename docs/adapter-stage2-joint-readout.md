# Stage 2 · Can one untagged readout retain both specialists' accuracy?

Register before any fresh draw, implementation, fit or scoring on
`5db98b189cb3fc91f2f994e2431a72953d8bac2f`. This is a private Track A
development comparison. In the [previous study](adapter-stage2-readout-fit.md)
L's independent specialist gained 24.27 percentage points over the
training-mean correction on independent writes, but lost 50.20 points
against the contextual specialist on late contextual writes. Test one
matrix for both kinds of raw writes at the same total update and label
budget. L decides the outcome. H and KV are descriptive secondary sites.
Stop for review. Keep composition, confirmation and test closed.

## Decision fixed before drawing

A is the contextual writer and I writes each complete record alone.
F is the frozen projection. A and I in the projection position denote
fresh specialists. J is a fresh balanced joint fit. In projection/input
notation J/A and J/I must use the **same** bias-free 1,536 × 128 FP32
matrix (196,608 parameters, 786,432 bytes) at a given site. The two
specialists together use twice that storage and require knowing which
one to use. No writer tag, classifier, routing, input-specific bias,
centering correction, learned scale or second matrix in J.

Use full-vocabulary top-1 hit differences in percentage points on the
same development questions, positive in favor of J.

| Required L comparison | Questions | Lower bound must exceed |
| --- | ---: | ---: |
| J/A − A/A overall | 4,096 | −3 pp |
| J/I − I/I overall | 4,096 | −3 pp |
| J/A − A/A late, physical slots 12–15 | 1,024 | −5 pp |

These are proposed engineering tolerances for halving projection storage
and removing the selector. Require a loss below three net answers per
hundred on each input. A quarter occupies one fourth of the average,
so the separate five-point limit prevents a concentrated late loss
from hiding in that average. The margins apply to absolute hit rates.
They are fixed independently of the new specialists' results.

Require **both** overall adjusted lower bounds strictly above their
margins for overall non-inferiority. Require the late bound as well
to call L retained on both inputs with late retention. Equality fails.
Keep each reader and input separate. Report each bound, the
worse overall point difference and the smallest bound minus its threshold.
A failed bound means retention was not demonstrated. It cannot establish
a capacity limit or prove inferiority. A bad control, any wrong lookup,
incomplete evidence or a deadline breach makes the comparison inconclusive.

For each required contrast form a paired hit difference per question
and average the eight or two values within each background. Use one
shared NumPy `default_rng(138).integers(0, 512, size=(100000, 512),
dtype=np.int32)` table. Resample whole backgrounds with replacement.
Take the linear percentile at probability 0.05/3 for each one-sided
lower bound, controlling the three L checks together by Bonferroni.
Keep all questions, including ties. No threshold adjustment after
inspection. Other intervals below are descriptive paired two-sided
95% linear percentiles using the same draws. These intervals condition
on one training panel, optimizer seed and assignment schedule.

With 512 development backgrounds the earlier L background-level SDs
for A/A − F/A and I/I − F/M imply rough one-sided widths of 1.35 to
1.78 points overall and 2.56 to 3.48 late (normal approximation,
2.128 × SD / sqrt(512)). These are planning proxies from different
contrasts. Joint-fit variance and power remain unknown.

## Admission and fresh data

Verify the completed rf1 report SHA256
`3dc3a9758957e09af91db4af52bd49d6d5d0cce2c5e24247664d68b41a1fbf54`,
its completion and plan links, 52 linked artifacts, both seals, source
pins, model, reader and parent chain through the earlier comparison.
Check its frozen state, exact retrieval and stop decision. Verify the
old pins individually while allowing the new module. Pin this plan,
current source, model and environment before training. Prior adapted
weights, means, caches, examples and predictions stay out of the new
fits and scoring. Use only the original frozen reader starts and fixed
COMMON constants. Use historical key sets solely for exclusion.

Reconstruct the ledger through rf1 seeds 128 and 129. Require 17,488
distinct unordered key sets and sorted digest
`43dcd37326a7d7a9a7dd8224304c31e61056fdd62d4ce064c557da391b26ed61`.
Use the revision 6 renderer. For each panel draw exactly
`_draw(16, i, split, Random(f"slrn-s2/{seed}/{split}/{i}"))`.

| Split | Seed | Indices | Processing order |
| --- | ---: | --- | --- |
| train | 133 | 0–255 | increasing |
| dev | 134 | 0–511 | shuffle index list once with Random(135) |

Require 18,256 distinct sets after both panels. Reject collisions
within or across panels or with the ledger. Keep split plus index as
identity. Require disjoint train and dev name pools with zero shared
names, keys, rendered stems, complete records or question sequences.
Report distinct counts, within-split repeats and coverage of the
shared 512 answer tokens. No replacements or skipping cases. Seal
the manifest, order and assignment schedule before fitting. Only
construction and separation checks may access new dev examples before
all fits are sealed. No dev selection, tuning or checkpoint choice.

## Fixed computation and schedule

Inherit the rf1 offline GB10 environment and BF16 SDPA
Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
Keep the model, tokenizer, frozen COMMON writer and centering, causal
tap, isolated pre-value keys, clean question path, both foils, 16 records,
512-position jump, eight isolated questions and two questions per
physical quarter. Batch 16 backgrounds. Right pad A and all 16 I writes
with zeros to the batch maximum short write length, positions from zero.
Keep physical order, 16 pairs of 128-component BF16 keys and values
(8,192 bytes per active bank). One FP32 dot lookup on decoded keys
per question, first maximum, shared across every projection and input.
Gather the actual stored row from each bank. Target slots are for
balancing and audit only. No replacement on misses. Use raw A and I.

Keep the rf1 frozen references and intervention code. Use L after
block 26 and H after final RMSNorm with relative multiplier
0.5345966219902039, differentiating through normalization. KV uses
the original COMMON-H2 linear injection at scale 5.803248501732393.
Keep the same BF16 addition and zero bypass. No teacher, backbone,
writer, probe or reader-site changes.

Cache detached training prefixes, both gathered signals and labels
once. Fit in order L, H, KV and within site A, I, J. Each fit starts
from a separate copy of the same site's F. Reset torch seed 137 and
AdamW for each copy. Only W learns. Use betas (0.9, 0.999), epsilon
1e-8, weight decay 0.01, no clipping. Minimize mean full-vocabulary
next-token cross-entropy over 128 labels. At zero-based step t use
LR 0.0005 × (1 + cos(π t / 64)), batch t mod 16 and pass floor(t / 16).
Use exactly 64 updates per fit without resets between passes.

### Joint assignment

For each train batch b and quarter q, both zero-based, shuffle the
list 0…15 of within-batch background indices once with
`Random(f"slrn-s2/136/{b}/{q}")`. Within each background take its
two questions of that quarter in original suffix order. On pass zero
give the first question A and the second I for the first eight shuffled
indices. Reverse that assignment for the remaining eight. Complement
every assignment on odd passes. Pass two repeats pass zero.

This gives one A and one I per quarter per background, four of each
per background, 16 of each per quarter per batch and 64 of each per
step. Each question sees A twice and I twice. Use this same schedule
at every site. Select the corresponding gathered signal in place before
the single readout forward. Never concatenate examples, duplicate a
label, mix vectors, or supply the selection mask to W. Save the masks
and per-step hashes of actual inputs and labels, including specialists.
Verify every one against the saved gathers, order and schedule.

The specialists see only their own input four times per question.
All fits use 2,048 training question rows and 8,192 presentations each.
Nine fits total 576 updates and 73,728 presentations. J sees half as
many presentations per source as each specialist. A negative result
cannot separate reduced exposure from interference.

## Evaluation and audit

At each site evaluate F, A, I, J in that order, each on A then I.
Run all 24 cells on the same 512 backgrounds, 98,304 predictions.
Use FP32 full-vocabulary logits, first maximum by token ID, natural-log
NLL. Report hits, accuracy, NLL and realized injection ratios per cell.
For each site report paired J/A − A/A and J/I − I/I with gains, losses,
changed misses and NLL differences. Keep cross-input specialist and
frozen cells visible. Report the worse overall accuracy across the two
inputs for each projection. No reader selection.

For each projection count questions correct under **both** A and I.
Also count A-only correct, I-only correct and neither. Compare J's
both-correct rate to the paired specialist reference (A/A correct AND
I/I correct on the same question). Report its paired difference.
Use all questions as denominator within each subset, never the product
of marginal accuracies. This is diagnostic, outside the three gates.

Report overall, each physical quarter, slot zero alone, slots 1–3,
all nonzero slots and correct lookups. Give descriptive intervals for
hit rates, NLL, paired differences and both-correct rates. For variable
subset sizes resample paired counts and divide by resampled question
counts, record undefined draws and omit them from percentiles. Report
empty subsets as unavailable. Break out identical A and I signals.
Require identical first-record bank rows on every background and
identical top IDs and scores under a fixed projection for identical
signals on the same questions. Report retrieval misses, margins and
ties separately on train and dev.

- Replay the A rewrite and reversed I processing on each split's first
  batch. Verify prefixes, all lookup dots, maxima, BF16 gathers, input
  and weight bindings. Check zero versus bypass for every available
  projection on that batch, including all 12 on dev.
- Seal training evidence before optimization. Check both raw-input
  logit parities with F before each fit, distinct storage, optimizer
  scope and finite nonzero gradient norms. Record every step, LR, loss,
  gradient norm and elapsed time, pass losses, displacement from F and
  prior budgets. Reject nonfinite states. Reload all nine FP32 matrices
  exactly. Verify frozen fingerprints and cache integrity. Seal all fits
  before any dev forward. Check final weights again after dev.
- Preserve inputs, lengths, positions, keys, banks, queries, scores,
  selected rows, masks, labels, top IDs, ties, margins, NLL, prefix,
  weight and logit hashes. Recompute decisions from saved arrays.
  Return all evidence privately with manifest, plan, parent and source
  pins, both seals, matrices, logs, controls, timings, peak memory,
  report or interruption, stdout, stderr and exit code.

## Time limit and stopping

One idle offline GB10. One 600 s wall deadline from parent start through
admission, checks, fitting, scoring, recount and output. Run one fit at a time with
15 synchronized wall seconds per optimizer loop and 135 total. Synchronize
before and after each loop and at every step. Include forward, backward
and optimizer work. Record CUDA event and wall seconds separately.

rf1 took 56.39 s for 16 training batches, 101.20 s for 16 dev batches
with 27 cells, 11.82 s for six fits and 41.37 s for everything else.
Its slowest train and dev batches took 4.33 s and 7.01 s rounded up.
Budget 16 × 5 s for train, 32 × 8.5 s for dev, 9 × 15 s for fits and
100 s for all other work. Total 587 s. This supports including both
secondary sites up front. It is an estimate, with no mid-run selection.

Record remaining time and admission at each check. For train and dev
use the larger of first and running mean seconds for that phase.

- After each train batch reserve estimated remaining train work plus
  135 s for fits, 272 s for dev and 60 s for remaining overhead.
- Before fitting and after each fit reserve 15 s per unfinished fit,
  272 s for dev and 60 s for remaining overhead.
- After each dev batch reserve 1.25 × (estimated remaining dev work
  + 45 s). Enforce the parent deadline throughout.

Stop on insufficient time or a failed check. Retain all partial and
adverse evidence. No reduced fallback. Stop for review on every outcome.
