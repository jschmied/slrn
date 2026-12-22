# Stage 2 · Does the writer lose information from spacing or extra context?

Register on `b44c1425b09d1d83f19636987f7798f67a949f8c` before drawing
or scoring. The [value cross](adapter-stage2-value-position.md) localized
the larger 16-to-64 loss to the retrieved vector. Change only how the
writer encodes the same 16 records. Give every reader the same addresses,
selected slots and retrieved signals. Stop for review.

## Lineage and draw

Verify [#90 compass](adapter-stage2-compass.md) report SHA256
`a7b518e1c095938316a63777a459a0c145f423de3118617f59d7028e36f9930e`,
the completed two panels, hashes and upstream chain through #89, #88,
#87 and #81. No historical scores enter the new evaluation. Rebuild
the #88 exclusions and draw keys, including 32-row intermediates, add
all #89 and #90 key sets. Require 14,384 distinct unordered sets with
sorted digest `9905c14e6e4ad4d8649204185f4090dae1fd2497b1db7576b055069445e12aa8`.
Keep test and confirmation sealed.

Use 256 fresh development backgrounds. For i = 0…255 repeat the #88
nested 16, 32, 64 draw and rendering, replacing seed component 104
with 109 in both dev and growth streams. Reserve 32 without scoring.
Reject any collision against the prior or within this draw. Require
15,152 sets. Shuffle once with Random(110). Retain the same eight
questions, two per physical write quarter at both sizes. Pin all cases,
input IDs, maps, slots, targets, starts, order, model, code and plan
before scoring. No edits, training, teacher, recalibration or text search.

## Four writes on a common batch shape

For the unedited 16-record history, map the header
to the identical 64-record header. Split the remaining short tokens into
16 contiguous pieces ending just after the period of each record. This
includes the preceding filler except on the first piece. Map each piece
to the equal-length slice ending just after its own period in the long
history. Require identical token IDs, a strictly increasing map and exact
alignment of every original value slot. New tokens before the first
retained record are extras. These maps never depend on the questions.

Use batches of 16 histories, padded on the right with zero to the batch
maximum long width for **all** writes. Run the #87 original causal COMMON
writer through block 14 with explicit position IDs, fresh from embeddings
for each condition. Keep the same causal kernel and batch shapes.
Padding is after every consumed token. Its positions continue from the
last real position. No inserted token is visible in A, B or C.

| Write | Visible tokens | Position IDs |
| --- | --- | --- |
| A | Short | Consecutive from zero |
| B | Short | A plus long minus short token length for this history |
| C | Short | Exact mapped long positions, gaps contain no tokens |
| D | Long | Consecutive from zero |

B translates the whole sequence while preserving all relative distances.
It checks sensitivity to a common absolute offset, including finite
precision. C changes the geometry to that of D. The comparison C to D
adds preceding tokens with every retained token's position fixed.
It includes changes to attention normalization, filler and causal
history. It cannot separate token count from the identities of distractors.
This decomposition follows one intervention order. No independent
interaction or pure semantic effect can be inferred.

## Common store and read path

Use frozen BF16 Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, #88 SDPA, tokenizer,
runtime, address probes and centered COMMON projection. In all four
conditions store just the 16 original rows in short order. For D extract
all 16 mapped slots, including unqueried rows. Use a contiguous BF16
16 × 128 key array and equally sized value array (8 KiB together).
This is a writer diagnostic at fixed retrieval load.

Compute #87 isolated keys and query once using the short history and
its natural suffix start (short length + 512). Keep the clean isolated
question unchanged. No write or gap tokens in its context. Take the
first maximum of FP32 decoded-key dots. Use those same indices to hard
gather each bank. Never use target indices in lookup. For each write
in A, B, C, D order feed the identical actual signal to these #81 readers.

- L is primary, after block 26, relative norm 0.5345966219902039.
- H is diagnostic only, FC256 after final RMSNorm with L's norm ratio.
- KV is the explicit reference after final RMSNorm, scale 5.803248501732393.

Pin the #81 weight hashes. Use a clean prefix at each site and finish
the frozen computation separately. Save lookup evidence, key and bank
bits, query, selected slots, actual signals, positions, clean prefix,
input and full logit digests, top and rival IDs, gold, space and rival
scores, NLL, margins and realized relative norms. Recompute lookup and
gathers independently. Report all rows and the correctly retrieved subset
with denominators. Withhold writer attribution on any wrong slot.

On the first retained batch verify A and D against #87 rewrite on the
same padded IDs and selected record positions. Check zero against true
bypass at all three readers. Require identical clean prefixes and input
hashes where shared. Test causality, gap placement, offset alignment and
an intentionally wrong map on CPU. Keep numerical differences between
A and B as outcomes. Drift, control failure or nonfinite evidence makes
the diagnostic inconclusive.

## Paired decisions

Score full-vocabulary hits, 2,048 per cell per reader and 24,576 total.
Take paired differences per question in percentage points, then average
within background. Positive values mean loss. Register seven per reader.

| Effect | Definition |
| --- | --- |
| Total writer loss T | A − D |
| Position geometry P | A − C |
| Added context X | C − D |
| Difference X − P | 2C − A − D |
| Uniform shift U | A − B |
| Remaining position change S | B − C |
| Quarter contrast Q | T in last quarter minus T in first |

Check T = P + X and P = U + S. Use one NumPy default_rng(111) draw of
100,000 paired resamples of 256 backgrounds with replacement, int32
indices, linear percentile intervals. For the 21 contrasts use two-sided
Bonferroni intervals with each tail 0.05/42. Give descriptive 95% intervals
for means, NLL and paired L minus H and L minus KV per write. Report
quarter hits and effects, signal cosine and relative L2 change from A
and C to D, gains, losses and changed misses on the registered cell pairs.

Require a positive adjusted lower bound for T before attributing a loss.
Then call added context larger only when X and X − P have positive lower
bounds. Call position larger only when P has positive lower bound and
X − P has negative upper bound. Otherwise leave dominance unresolved.
Report offsets even if they oppose the total. Q above zero by its lower
bound supports larger last-quarter loss. A bound spanning zero cannot
prove invariance. S can include residual absolute differences. No reader
selection or maximum capacity claim.

## Budget and return

One idle offline GB10, fresh output, parent-enforced **600 s** including
setup, controls, recount and output. Estimate 160–320 s based on #88's
86 s with two unequal-width writes and eight read paths per batch.
Here four long-width writes and twelve reads share one lookup.
Retain the first complete batch and log its controls separately.
After each batch require 1.25 × (remaining batch count × larger of
first and running mean synchronized batch seconds + 45 s) to fit.
Preserve partial evidence on any stop. No reduced panel. Return pins,
manifest, arrays, seals, controls, timings, peak memory, report,
completion or interruption, stdout, stderr and exit code privately.
Stop for review on every outcome.
