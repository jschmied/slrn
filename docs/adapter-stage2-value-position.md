# Stage 2 · Does the 64-row loss follow the value or the question position?

Register on `0babeba6e8d7fb3872589f438d60247352e2e946` before implementation
or generation. One frozen, paired development diagnostic. Stop for review.

In the [single-fact screen](adapter-stage2-single-fact.md), lookup was
exact. Between 16 and 64 rows L lost 172 original hits out of 2,048.
The first write quarter gained 74 while the last lost 117. Growing the
bank changed both the causal history that produced the retrieved vector
and the starting position of the isolated question. Cross those two
inputs at the existing boundary **after lookup and before injection**.
Test the original answers only. No edits, composition, fitting, teacher,
recalibration, larger model, new lookup or historical rescoring.

## Lineage and draw

Admit the completed #87 sf1 receipt, completion, manifest, sources and
linked files. Verify its registration, stop, frozen state, controls,
#81 lineage and environment. Use the same frozen Qwen2.5-1.5B-Instruct
at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, tokenizer, BF16 SDPA,
COMMON writer, address probes and original reader files. Match all
model, library, CUDA and device pins and check the following SHA256s.

| Item | SHA256 |
| --- | --- |
| sf1 report | `18a73331522835b53536293735e98dcd05aa0c9fac7acfe0b31a719b3f091068` |
| sf1 plan | `9c28a51b8bfe425e154d115d8ec00477bb0faf55e020d26b40b4bc38fdf50b39` |
| sf1 canonical inputs | `e4187d795aaf7c7d9a3e1a63ddaf23a73dffdfb67d21ae2cf3c9c31f3ef4c6da` |
| L | `322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b` |
| COMMON-H2 KV | `d7c4ceeaef5448666c81591768d7b67bcf0b38faa66636eae1faca7ca8e65beb` |

Rebuild the 12,272-set prior as in stage2_single_fact.inputs.build,
then add all 768 unordered key sets from its draw(0) through draw(255).
Verify 13,040 sets and digest(sorted(seen))
`6063e26a6197f8e98c7072f444c6fad395df7f91b7c8cf87caa0901388b42ba4`.
Reconstruct keys only for exclusions. Keep test and confirmation sealed.

- Draw 256 new backgrounds, i = 0…255. Use bench._draw(16, i, "dev",
  Random(f"slrn-s2/104/dev/{i}")). Grow via the exact #87 grow algorithm
  through 32 to 64, changing only the growth RNG to
  Random(f"slrn-s2/104/grow/{n}/{i}") at each n. Leave #87 source intact.
- Check all three key sets against the ledger and each other, including
  across backgrounds. Stop on any collision. Reserve the intermediate
  32-row sets without encoding or scoring them. Expect 13,808 distinct
  sets. Shuffle indices once with Random(105), shared by every cell.
- Keep the original eight keys, labels, foils and query order. Verify
  the mapping into 64, two queries per physical write quarter at both
  loads, identical revision 6 suffix tokens, gold IDs and ends. Preserve
  the natural lengths and the 512-position jump at each load. Pin cases,
  maps, writes, isolated stems, starts, suffixes, targets, order, union,
  protocol and source hashes before scoring. Any renderer-generated edit
  or permutation is unused.

## The four cells

For each matched batch of 16 backgrounds, execute each natural load
once in order 16 then 64. Use #87 isolated, rewrite, suffix and lookup
on original writes. Keep one contiguous explicit bank per source with
all N BF16 key/value pairs of width 128 (512N bytes). Use the natural
query projection, FP32 decoded-key dots, first maximum and decoded
hard gather. Record the actual vector V16 or V64 returned for each
question. Never supply the target slot to the read path.

For P16 and P64 run the **same isolated question** starting at that
background's corresponding write token length plus 512. Recompute from
embeddings with these position IDs in every block. Use identical right
padding, batch shape and causal visibility. No write tokens or gap
tokens are visible to the question. Cache both sets of unmodified
delimiter paths through the L and KV sites.

| Cell | Retrieved signal | Isolated question path | Role |
| --- | --- | --- | --- |
| a | V16 | P16 | Natural short |
| b | V64 | P16 | Change only the retrieved vector from a |
| c | V16 | P64 | Change only the question position from a |
| d | V64 | P64 | Natural long |

In a, b, c, d order, pass the recorded signal by matched background
and question index into the specified path. No second search or
reprojection of that signal. Never reuse a hidden state after injection.
Use stage2.bridge.read with L first, then KV per cell. L injects after
block 26 at relative norm 0.5345966219902039 and completes blocks 27–28
at the chosen P. KV injects after final RMSNorm at scale 5.803248501732393.
L is primary. KV is the diagnostic reference. Score 2,048 answers per
cell and reader, 16,384 full-vocabulary predictions total.

Retain BF16 bank bits, queries, dots, selected slots, target ranks,
margins and ties. Save the matched vectors, starts, prefix and injection
input digests, top IDs, gold, space and strongest other listed logits,
rival IDs, NLL in nats, margins and realized local norms. Require identical
signal bits within each V and identical clean inputs within each P.
Check zero against true bypass at both positions and both readers on
the retained first batch. On that batch compare both diagonal cells
against independently assembled original-only #87 paths at the same
shapes, including slots, signals and full logit digests. Check earlier
layers, mask construction and positions in CPU fixtures, including an
intentional swapped-index failure. No extra dev panel.

Independently recount first maxima and gathers from stored evidence.
Wrong slots are outcomes. Retain all rows and separately report the
subset correct at both loads with its denominator. If any slot is
wrong, describe V as the complete retrieval path and withhold a
writer-specific conclusion. An implementation discrepancy, invalid
control, nonfinite score, parameter drift, missing evidence, timeout
or interruption makes the run inconclusive.

## Paired decision

Use full-vocabulary hit indicators. Compute differences within question,
then average the eight questions within each background. Positive drops
mean worse performance at 64. For each reader register six contrasts.

| Quantity | Definition |
| --- | --- |
| Natural drop D | a − d |
| Value drop V | ((a − b) + (c − d)) / 2 |
| Position drop P | ((a − c) + (b − d)) / 2 |
| Difference V − P | c − b |
| Interaction I | (a − b) − (c − d) |
| Write-quarter contrast Q | D in last quarter minus D in first quarter |

Check D = V + P per question. Q uses two questions per quarter per
background, assigned by physical write rank. Report hits, NLL, all
four simple effects, paired gains, losses and changed misses, and
these decompositions overall and by quarter where defined. Include
L minus KV per cell, vector cosine and relative L2 change, and top-ID
flip rates at fixed V. A small net position difference can hide
offsetting flips. Quartile breakdowns beyond Q, reader comparisons
and non-hit outcomes are descriptive.

Use one common NumPy default_rng(106) draw of 100,000 resamples of
256 backgrounds with replacement, int32 indices, linear quantiles.
Keep all questions, cells and readers together. Give descriptive 95%
intervals for hit and NLL means and paired effects. Use two-sided
Bonferroni percentile intervals with each tail 0.05/24 for the 12
registered contrasts across both readers. Express hit effects in
percentage points. Recount from saved rows before signing the report.

- Per reader require D's adjusted lower endpoint above zero to call
  the natural loss replicated. Otherwise give estimates and stop short
  of attributing a replicated loss. Q above zero by the same rule
  supports the larger last-quarter loss.
- Given replicated loss, call the value contribution larger only
  if V and V − P both have positive adjusted lower endpoints. Call
  position larger only if P has a positive lower endpoint and V − P
  a negative upper endpoint. Otherwise leave dominance unresolved.
  Report both contributions even if one offsets the other.
- If I excludes zero, emphasize the conditional effects. If either
  factor reverses direction across the other, show that explicitly.
  Dominance describes an average. An interval spanning zero cannot
  establish invariance. Do not select a reader by these diagnostics.

A value result motivates separating preceding content from write
position next. A position result motivates checking absolute offsets
and numerical sensitivity in the isolated path. Neither identifies a
specific mechanism or maximum capacity. No follow-up starts here.

## Budget and return

One idle offline GB10 worker, fresh output, parent-enforced **600 s**
including startup, checks, preflight, scoring, recount and output.
Estimate 90–170 s. The #87 16/64 scoring batches totaled 114.8 s,
including 55.0 s for four value writes per load. Here one write per
load supplies both positions. No latency loop or optimizer.

Retain the first complete matched batch, including all eight scores
per question. Log synchronized batch costs t including regular archive
work, with one-time controls recorded separately. Require
1.25 × (15 × t + 35 s) to fit the remaining wall after controls.
Recheck after each batch using the larger of first and running mean
and the actual remaining batch count. Preserve partial evidence on
any stop. No reduced panel. Return the registration, plan, manifest,
raw arrays, hashes, controls, budgets, progress, peak memory, report,
completion or interruption, stdout, stderr and exit code privately.
Stop for review on every outcome.
