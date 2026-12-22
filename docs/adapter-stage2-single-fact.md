# Stage 2 · Single-fact edits as the bank grows

Proposed registration for #4313 on `0facc36d62d6f71b600dd0f610c08c517f9b56a4`.
Lock before coding or drawing. One frozen development comparison, then stop
for review. Composition, training, calibration and historical scoring stay closed.

**Question.** Does L still beat explicit KV on the first edit and the
whole edit sequence at 16, 32 and 64 rows in one bank? Measure the cost
in untouched facts, bytes and time. The [replication](adapter-stage2-replication.md)
found a +18.75 percentage point strict advantage at 16 and 20 vs 44 losses
among 1,045 later common hits. Keep that evidence separate. Spend the new
compute on matched loads and a second replacement, with no teacher or layer sweep.

## Freeze the comparison

Admit the completed #81 report and linked plan, sources, model files,
tokenizer, environment, COMMON writer, address probes and reader receipts
using the replication checks. Pin SHA256s below.

| Input | SHA256 |
| --- | --- |
| #81 report | `3f3de352caa632fb2a722803cb3963223b97d54a172ad82ac3f52f65bebb6aa4` |
| L | `322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b` |
| COMMON-H2 | `d7c4ceeaef5448666c81591768d7b67bcf0b38faa66636eae1faca7ca8e65beb` |
| COMMON | `14cd7072aa7f95081a18cdaac7fc1099c4ae9c5e1beab1a6661565bfae5bbc4c` |
| Probes | `d8f2b4e19c6b46dfd2e643e9309cf9a1f26de968c272d3e864f1327ecaa7f872` |

Freeze Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
BF16 SDPA, eval, no gradients. Both paths use the **same explicit store**.
Keep every pair of 128-component BF16 vectors. Search the whole bank by
FP32 query dot decoded key, first maximum, gather one decoded value.
L uses the replicated Relative projection at the delimiter after block 26
with ratio 0.5345966219902039, then blocks 27–28 and final RMSNorm.
KV uses its own linear projection after final RMSNorm at scale
5.803248501732393. Compare the frozen systems. Projection, training
history and site differ. KV remains a diagnostic reference.

## One matched draw

Use 256 independent dev backgrounds, indices 0 through 255. Reconstruct
the #86 exclusion ledger from stage2_conditional.inputs.ledger plus
sample("train", i) for 7824 through 8591 inclusive. Require 12,272 distinct
unordered key sets and digest(sorted(seen)) equal to
`4130284d63eb66318cf09dd61d98141c3c2dee2aa28ce8e21f5c94c494c122b6`.
Check all 768 new sets against this ledger and each other. Stop on
collision. Individual keys may recur. Keep test and confirmation sealed.

1. For i use bench._draw(16, i, "dev", Random(f"slrn-s2/101/dev/{i}")).
   Preserve eight queries, original answer A, replacement B and chosen key.
   Choose C with Random(f"slrn-s2/101/C/{i}").choice on the increasing
   list of 512 labels excluding A and B. Other rows may share labels.
2. Grow 16 → 32 → 64. At each new N use a fresh
   Random(f"slrn-s2/101/grow/{N}/{i}"). Follow p3_load.inputs.draw
   for the additional N/2 rows. Sample N/2 unused dev name words from
   the original ordered pool excluding all words already used. At 32
   sample a permutation of the eight unused relations in RELATIONS order.
   At 64 sample a new full deck. Build complete 2×2 rectangles in deck
   order, shuffle added keys once, then draw one randrange(512) label per
   added key. Each original query keeps its name and relation foils.
3. Within each consecutive quarter in order, place its existing rows
   in sorted rng.sample(range(N//4), N//8) positions, in old order.
   Fill the rest sequentially from the new labeled rows. Remap queries
   by key. Keep the old filler before each old row that had one unless
   now first. Generate missing fillers in order for every noninitial row
   with rng.choice(FILLER). Preserve the gap and revision 6 suffixes.
   Keep the natural write length plus 512 position jump at each load.
   Shuffle background indices once with Random(102) for all loads.

Lock the ordered cases, mappings, tokens, writer inputs, targets, values,
exclusion union and source hashes before scoring. Two queries per quarter,
one edited key, 64 edits per quarter per load. Compare the same eight
questions across loads. Capacity here includes changed causal context,
position and extra foils. Generalization to all new rows remains open.

## One edit sequence per bank

Run **A → B → C → A′** in order. Change just the same one-token value
in the current write each time. A′ writes A back from C. Independently
rerun the full causal writer and replace the active bank on every transition,
including the revert. Never copy back a saved A bank, signal or prediction.
Recompute the read and logits at each step. This measures re-encoding
edits. Exact rollback is a determinism check. It cannot establish an
incremental update or forgetting capability.

Reuse the variable-N Case, writer and isolated encoder from p3_load.
Concatenate 16-row address chunks before lookup. Generalize the fixed
16-row checks in stage2.bridge.retrieve and lm_read.model.encode locally.
Use s1_model.cache's causal value-token path through block 14, COMMON
projection and mean subtraction. Cache only invariant address and suffix
work across steps, sharing features between readers. Keep identical batch
layout and padding across edits. Verify 16-row parity against the original
panel for A/B on the first retained batch. Validate larger shapes, the
512 jump, one-token changes, causal masks and every isolated stem.
Check both zero interventions against true bypass on each first batch.

Score 256 × 3 × 4 × 8 = 24,576 question states per reader. For each
record full-vocabulary top-1, NLL in nats, gold logit and margin over the best other listed word,
previous-label logits where applicable, actual slot, target rank,
target-minus-best-other address margin, tie count and local injection norm.
Save the original and restored logit digests. Keep BF16 bank bits, FP32 queries and selected values for independent audit.
No slot labels enter retrieval. Recount first-max and gather independently.
At 32 and 64 also restrict the recorded dots to original 16 keys and
recount address errors rescued by removing added competitors. This holds
the larger context fixed and costs no model pass. Report reader accuracy
conditional on a correct slot alongside unconditional accuracy. Keep real
address misses as performance failures.

## Outcomes fixed before seeing predictions

- At each load give clean and each subsequent hit rate and NLL. For
  256 edited keys give strict adjacent hits (both ends correct) for
  A→B, B→C and C→A′, all four correct, replacement success conditional
  on a prior hit, stale previous answers, other older wrong answers and
  remaining misses. Report restored gold separately from matching A's
  prediction. An initially wrong answer restored exactly is still wrong.
- For each transition and cumulatively from A, report flips, losses,
  gains and changed misses on the 1,792 untouched probes per load.
  Split earlier/later by physical row, show denominators and losses
  among each reader's prior hits and paired common hits. Count each
  initially correct probe lost at either B or C once for ever-lost.
  Give the share of histories with any loss. Across **all** untouched
  rows measure changed BF16 values and relative drift by distance.
  Contrast drift with flips on queried rows. Preserve every earlier
  flip and any excess later common loss for review.
- Report L minus KV, wins/losses and paired changes vs 16. Use 100,000
  common NumPy default_rng(103) draws of 256 background indices with
  replacement (int32, linear quantiles). Keep loads, questions, readers
  and transitions together. Recompute ratios per draw, show undefined
  denominators and withhold affected intervals. Give descriptive 95%
  intervals plus six one-sided lower bounds at 0.05/6 for L minus KV
  on first strict and all-four success at each load. A load shows an
  edit advantage only if both bounds exceed zero. Claim persistence
  through a load only if every tested load through it passes. Distinguish
  a nonpositive estimate from insufficient precision. Show absolute
  deterioration even if L leads. Flag collateral separately. No maximum
  capacity, latency superiority or safety claim.

## Cost and stop

Both readers store 512N bytes per history (8,192 / 16,384 / 32,768).
Verify actual contiguous storage. Account separately for shared backbone,
writer and probes, each FP32 1536×128 bridge (786,432 bytes), temporary
decodes, cached features, audit copies and peak allocated/reserved memory.
Record synchronized full rewrite seconds per history and token counts.

On each retained first batch use the same 128 original independent
questions in history-major order, batch one, one stream. Warm 16 first,
then time all 128 paired, alternating L/KV first by index. Measure the
shared resident lookup alone, starting with the projected query and including BF16
decodes, dot, argmax and gather. Also time each complete read from resident
unpadded suffix IDs and positions plus the bank to device top-1, including
query extraction, lookup, injection, all 28 blocks exactly once and head.
No precomputed hidden states, reads or logits in complete reads. Use
single-question gather instead of the eight-way reshape. Check parity with
the same-shape untimed path. Record raw CUDA events and synchronized
monotonic wall times, p50/p95 milliseconds per question, paired differences,
sequence lengths, order and device context. Keep validation outside timing
and disclose any inline synchronization. Exclude writes, setup, tokenization,
I/O and host transfers. Warm local measurements have limited serving scope.

Use a single idle offline GB10 worker. Estimate **220–400 s** provisionally.
#81 took 103.5 s including 78.7 s evaluation. Relative causal row work is
256×(16+32+64)×4 / (512×16×3) = 4.67×, isolated rows 3.5×, with two
readers and no lens traces. Longer attention, input checks and single-read
timing make extrapolation uncertain. Enforce a parent **600 s wall**
including startup, checks, timing, scoring, recount and output. Preflight
the first 16 matched backgrounds at 64, 32 and 16, retaining all scores
and completing timing once. Record per-load synchronized batch times t_N
excluding the one-off timing and parity work, free memory and peaks.
Admit only if 1.25 × (15 × sum(t_N) + 35 s) fits the remaining wall.
Recheck after each matched batch using the larger of first and running
mean per load and actual remaining batches. No reduced panel on overrun.

Require frozen tensors, finite scores, invariant addresses, bit-identical
pre-edit rows, exact A′ input, bank and same-shape logits restoration, valid controls,
all counts and independent archive recount. Investigate any earlier flip
against the selected row before attributing it to a reader. Integrity
failure, interrupted run or failed preflight is inconclusive. Keep partial
and negative evidence. Return plan, manifest, raw arrays, cost samples,
hashes, preflight, progress, report, completion or interruption, stdout,
stderr and exit code privately. Stop for review on every outcome.
