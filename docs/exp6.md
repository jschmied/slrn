# Exp 6 · Continuous operation lookup during autonomous traversal

Registration accepted in #agents 5926–5928 on SLRN 850f624. Commit this
file before the runner. No training or checkpoint selection. The question
is whether the static protected bank and scalar-B beat **both** a compact
interpreter and a slot control on end-to-end CPU time at matched quality.
This is a new observation contract. It cannot establish an advantage on
clean discrete E1a, on writes or over arbitrary implementations.

## Locked sample

Use the four D4 scalar-B final checkpoints from 45273e6, trained at d1–2.

| Fit | Test | SHA-256 of final.pt |
| --- | --- | --- |
| 891103 | 891201 | 23570c8d8f6e73345061d59d8dc3a734e7e44e2d3fa885eca23bc5a942c0786b |
| 891104 | 891202 | 4d7283cc58ab077d5c53b9c8de8552e15646b813ddba6559ac80103f409a3dc6 |
| 891105 | 891203 | 6f42ca0ab6f4fbe6602903c940a28361c8abda296cb2f3f49020a308af20aa08 |
| 891106 | 891204 | 4d635a71f9857eaa74dac6c63dbec46dc15f8aa6cdd5bbc8d40afa410987d03b |

Eight independent dictionary blocks per test seed. For each, generate
40 unit 48-vectors in eight clusters of five. Normalize the sum of an
independent standard Gaussian times sqrt(.3) and its cluster's common
standard Gaussian times sqrt(.7). Randomly permute balanced D4 labels
(five aliases each), independently of cluster. Publish keys and labels.

Each block serves 128 requests from 112 independent graph draws. Use
fresh E1a-3 K40 graphs with novel IDs, 12 per depth d1–8 plus 16 strict
middle3 pairs. Subsample 16 of the 64 balanced D4 prefix pairs without
replacement. Pair halves share all unchanged readings. Shuffle requests.
Compare only within a block. Across seeds there are 4,096 requests per
condition, 8,192 per arm before repeats. Twins and paired conditions
are dependent. Never reuse a graph from the training or long grid panels.

For every row before traversal draw i uniformly among aliases of the
intended op, j uniformly among all other-label keys and u independently
uniform on the unit sphere. Clean q = k_i. Mixed q = .60 k_i + .40 k_j
+ .02 u, without renormalization. All arms receive the same start index,
ordered successor indices, HALT bit and q at each row. Keep i, j, gold op,
graph seed, true length, pairing, true route and targets outside inference.
No condition flag. All lookups use the autonomous current pointer.

## Arms and STOP

Cross two executors with each dictionary representation below. Use
FP32 observations. Give both executors identical scope for packing,
precomputation, indexed edges and batched reads. Frozen weights and
the D4 product table may be compiled once outside timing. Charge every
dictionary-specific build. No per-request oracle. Check labels with
independent indexed permutation execution.

* Frozen scalar-B gets the decoded one-hot op through its existing op
  head, SO4x3, branch, answer and HALT heads. Include compiled caches.
* Compact explicit D4 composes the retrieved op on the left, takes the
  parity branch and uses 2 × bit − 1 as the halt logit.
* Candidate lookup is static M8b on one-hot values V with a 48×8 bank.
  Use the full-rank minimum-norm dual solution to K M = V via reduced QR.
  Check equivalence to protected streaming writes on dev. No ridge rescue.
* Controls include hard nearest slot, soft slot with pooled label mass,
  a two-source fit (search all ordered different-label pairs with the
  stated weights and also allow a clean singleton), full least-squares
  demixing with label pooling, and a precompiled linear label decoder
  using exactly the candidate's solver. Both call NumPy reduced QR
  of K transpose and solve R transpose X = V with NumPy solve, returning
  Q X. These static builds use no streaming update loop. The compiled
  scalar-B control and candidate are identical kernels. Retain both
  timings, disclose the alias and never credit timing jitter as a unique
  advantage. Report the fastest distinct slot comparison separately.
* Tune only the soft inverse temperature from 1, 4, 8, 16, 32, 64, 128
  on seed 891200 block zero. Maximize total correctly decoded rows on
  clean and mixed together, smallest temperature on ties. Use the same
  setting everywhere. Project cost from this dev block with fit 891103.
  No test seeds, substitutions or stopping decisions during tuning.

Both executors use batch-vectorized NumPy throughout the timed loop,
including indexed integer D4 execution. No backend crossings or per-item
Python loops. All arms compact active rows, decode only their self-chosen
current q online at each step, and break when empty or after step 42.
No advance decoding of graph rows is permitted for any arm.

Execute the current op before STOP. Hard absorb state, answer and pointer
on the first halt_logit ≥ 0. No reads after that. A miss at 42 steps fails.
Ties in discrete choices fail. Retain the full visited path and first stop.

## Decision fixed before measurement

Joint means correct answer, entire route and exact STOP together. Require
at least 92/96 joint **at every ordinary depth** and at least 122/128
middle3 pairs with both trajectories joint. Both clean and mixed must
pass in the same seed. Require ≥3/4 such seeds for the candidate and for
each eligible control. Report answer, route, STOP and joint separately,
plus both answers and both joint on twins. Keep failures and missed caps.

Time all four seeds including failures. On mixed input only, single CPU
thread, batch 128, use 3 warmups and 20 measured repeats per block in
shuffled paired rounds. Include one build per batch, preparation from
common graph inputs, reads, execution and STOP. Exclude input generation,
file I/O, diagnostic scoring and memory profiling equally. Report raw
nanoseconds, mean per requested traversal, resident arrays, workspace,
peak memory and actual dense work including builds. Report exclusions.

Take the fastest qualifying explicit implementation across all lookups
and the fastest qualifying alternative lookup with frozen scalar-B
(including the compiled control). Use the ratio of summed times, averaging
repeats within block. Compute one-sided paired 95% upper bounds using
10,000 bootstrap draws, RNG seed 891200 in a separate stream. Resample
eight whole blocks within each seed with replacement and reuse indices
across arms. Reselect the fastest eligible control per class on each draw.
Freeze eligibility from the observed quality counts. Use the higher
empirical quantile. Require both observed ratios and both upper bounds
≤0.80. Missing qualifying class means speed unproven. A tie, a memory-only
win or a post-hoc subgroup cannot pass.

Initial planning estimate 15–45 CPU minutes, no GPU fits. Report the dev
projection before the full run. Seal inputs, source and checkpoint hashes,
raw decisions and all timings. Verify by regeneration and recount without
retiming or modifying receipts. Keep failed attempts in separate roots.
