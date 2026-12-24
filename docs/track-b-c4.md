# Track B C4 · Ordered transformations in matrix memory

Design draft for review on SLRN `976f5e4`. No runs requested. This is
a functional screen for CG-Joint. Require 2/2 new D4 primary wins in
the [replication](track-b-d4-s3-replication.md) and review of the design,
implementation and cost before a scored run. If only D4 replicates,
proceed on D4 alone after review. Explicitly report the S3 outcome and
withhold the cross-task claim. S3 alone cannot qualify D4. A shared
integrity problem or fewer than two valid D4 wins returns the design
for review.

## Hypothesis and choices

Can a learned SO4x4r action update an M0 bank so that reading a key
recovers its own value after exactly the operations since its write?
The primary test changes one suffix while preserving the product of
the **entire** operator stream. Querying the same bank at a second key
must recover the unaffected answer. A global product plus static
bindings cannot distinguish these paired histories.

Start with D4, the primary [transfer task](track-b-d4-s3.md). It has
eight values, a central swap difference and an informative Q control.
This changes the original [Q8 sketch](plan/09-later-experiments.md).
Use [stage-1 M0](track-b-stage1.md) addressing and additive writes.
Train fresh weights. No learned decay, second read, overwrite, extra
workspace recurrence or attention. Reserve comparisons with Delta,
attention, larger loads and other groups for separate registrations.
A positive result here establishes feasibility at the stated loads.

## Public events and label oracle

One bank per history. Use N = 1, 2, 4 distinct keys sampled in order
without replacement from the 24 (relation, symbol) pairs in stage 1.
Draw independent uniform values in D4 with replacement. Offer only
WRITE(key, value), OP(token) and QUERY(key). Never provide a target
position, lag, group coordinates, suffix, pair flag or other answer.
Shuffle request order. Query each written key independently against
one immutable terminal bank. No feedback or query writes.

Use the six D4 token meanings and left multiplication of the transfer
task. For each law separately store the value at WRITE. At OP update
every present value by g ← t g, or z ← z + step(t) mod 8 for Z8.
QUERY returns that entry. A second oracle multiplies explicit square
vertex permutations on the suffix after each write. Check cyclic
answers by independent suffix sums. Require agreement for every event
history, including the empty suffix. Use independent random permutations
of the six OP IDs, eight WRITE value IDs and eight output classes. Use
the same hidden integer for a value in the two laws, identical public
histories and independent fits. The two labelings never enter one fit.

## Memory and readout

For d = 16 or 12, start M = 0 of shape 32 × d. Define a column address
a(k) = unit(E[x] A_r) and value column v(y) = tanh(V[y])/4. Use stage-1
unit with epsilon 1e−6. With T the block-diagonal token matrix acting
on value columns, implement the following exact chronological updates.

| Event | Update or output |
| --- | --- |
| WRITE(k,y) | M ← M + a(k) v(y)ᵀ |
| OP(t) | M ← M T(t)ᵀ |
| QUERY(k) | h = Mᵀ a(k), logits = 4 unit_rows(W) h |

This gives h = Σᵢ ⟨a(k),a(kᵢ)⟩ Pᵢ v(yᵢ), where Pᵢ multiplies only
later operators, latest on the left. Keys stay fixed. No normalization
of h, head bias, token skip, oracle addressing, history cache or stored
per-key states. Score the serial implementation. An optimized scan
must first match its states, logits and gradients. Count its scratch.

| Arm | d | T parameters | Trainable total | FP32 bank |
| --- | ---: | ---: | ---: | ---: |
| SO4x4r, primary | 16 | 96 | 3,680 | 2,048 B |
| Q, C, each | 16 | 96 | 3,680 | 2,048 B |
| SO4x3, secondary | 12 | 108 | 3,628 | 1,536 B |

Totals are 256 for E, 3,072 for A, 8d each for V and W, plus T.
Use the registered restricted planes, full three-lane SO4, four
quaternion left actions and four pairs of commuting complex rotations.
SO4x3 uses a compact M0 value axis. Keep the M0 divisor 4 in all arms.
The value norm bound is √12/4 for SO4x3 and 1 for the other arms.
Report address and read temporaries,
logits, table construction, optimizer, peak bytes, counted work and wall
time separately. No equal-compute claim.

## Histories and paired interventions

L counts OP events. Gap 0 precedes write 1, gap i follows write i
and precedes the next write or the end. Allocate L iid uniform tokens
by choosing a uniform weak composition into N+1 gaps, subject to the
rules below. Draw by allocating the required minima first, then a
uniform weak composition of the remainder. For each selected gap
reserve two slots and pick a uniform adjacent site within the gap.
Replace that pair uniformly from ordered noncommuting token pairs.
Swap at the chosen sites to make a twin. Randomize orientation. Keep
writes, queries, token counts and all other positions fixed.

* **One swap.** For N = 1 set j = 1. Otherwise choose j uniformly
  from 1 through N−1. Swap in gap j. Keys 1 through j must change and
  later keys must stay fixed.
* **Two swaps.** Choose j uniformly from 1 through N. Swap in both
  gaps j−1 and j. Only key j changes. Include j = 1 as a boundary
  check and report interior and last targets separately. The primary
  N = 4 panel gives equal counts to all four j. At N = 1 the first
  swap acts on an empty bank, so this is a sanity check.
* **Ordinary.** No planted pairs or gap minima. Include a separate
  lookup-only panel with L = 0. Query all keys even when answers repeat.

Every noncommuting D4 swap multiplies the product by central r².
Two factors cancel for earlier keys and the global product. A write
between them sees just one. For example, read r,s, WRITE(k,e), r,s.
The twin reads s,r, WRITE(k,e), s,r. Both full products are identity,
while k changes from r³s to rs. Check the exact affected sets and global
product on every pair. Z8 answers always stay fixed. This cancellation
argument does not extend automatically to S3.

At L = 256 and 512 reserve the last 128 OPs as an identical iid tail
after all writes and swaps, separate from the allocation above. Include
the same tail rule for ordinary histories. The target and perturbations
lie outside the final local window. Record actual lags. For two-swap
N ≥ 2 also compare j with its cyclic next key in the **same** history
when answers differ. Report the eligible count and strict both-query
accuracy separately per orientation. Do not select training examples
by their answers.

## Proposed fixed budget

Reserve 833100 for CPU fixtures, 833200 for a disposable GB10 cost
probe and 833300 for one scored screen. Use NumPy default_rng(base)
for OP, WRITE and output permutations in that order. Use base+1 for
Torch initialization, +2 training, +3 diagnostics, +4 finals and +5
paired bootstrap. Fingerprint before fitting. Initialize E, A and V
at the stage-1 Gaussian scales 0.2, 1/√32 and 0.8. Draw W by the
transfer head convention and T by its calibrated 0.1 displacement.
Draw shared arrays first at width 16 and slice for width 12. Share
all common initial arrays and all inputs. Reset each fit and optimizer.

* Warm up with 100 cycles of N = 1, L = 0,1,2,3,4 in order. Write
  first, then iid operations. Main training uses 50 cycles of a fresh
  permutation of all 15 (N,L) cells with L = 8,12,16,24,32. Each
  update has 192 histories. In main batches mix 64 ordinary, 32
  one-swap pairs and 32 two-swap pairs, then shuffle. Minimize mean
  final cross-entropy over all requests. No intermediate supervision.
  Use the transfer FP32 deterministic AdamW settings, clipping and
  cosine schedule over the same 1,250 steps. Eight fits total.
* After all fits, evaluate lookup without OPs and ordinary and paired
  panels at L = 8,32,64,128,256,512 for each N. Use 1,024 ordinary
  histories and 1,024 independent twin pairs per intervention per cell.
  At L = 0 enumerate all 192 single bindings and draw 1,024 banks
  each at N = 2,4. Label single-binding recall as seen support.
  Balance j within one count. Keep uniform random values. Report class,
  key, gap, site and answer frequencies. Reject duplicate public
  histories within and across main training, diagnostics and test including twins and reordered
  queries. Exempt short warm-up and singleton exhaustive recall.
* Before opening finals, use separate diagnostic panels of 256 ordinary
  banks each at N = 1,2,4 and L = 8,32 plus 256 N = 4 lookup banks.
  Require C cyclic item accuracy ≥95% in each cell. Otherwise stop as
  a failed control. No tuning or substitution. Count L = 512 only as
  extrapolation. Measure actual end-to-end costs on disposable data
  before approving the schedule.

### Planning estimate for eight fits

Reweight the D4 probe (`c72c2a9a`) for two laws and these four arms,
100 warm cycles (use the L1 timing also for L0) and 150 updates per
main length per fit. At transfer vector cost this gives **38.7 s training**
plus **14.5 s evaluation** on GB10. The latter uses 27 batches of 192
per load and positive length (5,120 histories rounded up), three loads,
six lengths, serial plus table time. This excludes lookup, diagnostics,
data generation, sealing and independent replay.

For C4, each OP uses 32 times the vector transition MACs, 2,048 at
d = 16 or 1,536 at d = 12. Scaling both entire timings by 32 gives a
28.4 minute planning scenario, neither a bound nor a measured runtime.
Kernels, batching, memory traffic, writes and queries can change this
substantially. Size probe 833200 with one law per arm, batch 192,
one warm-up and five timed repeats per update shape (five warm and
15 main) and per forward shape (three loads by six positive lengths,
plus lookup). Synchronize and record peak allocation, medians and
dispersion. Project eight fits and the complete evaluation separately
from actual timings before committing GPU time.

## Decisions and failure diagnosis

1. Require independent labels, exact intervention checks, finite weights
   and logits, correct seals, resets, causal isolation and recount.
   Count ties as misses. Any C both-correct on a changed same-key
   pair triggers review with FP64 count-based replay. A commuting
   update must give identical outputs at each key across the pair.
2. Require ≥99% no-OP item accuracy and ≥99% cyclic item accuracy
   separately at each load, length through 256 and panel type for C
   and each compared arm. Require ≥99% D4 ordinary items and ≥99%
   strict changed pairs per swap type at N = 1 for the proposed winner
   through 256. A failure limits interpretation to lookup, cyclic or
   single-write composition. Report every arm including Q and C.
3. Primary endpoint at N = 4, L = 256 is the fraction of two-swap
   pairs for which **all eight answers** are correct, including the
   changed key in both histories and all unchanged keys twice.
   Require ≥95% for SO4x4r. Also require ≥95% strict all-answer pairs
   on each swap type and ≥95% ordinary item accuracy separately at
   N = 2,4 for every L through 256. Require ≥95% on the distinct-answer
   query check per orientation there. Empty eligible sets give no
   verdict. Apply the same functional thresholds to each other arm
   when reporting its own pass. Report changed-key both-correct,
   unchanged-key flips and accuracy, all-key exact counts, tie counts,
   margins and NLL. No averaging away a missed cell.
4. Report functional success separately from a primary advantage over
   Q. For advantage require functional success, valid lookup and cyclic
   controls for both, and ≥2 pp primary gain with positive lower 95%
   bound from 10,000 paired whole-history-pair resamples. If Q fails
   single-write D4, any gap includes composition failure. Never assign
   that gap specifically to binding. Report SO4x3 separately. It cannot
   replace a missed primary. A shared functional pass supports both.
5. On each fitted arm force lookup by retaining only the queried write
   contribution in the formula for h at identical load and suffix.
   Compare with the learned read, inspect address Gram off-diagonals,
   and replay with M zeroed and with OPs disabled. A recovered forced
   read points to interference. Failure even there implicates the
   value, operator or head path. Keep these diagnostics outside gates.

Before implementation approval test explicit permutation and cyclic
oracles, constructed orthogonal addresses and D4 orbit codes, transpose
direction, swaps before the first and after the last write, empty
suffixes, repeated values, disjoint banks, query purity, gradient parity
and corruption rejection. Save source and protocol hashes, environment,
stream manifests, initial and final weights, training traces, full
logits, timings, peak allocations and failure logs outside the checkout.
Verify independently from regenerated histories and sealed predictions.
No automatic replication or practical-performance claim.
