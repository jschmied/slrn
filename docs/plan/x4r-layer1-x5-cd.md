# Two frozen follow-ups for X4-R and X5

Design drafts for review, 2026-12-31. All thresholds, sample sizes and costs below are proposals.
No registration, seed assignment, draw, training, implementation or status change. The I-034b
hold, I-034f UNRESOLVED decision and Stage 1 verdicts stand. Each study would need its own
reviewed protocol, pinned inputs, smoke checks and ledger entry before a fresh draw.
Keep the checkpoints fixed. Archive failures, fingerprints, per-seed results and paired
contrasts, including inconclusive ones. Never select a checkpoint on the new panels.

## A. X4-R · Where does the first query read affect the answer?

**Decision sought.** Does changing the query's first read change its second selection of records,
or does the first read supply content that survives to the answer with selection fixed?
A mixed or weak result ends this screen without a B2 proposal.

### Existing evidence and prior art

[Measured, R-030](../research/ideas/r-030.md). [I-034c](../results/i034c-2026-12-31/README.md)
found sensitivity to word format. [I-034d](../results/i034d-2026-12-31/README.md) failed its
13-record training test and hurt W0. [I-034e](../results/i034e-2026-12-31/README.md) localized
sensitivity to direct query access (see also [S-026](../research/sources/s-026.md)). [I-034f](../results/i034f-2026-12-31/README.md) left
both layer-2 interventions unsupported. The largest single-layer rescue came from layer 1.
Matches to endpoints had only 12–13 informative pairs. Matching alone cannot identify copying.

I-034f already ran single and complementary layer-1 masks. These are **net changes** in
both-correct out of 32 at 100k, W3, common orders, 13 / 20 records, zero-based heads
([study](../results/i034f-2026-12-31/study.json), `words_L1_block*` and `words_L1_keep*`).
“Keep” means only that head retains word access in the query row.

| Seed | All heads blocked | Head | Block only this head | Keep only this head |
|---|---:|---:|---:|---:|
| 891691 | +31 / +31 | 1 | +31 / +31 | 0 / 0 |
| 891692 | +24.5 / +23.75 | 2 | +19 / +16.5 | +4.75 / +6.25 |
| 891692 | +24.5 / +23.75 | 3 | +5.25 / +6.25 | +19.25 / +16.25 |

[Reported, external] [Meng et al. (2022)](https://papers.nips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html)
trace prediction changes by restoring activations in corrupted runs.
[Geiger et al. (2021)](https://papers.nips.cc/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html)
use interchange interventions to test proposed correspondences between representations
and variables. Here the two contexts encode equivalent facts and the same target. The test
asks which paths transmit a format effect on this panel. Hybrid states can be off distribution.

### Proposed paired test

Reuse [I-034f's safeguards and orders](../exp-i034f.md) on the two I-034c 100k checkpoints
only. Use 32 fresh train-family binding pairs, the unchanged 7-of-8 query, and four common
orders at each of 13 and 20 records. Check visible inputs against I-034c/d/e and the
published I-034f hashes. Verify both sides by exact solver. Abort on collisions, exclusions,
disclosure, invalid masks or replay failure. Keep the held-out families sealed.

W3 has three two-operation words. W0 replaces each with its implied direct record.
Match donor and recipient by checkpoint, base pair, side, original key, size and permutation.
Swap W0 into W3 for rescue and W3 into W0 for reverse disruption. Keep all other recipient
rows fixed unless explicitly intervened upon. Use evaluation mode and no gradients.

**Architecture check.** In [TransformerInducer](../../slrn/ec6.py) the query input `x` is
identical across the matched formats. Write `u` for its layer-1 attention update after the
output projection. Its post-block state is `r = x + u + FFN₁(LN(x + u))`. Record rows
update in parallel. At layer 2, the query supplies a query vector, its own key and value,
and the residual shortcut. After attention the sum goes through the recipient's second
FFN with residual, final normalization and nine-class head.

1. **Whole first read.** Exchange only `u` and recompute the first query FFN. Separately
   exchange only `r`. These must give the same query state and logits because `x` is matched
   and the FFN acts per row. Treat agreement as an implementation check. This comparison
   cannot isolate the first FFN. Run both directions even when the recipient already succeeds.
2. **Factor the layer-2 paths.** Cache the two unpatched runs. For each direction evaluate
   the complete eight-cell recipient/donor factorial below. Apply the switches after the
   appropriate row normalization and projections for S and V, before normalization for R.
   Recompute softmax, output projection and all downstream nonlinearities. Preserve recipient
   record keys, values, padding and positions.

| Switch | Replace with donor | Fixed in the isolated test |
|---|---|---|
| S, selection | Layer-2 query vector and key at the query slot, all heads | Every value and the shortcut |
| V, self content | Layer-2 value at the query slot only | All attention weights and the shortcut |
| R, residual | Unnormalized `r` added to the layer-2 attention output | Entire recipient attention computation |

The all-recipient cell must reproduce baseline. All-donor S+V+R must reproduce the whole
`r` exchange **with recipient records**. Repeat S as query-only and self-key-only to
distinguish record reranking from changing self competition. R and V alone must leave
weights unchanged. A residual effect can still pass through the second FFN.

3. **Head replication.** Repeat all four single and leave-one-in layer-1 query-row masks
   with the I-034f rewritten-slot and matched controls. For an independent check, swap the
   pre-output-projection head update for head 1 on 891691 and heads 2, 3 and {2,3} on
   891692, with the other heads fixed. Report every head, including disagreements and
   the two-head interaction. No retrospective head substitution. The all-head swap must
   equal the whole-update swap. A mask also renormalizes attention, so its agreement with
   an exchange is informative.
4. **Relay and direction.** In W3 keep the layer-1 query read intact. First block word
   rows from reading other records, retaining self and query. This tests incoming context
   at word rows. Separately block all non-word record rows from reading word keys. This
   tests outbound relay through other records. Cross each with direct query-to-word
   blocking. The relay-only masks must leave the layer-1 query state unchanged. Include
   the corresponding W0 slots and size-matched anchor or filler controls. As a stronger
   check, patch **all** post-block-1 record rows while leaving the query alone, then
   patch both records and query to recover the full donor. A record-only effect includes
   direct layer-2 reads of changed records. It cannot alone identify relay.

### Readouts and proposed decision

Verify identity patches, full-donor recovery, the equalities above and unmodified logits
to max absolute error below 1e-6, masked-filler parity, zero blocked mass and unit attention
sums within 1e-5. Include same-format sham swaps and matched three-slot mask controls
(anchors at 13, fillers at 20). Report both-correct on each matched A/B draw before
averaging orders within pair and summing pairs. Report rescues and harms separately, forced
accuracy on each side, target margin, wrong commits and abstentions. Report per-head
layer-2 query mass **summed** over seven line records, self mass, and line mass conditional
on attending to records (undefined at zero denominator). Also report the full distribution
over record slots. All comparisons retain base pairs as the independent units.

Orient effects as patched minus baseline at W3 and baseline minus patched at W0, so positive
means rescue or reverse disruption. Report every factorial cell and the change in each
switch's effect across backgrounds, including `Δ(S+R) − ΔS − ΔR` with V off. Use paired
95% base-pair bootstrap intervals as uncertainty summaries, sharing resamples across conditions.
Do not count sides, orders, sizes or checkpoints as independent replications.

Proposed conservative screen, applied separately to both seeds and sizes in both directions.
Require W0 ≥26, W3 ≤24, a W0−W3 gap ≥8, quiet matched query controls and a whole-query
effect ≥8 with the same forced direction on both sides. A strong path gives ≥8 and lies
within 2 of the whole-query effect. A quiet path or control has ≤2 rescues **and** ≤2 harms.
Require each winning path to retain its direction with other switches enabled. Mark a
change in its effect of ≥8, a counter-directional effect or a relay-only gain of ≥8
as mixed. A direct-mask gain changing by ≥8 under relay blocking also counts as mixed. Incomplete evidence or disagreement defaults to no B2.

| Pattern | Reading and next action |
|---|---|
| S strong, R, V and R+V quiet, record attention shifts toward the donor | Selection is a candidate. Require the head-mean line mass to move toward the donor by ≥0.05 with baseline separation ≥0.10 and require the conditional line share to move in the same direction. If only self competition changes, leave record reranking unresolved. Consider a separate trial of fixed sparsemax on the layer-1 query row only if relevant records outrank words in the implicated heads. Otherwise sparsifying may amplify the distractor. |
| R strong, S, V and S+V quiet, weights invariant under R | Residual-carried content is a candidate. Consider one fixed attenuation of the implicated layer-1 query updates only after checking frozen attenuation preserves word-dependent d2 queries. Head numbers need a prospective identification rule on fresh training seeds. |
| V alone strong, only joint swaps strong, large interaction, relay sensitivity, inconsistent heads or weak reverse effect | Report self-value, joint, relay-sensitive or unresolved evidence as applicable. No single-path intervention follows. |
| Whole query weak but record exchange strong | Investigate the record stream separately. A failed patch cannot establish absence of information. No B2. |

Any future arm needs its own review, fixed exposure, unchanged capacity and the
[Stage B preservation and holdout checks](x4r-stage-b.md). Neither prior layer-2 arm
is unlocked. **Estimate** 0.25–0.75 CPU-hours for both checkpoints including panel
construction and controls. I-034f took 150 s for 24 snapshots with a different battery.

## B. L-orth · Diagnose drift before choosing a cheaper transition

Follow the [X5 recommendation](x5-lorth-recommendation.md) and
[R-005](../research/ideas/r-005.md) with [S-027](../research/sources/s-027.md).
These are separate frozen studies. Reuse the [I-035o validation and loading checks](../exp-i035o.md)
on the deciding [Stage 1](../results/ec7-x5-stage1-2026-12-31/README.md) L-orth checkpoints
891701–891708. Verify hashes, selected specs, encoder and decoder biases and state casting.
Use validation operations only, called `B_val` for T1 and `V_val` for T2 in the
[split definitions](../exp-ec7.md). Check membership at model precision. No test operations,
training operations, derived composite inputs, new fits of model weights or test-set selection.
Truth may compose validation operations offline. Record panel hashes and keep all eight
seeds separate. Use the same input rows across seeds, arms and precision variants within each study and task.

### C. T1_SO2 · Is the error already present in an isolated step?

[Measured, I-035o](../results/i035o-2026-12-31/README.md). Six of eight T1 models met the
frequency-1 plane criterion. Seven exceeded 5° p95 at depth 64, including models that
passed the plane check. Seed 891705 reached 4.85°. The fp32 shadow retained drift.
I-035o already compared the final step with a restart. The new information is the entire
matched error trajectory and what survives when coupling to the other six dimensions is removed.

**Proposed panel.** Use 512 independent 64-step validation sequences and uniform circle
starts with 8-dimensional a3 models. Use a separate 512 validation turns for the plane,
first 256 to fit and last 256 to check. A turn `t` rotates by `2πt` radians.
Use float64 reference rotations. At each depth 1–64 compare the following on each path.

| Run | Input at step j | What it tests |
|---|---|---|
| Full | Previous predicted latent state, starting with the learned encoder | Actual drift |
| Restart | Re-encode the exact state at j−1 and apply the same learned step j | One-step error including the representation interface |
| Reconstruction | Encode and decode the true state at j without a transition | Bias and conditioning of the interface |
| Window | Re-encode truth 2, 4, 8, 16 or 32 steps before j and replay that suffix when available | Dependence on uninterrupted rollout length |

Run the real fp16-rounded state path at initialization and each update, and a matched
fp32 shadow without those casts. Keep operation computation identical. Step 1 must match
its restart and a window starting at depth zero must match the full path.
Include the exact embedded SO(2) control, a known small per-turn phase bias and a known
plane-to-complement mixing control on the same validation turns. Failure to recover the
planted signatures or reproduce native logits invalidates the diagnosis.

**Separate map error from accumulation.** Let `eⱼ` be the encoded true state, `hⱼ` the full
latent state, `Qⱼ` the frozen learned matrix and `dⱼ = hⱼ − eⱼ`. Including rounding, the
following accounting identity holds

`dⱼ = Qⱼ dⱼ₋₁ + (Qⱼ eⱼ₋₁ − eⱼ) + ρⱼ`,

where `ρⱼ = hⱼ − Qⱼ hⱼ₋₁` captures realized matvec and state-rounding error when the
matrix products in the accounting are evaluated in float64. Use the actual per-path
encoded truths, including their casts, with d₀ = 0. Transport each local defect and each numerical
term through the subsequent matrices, sum vectors and verify closure before decoding.
Report norms of the sums and the sum of norms separately. In the fp32 shadow this
tests whether small local defects align or cancel. With affine decoding, compare decoded
vector differences before normalization. Circular errors and p95s do not add.

**Plane check and intervention.** Reuse the I-035o singular-vector and polar estimator
for orthonormal `M` of shape 8×2. Fix its orientation on the fit split. On held-out turns
report p95 `‖QM − MR(2πt)‖F / √2`, leakage `‖(I−P)QM‖F / √2` for `P = MMᵀ`,
decoder explained fraction E as in I-035o, and the phase and contraction of `MᵀQM`.
Use 0.05 residual and 0.95 E as diagnostic reference bars on singles only. This limited
panel cannot reassign I-035o's multi-family labels. Flag rank failure, nonidentifiability
beyond phase freedom or ill-conditioned phase estimates. Retain all seeds, including
the two earlier plane misses, but leave plane explanations unresolved there unless the
fit is reliable. Never choose a different plane using the rollout errors.

In the fp32 shadow compare, on identical paths and through the same decoder,

- the full sequence and a sham insertion of `P + (I−P)`,
- projected initialization only, then full transitions,
- the same projected initialization with projection back to P after every learned step,
- the same initialization with ideal plane action `MR(2πt)Mᵀ` at every step.

Keep biases, report d0 shifts, latent norms and decoded norms, and do not silently
renormalize projected latents. Log off-plane occupancy, leakage out and return flux
`PQⱼ(I−P)hⱼ₋₁`. A contraction or near-zero readout can make a projection comparison
uninterpretable. Ideal action uses truth solely as a diagnostic control.

**Proposed reading.** Report signed wrapped angular error, median and p95 absolute
degrees by depth, zero-vector counts and paired intervals resampling complete sequences.
Show all depths with a summary at 0, 1, 4, 16, 32 and 64. Use 5° as a descriptive
reference. Call a d64 contrast material for this screen only if the p95 improves by
at least 2° and its paired 95% bootstrap interval for improvement excludes zero.

| Observation | Interpretation to pursue |
|---|---|
| Reconstruction already poor or ideal plane action fails | Investigate initialization, decoder or fitted coordinates before attributing drift to the transition. |
| Reconstruction good, restart poor, projected learned path worse than ideal | A local learned-map defect is visible. Check signed phase versus turn and contraction. |
| Restarts stay accurate, longer windows worsen, repeated projection materially improves over projected initialization alone | Cross-plane accumulation is a candidate if sham parity holds and norms stay healthy. Initial off-plane content alone is insufficient to explain that comparison. |
| Projection does little, ideal action materially improves over the projected learned path, phase residuals accumulate coherently | Investigate systematic in-plane phase error. Check contraction and decoder conditioning separately. |
| Precision, initialization and projection effects overlap, controls fail, or paths disagree | Report mixed or unresolved evidence. Keep T1 adoption open. |

**Estimate** 0.25–1 CPU-hour for all eight checkpoints, including suffix windows,
paired summaries and controls. Batch over paths and check the estimate in smoke.

### D. Inference · When does avoiding the exponential actually pay?

**Proposed comparison.** Include all eight T2_SU2 a1 checkpoints (d=4, fp32 state, primary
candidate) and the eight T1 a3 checkpoints (d=8, fp16-rounded state, diagnostic).
Use the original [L-orth step](../../slrn/ec7_models.py) as reference. No refit or
per-checkpoint tuning. Fix evaluation mode, batch, state casts, precision, hardware and
operation order for each paired comparison.

| Path | Operation cost included | Accuracy question |
|---|---|---|
| Native | Operation MLP, skew assembly, fp32 matrix exponential, matvec and cast | Does the instrumented baseline reproduce the checkpoint? |
| Cayley | Same skew A and a linear solve `(I−A/2)Q = I+A/2`, then the same update | Does the changed rotation preserve decoded accuracy at depth? |
| Exact cache | Look up the native fp32 Q. On miss compute the native matrix and insert it, then apply the same update | Do hits and misses preserve predictions including state casts? |

[Mathematical check] On a two-dimensional skew block of angle θ, Cayley rotates by
`2 atan(θ/2)` while exp rotates by θ modulo a full turn. Orthogonality does not guarantee
equal answers. Verify skew symmetry, solve residual, matrix difference, orthogonality,
finite outputs and zero-vector rates. A failed substitution says nothing about a
separately trained Cayley model.

**Workloads.** Use 512 validation paths of length 64 per task and workload, with true
circle rotations or left quaternion products. Score depths 1, 16 and 64. Pair the three implementations on the same
operation streams and starts. Use the original reference rotations and quaternion products
for truth, preserving the sign distinction in SU(2). Keep the following cases separate.

1. Fresh continuous validation operations, empty cache on each timed pass. Count actual
   exact-key duplicates. Never replay a benchmark loop into an accidentally warmed cache.
2. A fixed 256-operation validation dictionary sampled with replacement during inference.
   Measure cold start, explicit prebuild, warm hits and total cost including prebuild.
3. The same warm dictionary with every fourth request replaced by a distinct unseen
   validation operation, plus a stream entirely outside the dictionary. Report compulsory
   misses, evictions and subsequent misses separately. Reset to the declared state before
   every repeat. Record realized rates including duplicate keys within a batch.

Use exact fp32 operation bytes with task, checkpoint digest, dtype and device identity.
No rounding, interpolation or truth-based keys. Use a 256-entry LRU with deterministic
request order. Include key creation, indexing, miss batching, inserts, eviction, transfers
and synchronization. Disclose whether keys originate on device or host. Warm tests
must include real lookup. Compare gathered and newly built matrices on the same keys.
The fp32 matrix payload alone is 16 KiB for 256 four-dimensional matrices or 64 KiB for
eight-dimensional matrices. Report measured peak host and device memory, keys, indices,
allocator overhead, temporary buffers and resident bytes separately from persistent state.

**Timing and decision.** Primary GB10 device inference, with an optional single-thread CPU comparison,
reported separately. Use batches 1 and 128, fixed software versions, no gradients, identical
input placement and rotating arm order. Warm kernels on separate validation inputs, reset
cache state, synchronize around each timed block and report median and p95 end-to-end
latency, operations/s and paired speedup over at least 30 repeats. Time model-ready
encode→rollout→decode separately from the isolated operator build and transition.
Exclude truth scoring from timing. Use the full 512 paths for accuracy and a fixed
one-batch 64-step trace per repeat for latency. Report host wall time alongside device
events, cold first-call latency and build time. Bootstrap paired repeat blocks for timing,
keeping seeds separate. For a stable hit workload estimate
break-even calls as build cost divided by positive per-call savings, then verify by
timing repeated complete calls including the build. No break-even if savings are nonpositive.

Report per-seed truth p95, signed or geodesic discrepancy from native, worst output
difference and zero counts. Score T2 SU(2) and SO(3) separately. Require finite results,
no new zero outputs and no crossing of an originally met 5° T1 or 10° T2 reference bar.
Propose a maximum p95 truth regression of 0.1° per task, view, depth and seed for
Cayley. For the cache also demand native parity on hits and misses (max absolute
decoded-vector difference ≤1e-5, log bitwise agreement and batch-dependent drift).
Reject an accuracy failure before interpreting speed. Recommend a path only for the
specific passing workload with positive amortized savings and a paired 95% interval
above zero on those savings. Otherwise retain exp. This does not establish a general
speed advantage or change the X5 verdict.

**Estimate** 0.5–2 GB10 device-hours including validation and timing, plus up to
1 CPU-hour for a separate host comparison. Re-estimate from smoke before reserving
a run. No training budget is included.
