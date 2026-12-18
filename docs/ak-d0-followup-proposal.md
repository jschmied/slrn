# A-K D0 follow-up proposal · amplitude, gate allocation and interference

**Proposal only. No run has started.** The rules below are frozen for
review against `8afeac8`. Execution requires a separate decision.

Does a better isolated read still help under load? Can limiting a large
mixed read protect the target? Three offline tests use existing weights
to answer these questions before spending any budget on training.

The [completed diagnostic](results/ak-d0-diagnostic-2026-12-18/README.md)
found an isolated loss gap of 1.2817 nats against M0 and 1.0497 against
M0-d. Competition added 1.6861 and 0.6095 nats respectively. A change
can narrow one gap simply by widening the other. We require an intact
benefit and check both components on every history.

| Test | One change to frozen D0 | Required source of improvement | What a pass on both checkpoints warrants |
| --- | --- | --- | --- |
| A · amplitude | Give the native read the length of the undamped read in each block | Isolated retrieval | Propose a scalar approximation within the original state budget |
| B · allocation | Make the gate uniform in each block and restore the native read length | Isolated retrieval | Propose a reader that preserves scale while changing allocation |
| C · interference | Cap the length of the block 1 read at 6 | Competing-write penalty | Propose a block 1 limiter for testing across loads |

Do not stack winners, tune constants, fit a decoder or start a training
run. The D0 probe lift was unresolved at +2.1 percentage points with
an adjusted interval of [−2.7, 6.8]. Keep the decoder fixed. A-T stays
closed, the 41/42 repeat remains ineligible and G2b is unchanged.

## Measurements shared by all three tests

Use only A-K P1 D0 at update 977. Start with initialization/data **21/22**.
For each passing test only, replay the identical rule on **31/32**.
This second checkpoint is a proposed extension beyond the
[earlier protocol](ak-d0-diagnostic-proposal.md), which used 31/32 only
as published context. Both pairs' baseline means are already known.
There is no fresh training seed or independent confirmation claim.

For each pair use the original 1,000 full-load far A1 histories at N=16
in manifest order. Retain all 512 public tokens. Score only the first of
eight queries, at lag 128–255. All writes precede it. No previous query
could have put a read in the attention cache. Begin each native replay
with empty state and cache. Use two conditions per arm.

- **Intact I** keeps all 16 writes in both blocks.
- **Target only T** uses the [original mask](../eval/gain_diagnostics.py)
  after public features are built. Only the addressed write reaches
  each memory. This isolates a term within the same 16-write history.

Measure correct-token negative log likelihood in nats. For each history
compare each changed reader x with native D0, denoted n.

```text
P = I − T                    signed cost of the other writes
g = T_n − T_x                improvement in isolated loss
c = P_n − P_x                reduction in competing-write penalty
i = I_n − I_x = g + c        improvement in intact loss
```

Keep negative values. The effects g and c are also the reductions in
the previous G and C gaps against either unchanged matrix, since the
comparator cancels. No matrix replay is necessary. A worse isolated
reader alone can shrink P. A lower isolated loss alone can increase P.
Neither suffices for a pass.

### Where a change acts

For each block and condition let `r` be the native 256-vector after
both linear projections and the calibrated gain, immediately before
residual addition. Use the same query, payloads, weights and local
tokens. Apply a change only at the first query. Compute all its operands
within that history, block and condition. The intact calculation may
never reference the target mask, target position, hidden age, answer,
isolated state or isolated norm. The two conditions must not share a
normalization factor.

Use the [native forward](../slrn/model.py) for the baselines. Reuse
the checked first-query traces for all three tests. Recompute the first
feed-forward layer, second attention and all later operations after a
block 1 change. The second memory reads fixed public key features.
Never transplant a local residual or an activation across histories.
Preserve the frozen head. Keep zero reads off query.

## A · Does the amplitude recovered by undamping help?

Undamping the isolated read saved 0.4365 nat. Restoring its original
length while keeping the undamped direction gave −0.0211 nat. The
missing control keeps the native direction and changes only length.
Nonlinear residuals make subtracting the two earlier effects an
invalid estimate of this control.

For each block, take the already computed FP32 write payloads active in
the current condition. Sum them in chronological order starting at zero
with identity transitions. Run the native query match, learned gate,
projections and gain once on that sum to get `u`. At the residual use

```text
r_A = r × (‖u‖₂ / ‖r‖₂)
```

In T the undamped sum is the target payload. In I it includes every
write. Never use the undamped target alone to scale an intact read.
The norm ratio may be below one under cancellation. Do not clamp it.

**Cheapest stop.** On 21/22 reuse both native traces from the shared
replay.
Only the payload sums, query projections and changed downstream paths
are needed. Verify the isolated undamped norm against the direct
single-payload calculation. Score both conditions. If g misses the
pass rule, stop the amplitude-only line even if raw undamping previously
helped. If g passes but competition or intact loss fails, stop this
amplitude rule. A benefit under load remains unproven.

**Cost and consequence.** No training. The undamped sum is temporary
offline scratch, one 256-element FP32 accumulator per active history
when processing blocks serially. Maintaining both states online would
add 1,024 bytes per block per sequence and double D0's recurrent state.
A pass justifies designing a public scalar control without that second
state. It does not justify adding a parallel memory.

## B · Does uniform allocation help at fixed length?

The isolated benefit of the matched uniform gate was 0.1276 nat.
Its adjusted lower endpoint was only 0.1092. The open question is how
the same operation responds to competing writes.

Use the native decayed state and tied match. Replace the 16 softmax
weights with exactly 1/16 each before the two native projections.
Apply the original gain once to get `v`. In each block use

```text
r_B = v × (‖r‖₂ / ‖v‖₂)
```

The learned gate still determines the reference length. An unchanged
read norm does not fix the norm after residual addition. A pass cannot
establish that removing the learned gate altogether is safe or faster.

**Cheapest stop.** Reuse the native match and apply a second projection
path at the query. Check the 21/22 isolated result against the completed
[matched uniform replay](results/ak-d0-diagnostic-2026-12-18/statistics.json).
Require the same isolated mean loss, 1.2023968942388892, within the
replay tolerance. This is a reproduction check. The new intact replay
and joint pass rule decide whether to continue. Stop uniform allocation
if it loses the isolated benefit, consumes it through competition or
fails to deliver the required intact gain.

**Cost and consequence.** No training. Two projections of differently
weighted matches share one state and one set of weights. A pass warrants
a separate test of a practical scale-preserving gate. Keep the native
gate otherwise.

## C · Can block 1 limit interference without knowing the target?

Replacing block 1 with its isolated read helped in both substitution
orders. Only block 1 cleared the excess-penalty threshold against both
matrices. That replacement required knowledge of the target write.
Test a narrower public rule that responds only to the observed length.

In the published 21/22 block 1 trace the mean target norm was 4.3494
and the mean norm of the **sum of other contributions** was 8.2765.
Freeze a cap of **6.0**, their midpoint rounded to the nearest integer.
The other-read norm is unavailable at inference. These two means motivate
a single exploratory threshold. They say nothing about how well a large
intact norm identifies interference.

```text
r_C = r                         if ‖r‖₂ ≤ 6
r_C = r × (6 / ‖r‖₂)           otherwise
```

Apply this only in block 1, independently in I and T. Leave block 2's
memory read native and recompute its attention. Zero stays zero.
When active, the cap scales every contribution together. It cannot
improve their ratio within a read. It can only limit the influence of a large mixed
vector on the residual path.

**Cheapest stop.** Check both native norms before recomputation. Reuse
the native scores where the cap is inactive. If no intact read crosses
the cap, i is identically zero. Report both components, including any
changed T rows, and stop. Otherwise report activation counts separately
in I and T, their overlap and the full paired effects. Include every
history in the decision. Never select only clipped cases.

**Cost and consequence.** No training. One block needs a norm and at
most one scalar rescaling per history. Require c to pass while protecting
g and improving i. Reject a smaller penalty if the bound for isolated retrieval
fails the guard. If the intact benefit comes only from g,
close this interference claim. A pass supports testing the limiter
across loads. A failure closes this cap, leaving selective interference
mechanisms open.

## Frozen pass and stop rules

Use the same [paired bootstrap design](ak-d0-diagnostic-proposal.md)
with a new family fixed for this proposal. Within each seed pair,
take the equal-weight mean of each history-level benefit. Reset NumPy
PCG64 to seed 11 per pair. In manifest order use 100,000 draws of
1,000 whole histories with replacement. Generate int64 indices in
row-major batches with `integers(1000, size=(100, 1000))`. Reuse the
indices for every test and component on that pair. Calculate differences
and means in FP64. Never combine histories across seed pairs.

Reserve **18 intervals** for three changes × three benefits × two
checkpoints. Use linear percentiles at 2.5/18 and 100 − 2.5/18 percent
for approximate 95% family coverage. Keep the divisor even if a test
stops early. Also show ordinary 95% intervals. Only adjusted bounds
decide. These intervals describe variation over histories for fixed
weights. They cannot correct for choosing the questions and cap from
previously inspected evidence.

Let L be the adjusted lower endpoint in nats. Require **every** entry
in a row, strictly, before rounding. Use 0.10 nat as the previous
investigation threshold and as the largest tolerable loss of the
other component. Smaller adverse effects remain possible.

| Test | Isolated g | Competition c | Intact i |
| --- | ---: | ---: | ---: |
| A · amplitude | L(g) > 0.10 | L(c) > −0.10 | L(i) > 0.10 |
| B · allocation | L(g) > 0.10 | L(c) > −0.10 | L(i) > 0.10 |
| C · interference | L(g) > −0.10 | L(c) > 0.10 | L(i) > 0.10 |

1. **First screen.** Use one shared native D0 replay in I and T on
   21/22 and all three separate interventions. Finish the 1,000
   histories for each valid test. No interim peeking, grid search or
   extra baseline forward per test. This single checkpoint is the
   cheapest statistical stop. If none pass, end the study here.
2. **Transfer.** Freeze the first report before accessing the 31/32
   checkpoint for this study. Carry only passing changes, unchanged,
   into a separate directory. Reuse that pair's native D0 baselines
   across survivors. Require the same three bounds again.
3. **Decision.** Both passes advance only the proposal named in the
   first table. A first pass and second miss means transfer was not
   demonstrated. Stop that rule. A strict upper bound below −0.10
   indicates material harm on that component. If the upper endpoint
   is at or below a required boundary, the criterion misses. If only the lower
   endpoint is at or below it, the criterion remains unresolved.
   Both outcomes stop the test.
   A miss never authorizes a larger sample, another seed or a substitute
   arm. Report each failed criterion even when several fail. Keep
   multiple successes separate. If none survive, retain native D0.

## Evidence required before interpreting a result

- Use the original D0 checkpoint, report, sidecar and paired file
  with the corresponding control pass, audit and native first-query
  table. Pin each source revision, recorded environment, configuration
  and file hashes in a reviewed input inventory before execution.
  Reconstruct each original configuration with its own code inventory.
  Keep analysis modules outside that hash. The two screens use
  different run identities and audit records.

  | Pair | Original revision | Input references |
  | --- | --- | --- |
  | 21/22 | `94921e926c545d1f8488464e049ea87f10e5e1e0` | [Hashes](results/ak-read-gain-replication-2026-12-18/runs.csv), [controls](results/ak-read-gain-replication-2026-12-18/gain-summary.json), [audit](results/ak-read-gain-replication-2026-12-18/gain-audit.json), [means](results/ak-read-gain-replication-2026-12-18/first-query.csv) |
  | 31/32 | `f5f647aecabdd6312608d2ea71fc4b0adcfdabf8` | [Hashes](results/ak-single-write-screen-2026-12-18/runs.csv), [controls](results/ak-single-write-screen-2026-12-18/single-write-summary.json), [audit](results/ak-single-write-screen-2026-12-18/single-write-audit.json), [means](results/ak-single-write-screen-2026-12-18/first-query.csv) |

- Check the 977-update prefix and A1 manifest digests, case IDs and
  all eight ordered queries including write positions, lags and labels.
  Use original batches and order. Require the original control pass,
  leakage checks, zero public lag and age features, zero off-query reads,
  exact masks and intact top-1 predictions. Match both saved first-query
  losses per history and both published means per pair. Never substitute
  D0-unit or use an interrupted directory.
- Use deterministic FP32 evaluation with autocast and TF32 off,
  no gradients and calibrated gains [from v1](../slrn/ak-read-gain-v1.json)
  exactly once (bits `432a9a3e`, `431900b1`). Compute L2 norms, ratios
  and rescalings in FP64, then round the changed vector once to FP32.
  Stop A or B if either required norm is below 1e−8. For C use the
  identity branch at zero. Verify A preserves direction and reaches
  the undamped norm, B restores the native norm and C implements the
  stated piecewise map. Compare to independent FP64 fixture formulas.
  Require finite scalars and coordinates. For numerical replay and
  norm checks use absolute error ≤ 2e−5 + 2e−5 × |reference|.
  Require |i − g − c| ≤ 1e−10 per history.
- Before any live replay, use handcrafted CPU fixtures and a device
  smoke check. Reinsert native reads to recover both losses. Compare
  cached changes with full forwards on the same fixtures, including
  a block 1 change that moves block 2 attention. For A check a two-write
  sum against a unit-transition scan and identity when decay is one.
  For B check length preservation and identity for uniform native logits.
  For C test zero, below, at and above 6, direction preservation and
  an unchanged block 2 memory read. Vary private annotations while
  holding public fields fixed and require intact logits to stay fixed.
  Exercise mixed-device metric collection. Plant a bad mask, gain
  and case order separately and require each check to fail.
- Evidence failure is an invalid run. Stop the affected test, or all
  tests sharing a failed prerequisite. Preserve the stage, case IDs,
  expected and observed values and logs. Review before retrying from
  zero in a fresh directory. Never discard an inconvenient row or
  widen a tolerance.

## Budget and reporting

Each test uses the same native D0 weights, with one altered read rule.
There are **zero training arms, optimizer updates, new checkpoints or
new seeds**. No second-pair work is needed for a failed test. The table
gives conservative scheduling allowances per test, including a native
baseline if run separately. Sharing the baseline should reduce actual
cost. Disk is additional private output space, excluding the existing
input archives and software environment.

| Test | Training | First pair | Conditional pair | Allowance per pair | Maximum across both |
| --- | --- | --- | --- | --- | --- |
| A | None | 21/22 | 31/32 | 0.02 GPU h, 25 MiB | 0.04 GPU h, 50 MiB |
| B | None | 21/22 | 31/32 | 0.02 GPU h, 25 MiB | 0.04 GPU h, 50 MiB |
| C | None | 21/22 | 31/32 | 0.02 GPU h, 25 MiB | 0.04 GPU h, 50 MiB |

Plan for at most 0.06 GPU h and 75 MiB on the first pair, or 0.12 GPU h
and 150 MiB across both, excluding retries. These are estimates based on
the [earlier three-model job](results/ak-d0-diagnostic-2026-12-18/status.json)
at 29.87 seconds wall time and 654.39 MiB peak GPU allocation. Allow
4 GiB for GPU allocations and 4 GiB host memory. Record actual time,
peak allocations, temporary storage and disk. No speed claim follows.

Preserve a private ordered record of I, T, P, g, c, i, correct-token
hits and read norms for every completed test. Report per pair and
test the native and changed means, paired intervals, all guard outcomes,
intact and isolated accuracy, and counts by first lag in 128–159,
160–191, 192–223 and 224–255. Show norm ratios for A and B, clipping
counts for C, failed controls, skipped arms and the reason each line
advanced or stopped. Accuracy and lag bins are descriptive only.
Publish only aggregate evidence and hashes. No result here establishes
behavior on later queries, other loads or newly trained weights.
