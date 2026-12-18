# A-K single-write read amendment v1

**Status — approved and frozen as `ak-single-write-v1` (PR #13).**
The [derivation record](../slrn/ak-single-write-v1.json) fixes the two
reads before new data. The [runner](screening.md#approved-a-k-single-write-v1)
covers one screen and its conditional repeat. Keep [v0.11](plan/README.md), the
[v1 gains](ak-read-gain-proposal.md), all original arms and the A-T stop
in force. The optional D0 investigation below is separate.

## Question and evidence

Can the reader recover a single distant value without knowing its age?
Use only the [single-write measurements from PR #11](results/ak-single-write-2026-12-18/README.md)
to choose the changes. These are offline cosines on the 11/12 checkpoints.
Neither change has a measured training benefit. Train both candidates from
scratch alongside their native parents. Change one operation per candidate
in both blocks, only at the query, before the existing gate and projections.

### A0 · use the absolute query factor

For key factor `a`, value factor `b` and decay `d`, the native tied match
is `d (a² + a b) / 32` coordinatewise. Its cosine with the written value
factor was 0.0123 / 0.0011 in blocks 1 / 2. Removing the key-only term
alone gave 0.0140 / 0.0071. Sign correction alone gave 0.4011 / 0.3812.
Doing both gave 0.6552 / 0.6405, but subtracting the decayed key term
requires the target's age and contribution to the accumulated state.

**A0-abs** replaces `state * a` by `state * abs(a)` at the match.
Use the ordinary absolute-value gradient, zero at zero. Keep the signed
additive write and the gate input unchanged. The isolated match becomes
`d (a |a| + |a| b) / 32`. The value coefficient is nonnegative. The
key-only term remains. This reproduces the sign-only intervention and
cannot create a missing key–value product across multiple writes.

### D1 · use one phase reference per mode

Native D1 gave 0.1296 / 0.1068. A fixed inverse rotation at 192 steps gave
0.2310 / 0.2251, while using the true age gave 0.5609 / 0.5604. A single
fixed angle missed the age dependence. The oracle uses information A-K
withholds. Test whether removing the rotation shared by channels within
each mode is useful. PR #11 did not measure this candidate.

**D1-relative** replaces only the identity alignment before the tied key
match. For each of the 16 modes let `z[0:8]` be its eight current FP32 complex
pairs. Use real pair arithmetic, with the same rule for every mode.

```text
r = sum(z[c] for c in 0..7) / 8
u = conj(r) / sqrt(real(r)² + imag(r)² + 1e-6)
aligned[c] = z[c] * u
match[c] = aligned[c] ⊙ a[c]
```

The product of z and u is complex. The final product remains coordinatewise
on the real and imaginary components. Use the existing fixed RMS
normalization epsilon as a literal. Backpropagate through the reference.
Keep the [P1 write, rotation and decay](../slrn/spectral_state.py) intact.

For a single write, multiplying every channel by the same unit phasor
also rotates `r`. Its conjugate cancels that phase exactly in real arithmetic.
Decay remains, and the factor has magnitude at most one. A zero mean
gives zero output. Near cancellation attenuates the read. The rule loses
absolute orientation, including a common sign, and different ages in a
sum produce cross terms. It cannot reconstruct the oracle. No timestamp,
lag estimate, extra write, auxiliary state or learned alignment is allowed.

## Freeze before data

1. After approval, commit a versioned derivation record before generating
   or inspecting any new train, validation or screen history. Pin the code,
   formulas, mode/channel order, FP32 epsilon bits, fixture inputs and
   outputs, tolerances, environment and SHA-256 digests. No fitting,
   threshold search or recalibration. Reuse the [v1 record](../slrn/ak-read-gain-v1.json)
   with gain bits `432a9a3e` and `431900b1` once after projection.
   Preserve D0-unit's two unit gains. Reject mismatches on load or resume.
2. On one CPU thread compare deterministic FP32 with independent FP64
   equations. For A0 cycle key coordinates through −1/2, 0, 1/2 and
   value coordinates through 1/4, −1/4 from index zero. Check A0-abs
   against native match times sign. For D1 use eight pairs
   `(c+1, 2-c)/16` for `c=0…7`, all-zero pairs and the first four pairs
   followed by their negatives. Test all modes at ages 0, 128, 192, 255 and
   511 with P1 decay. Compare with the equally decayed unrotated input
   and check invariance under a common quarter turn. Include two writes
   at ages 128 and 255, reversing channel order for the latter. Apply
   the rule to the sum. Require absolute error ≤ 2e−5 + 2e−5 × |reference|
   per coordinate. Reject nonfinite results and test finite gradients,
   zero off-query reads, reset, chunk parity and exact restart.
3. Per candidate the change adds **zero trainable parameters, zero static
   tensor bytes and zero persistent bytes per sequence**. Each retains
   2,992,992 parameters, 264 static buffer bytes including eight gain
   bytes, and 16 × 8 × 2 × 4 = 1,024 recurrent bytes per block, 2,048
   across both. The [FP32 reference accounting](results/ak-read-gain-replication-2026-12-18/runs.csv)
   gives 68,096 cache bytes including local KV at length 512 for one
   sequence. Verify these totals. D1 reduces eight pairs per mode and
   multiplies by a shared complex scalar. Keep intermediates ephemeral.
   Report temporary memory, FLOPs and time separately.
4. Freeze distinct run identities and check that all original arms
   reproduce v1 on identical hand-built inputs and weights. Check the
   public A-K interface (zero lag and age features) and no hidden age
   access in either candidate. Stop on any failed prerequisite.

## One screen and a conditional repeat

- Use initialization/data **31/32** once. Reserve **41/42** for one
  independent repeat only after a pass. These advance both seed IDs by
  ten per step, avoiding 11/12, 21/22 and the G2b seed set. Before each
  run extend the [overlap audit](../data/gain_audit.py) through all prior
  streams, including calibration, both earlier audits and the entire
  31/32 audit before a repeat. Verify prior receipt digests and compare
  full public histories within and across streams, including the unused
  training suffix through 2,442 updates and all six evaluation groups.
  Preserve intentional pairing across arms. Stop on overlap or digest
  drift, with no replacement seed.
- Run the eight v1 arms (T0, T1, A0, D0, D1, M0, M0-d and D0-unit)
  plus A0-abs and D1-relative. Pair initialization with the corresponding
  parent, common history order and optimizer schedule. Preserve the
  [screening protocol](screening.md), FP32, P1, length 512, mixed loads,
  1,000 histories per cell and the shared budget. T0 far and T1 near
  validation at N=16 must each reach 90% at 977 updates or continue
  under the same schedule to 2,442. Use the selected budget for all
  arms. Retain the v1 leakage and memory-off checks, T0 near/far and T1
  near gates, and all ten T1 far upper bounds ≤ 1.390625%. Control failure
  blocks interpretation and replication.
- For each candidate take **candidate minus native parent** far A1
  accuracy at **N=1**, lags 128–255. Match case IDs and ordered queries.
  In shared manifest order resample 1,000 whole histories with replacement
  10,000 times using NumPy PCG64 seed 11 and common indices across arms.
  Report percentage points and linear percentile intervals at 1.25% and
  98.75% (two-sided Bonferroni for two candidates).
- A candidate passes if controls pass, its accuracy exceeds 10%, the
  gain is at least 3 pp and the lower endpoint exceeds zero. These are
  frozen screening thresholds to require retrieval beyond the floor
  and a practical improvement. A miss means no demonstrated single-write
  rescue under this budget. Report both outcomes. If neither passes,
  stop. Otherwise repeat the eight original arms and only passing
  candidates once, applying the identical rule and interval levels
  separately. Claim replication only for a candidate passing both times.
- Report all loads 1–128, NLL, K90/K50, read/local RMS by block and
  intact minus target-only first-query NLL at N=16. Report the paired
  N=16 A1 accuracy changes separately, including losses. A single-write
  pass cannot establish capacity or justify replacing a parent.

## Interpretation under chapter 6

Keep the [registered contrasts](plan/01-research-question.md) on the
original arms. Show the analogous candidate contrasts beside them as
descriptive results only. Neither screen changes the [G2b rules](plan/06-stages-budget-go-no-go.md).

- **H1 is D1 minus T0**, far A1 at N=16. A passing D1-relative still
  needs comparison with a valid T0. H1 requires T0 ≥90% on validation
  and frozen test, paired 95% lower bound above −2 pp and at least 2×
  less measured persistent context memory at matched precision and batch.
  An invalid T0 leaves H1 undecided. No speed claim follows.
- **H2-K is D1 minus D0**, averaging A2-H2-K at N=4 and 16 equally.
  Report both cells and paired floor/ceiling flags. A narrower deficit
  for D1-relative would motivate further readout work. It changes the
  reader as well as the phase comparison. A failed rescue cannot rule
  out a different reader. At G2b a practical advantage requires
  a mean ≥3 pp, simultaneous 98.333% lower bound above zero, stable
  direction across seeds and the second permutation check. A disadvantage
  uses the mirrored rule and supports the prediction. Equivalence requires
  the interval inside ±2 pp. Apply chapter 6 floor and ceiling rules first.
- **H-Bind is D0 minus A0.** Report D0 minus A0-abs alongside it.
  A narrower gap suggests sensitivity to read sign. A persistent gap
  after an N=1 pass leaves multi-write binding open. A failed A0-abs
  offers no proof that every additive read fails. Only the original
  comparison holds the reader fixed.

## Optional D0 diagnostic · separate decision

On the [21/22 first-query replay](results/ak-read-gain-replication-2026-12-18/first-query.csv)
D0 still lost 1.2817 nats to M0 with only the target write active.
Localizing this requires the original checkpoints and paired N=16 inputs.
Keep local tokens fixed and verify the original losses first. For D0,
M0 and M0-d trace both blocks at write, decayed state, match, gate where
present, projection, residual and logits. Record norms and target margins
by lag. Verify transitions analytically. Then in separate paired replays
restore the undamped target contribution, bypass gating where defined,
or patch one block's projected read from its own target-only replay into
the intact path. Hold all other interventions off. Report changes in
first-query NLL and uncertainty across matched histories. The last patch
tests interference separately from the isolated gap. To test downstream decoding of
isolated reads, compare equally budgeted frozen-feature probes trained
and scored on disjoint histories. Avoid swapping coordinates between
independently trained models. No diagnostic is part of the screen.
