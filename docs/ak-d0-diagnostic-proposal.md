# A-K diagnostic proposal · where D0 loses retrieval quality

**Review only. The diagnostic requires explicit user approval to run.**
This proposal fixes the inputs, tests and decision rules in advance.
Approval would cover offline analysis of existing runs only. It would
leave model weights, training, screening thresholds and G2b unchanged.
Keep A-T closed. The 41/42 repeat remains ineligible.

## Two decisions

1. **With only the target write active,** should we investigate decay,
   the query gate, or how the model uses its projected read?
2. **With all writes active,** would reducing contamination of one
   block's read address D0's extra loss, or do both blocks matter?

Use the [previously proposed diagnostic](ak-single-write-proposal.md)
on the **21/22** checkpoints. Measure the first far A1 query at N=16.
All 16 writes precede it. No earlier query can have carried a read into
the attention cache. The target-only replay keeps all 512 input tokens
and changes only the memory write masks. It is a different task from
a one-write history.

For each history and model `m`, let `I_m` and `T_m` be the intact and
target-only negative log likelihood (NLL) of the correct value in nats.
Define the signed penalty `P_m = I_m − T_m`. For each comparator
`c ∈ {M0, M0-d}`, compute on the same history

```text
G_c = T_D0 − T_c                   target-only gap
C_c = P_D0 − P_c                   excess competing-write penalty
I_D0 − I_c = G_c + C_c
```

D0's entire penalty includes interference that the comparator also
experiences. Subtract that comparator's penalty before attributing any
of the intact gap to competition. Retain negative values. Check the
identity per history and then average, with equal weight per history.

### Already observed

These means come from the published first-query tables. They motivated
the diagnostic. They supply no independent confirmation. Rounding is
independent in each column.

| Initialization / data | Comparator | Target-only gap | Excess penalty | Intact gap |
| --- | --- | ---: | ---: | ---: |
| [21/22](results/ak-read-gain-replication-2026-12-18/first-query.csv) | M0 | 1.2817 | 1.6861 | 2.9679 |
| 21/22 | M0-d | 1.0497 | 0.6095 | 1.6593 |
| [31/32](results/ak-single-write-screen-2026-12-18/first-query.csv) | M0 | 1.1706 | 1.7892 | 2.9598 |
| 31/32 | M0-d | 0.9297 | 0.6198 | 1.5495 |

At 21/22 the raw D0 penalty was 2.2844 nats. M0 lost 0.5983 and
M0-d lost 1.6749. The priority therefore depends on the comparator.
M0 measures the gap to the undamped matrix. M0-d asks what remains
with the same decay spectrum. They trained separately, so a change
between comparators cannot identify the causal effect of decay.
Use 31/32 as published context only. No pooling or substitute seed.

## Inputs and stop conditions

- Pin the three original A-K P1 checkpoints at update 977 from
  `94921e926c545d1f8488464e049ea87f10e5e1e0`. Use the original
  FP32 model and scoring path with initialization 21, data 22, eval
  mode, deterministic algorithms, TF32 and autocast off. Record the
  analysis revision, software, device and original evaluation batch
  size. Use the original batching and order for baseline reproduction.
  Keep analysis code separate from the pinned source tree. Recompute
  each configuration hash using the original code and recorded environment.
- Verify report, checkpoint and paired-file SHA-256 values and the
  configuration hashes against [runs.csv](results/ak-read-gain-replication-2026-12-18/runs.csv).
  Require the [control pass](results/ak-read-gain-replication-2026-12-18/gain-summary.json),
  [audit](results/ak-read-gain-replication-2026-12-18/gain-audit.json)
  and D0's [gain record](../slrn/ak-read-gain-v1.json), bits
  `432a9a3e` and `431900b1`. Apply each gain once after projection.
  Matrix models retain their original projections without gains.
- Verify the original A1 manifest digest, then select exactly 1,000
  full-load far N=16 histories in manifest order. Match case IDs and
  all eight ordered queries across arms, including positions, target
  writes, lags and value labels. Score the earliest query only. Verify
  lag 128–255 and zero public lag and age features. No answer labels or
  hidden ages enter the model. The offline mask may use the target
  write position.
- Start every replay from empty state and cache. Reproduce the intact
  prediction and both saved first-query NLLs per history using the
  [original mask](../eval/gain_diagnostics.py) in both blocks after
  public feature construction. Check all six means against the 21/22
  table. Require exact IDs, counts, masks and intact top-1 predictions.
  For numerical replay checks use absolute error at most
  `2e-5 + 2e-5 × |reference|` per scalar, including tensor coordinates.
  Use FP64 for reductions over saved FP32 scores. Check algebraic
  identities between FP64 loss differences to absolute error 1e-10.
- Require zero off-query reads and unchanged local inputs. Stop on
  missing evidence, mismatches, nonfinite values, leakage or failed
  controls. Preserve the failing case, stage and discrepancy.
  Do not drop rows, widen tolerances, retrain or switch checkpoints.
  Changes require review before resuming.

## Trace the target before changing anything

At each block and first query, reconstruct the contribution of every
write from its FP32 payload and the stored transition coefficients.
For a write at `w` and query at `q`, use `a^(q−w)` in FP64 for each
mode or row. The [scan](../slrn/scan_ref.py) adds the write after
advancing the preceding state. M0 uses ones. Compare the target term
to the target-only state and the sum to the intact state.

The tied query key gives two useful checks on the isolated read.

- In [D0](../slrn/spectral_state.py), coordinate `j` of the match
  before the gate is `a_mode^(q−w) × k_j² × v_j / 16`, using the
  tanh factors. The gate assigns one softmax weight per mode before
  the two linear read projections.
- In [M0 and M0-d](../slrn/matrix_state.py), the match is the value
  vector (including its factor of 1/4) times the scalar
  `sum_i k_i² × a_i^(q−w)`, using the normalized key. Decay can
  change this scalar without rotating the isolated projected read.
  D0's coordinate weights can change its direction.

Hold the query fixed. The gate depends on the query alone and the
remaining read operations are linear in state. Verify that projecting
the target and other contributions separately and adding them gives
the intact projected read. The nonlinear residual path can still
interact across blocks.

Record RMS at the write, query state, match, gated match where present,
projection before and after gain, local residual and post-add residual.
Record target and other-read norms and their cosine, with zero-norm
cosines marked undefined. At each block output use the model's own
frozen final head to report the target logit minus the largest competing
logit. The block-one margin is diagnostic. Only final logits determine
NLL. Report counts and means overall and by first lag in 128–159,
160–191, 192–223 and 224–255. No decisions by lag bin.

## Isolated target interventions

Start from the target-only replay. Change the specified operation in
both blocks at the first query. Recompute everything downstream.
Keep every other operation native. A positive benefit is baseline
target-only NLL minus intervened NLL on the same history.

| Test | Exact change | What it distinguishes |
| --- | --- | --- |
| Undamped target | In D0 and M0-d independently, replace only the isolated query state with that block's original target write. Run the same replacement on M0 as an identity check. | Sensitivity to attenuation and reweighting together |
| Undamped, norm matched | Rescale each undamped projected read to its native target-only L2 norm before residual addition. Check that M0-d reproduces its native read and loss. | D0 sensitivity to directional distortion at equal magnitude |
| Uniform gate | In D0 replace the 16 gate weights with 1/16 each. Preserve the tied match, projections and gains. | Sensitivity to the learned allocation including scale |
| Uniform gate, norm matched | Apply the same uniform gate and match each projected read to its native target-only norm. | Sensitivity to allocation at equal magnitude |

For norm matching use the native norm divided by the intervention norm
within model, block and history. Match the 256-vector after gain
where applicable. Stop if either norm is below 1e-8.
Reinserting each native projected read must reproduce the baseline.
Report both raw and matched effects even when their signs differ.
These tests use offline target information and provide no deployable
lag correction.

### Can a fixed decoder recover more?

Fit one diagnostic classifier per arm to the concatenated two native
target-only projected reads after gain where applicable (512 features).
Use only the first query from each of the 2,930 ordinary far histories
at all loads in the [original training prefix](results/ak-read-gain-replication-2026-12-18/training.csv).
Verify the 7,816-history prefix digest at update 977 and disjoint
public-history hashes against the evaluation set. Exclude near and long
bins. Keep the same rows and order across arms. No model updates.

Center each coordinate on the fit set and divide all coordinates by
one pooled fit-set RMS over all centered features and rows. Stop below
1e-8. Fit an FP64 linear ridge regression to 256 one-hot labels with an unpenalized
intercept, minimizing the mean of squared row L2 errors plus
`0.001 × ||W||²_F`. Solve once per arm with no tuning. Score on the
same 1,000 evaluation histories, breaking ties by lowest token ID.
Report the fit label counts, top-1 accuracy and paired probe minus
native target-only accuracy in percentage points. No probe output
enters a replay. A weak linear probe cannot establish information loss.

## Competing writes and block interactions

For each model separately, cache its own two target-only projected
reads. In an intact replay substitute just block 1 or just block 2 at
the first query, after gain and immediately before residual addition.
Never transplant activations across models, examples or blocks.
Keep intact writes, local inputs and earlier tokens. Recompute the
feed-forward layer and all later operations, including block 2
attention after a block 1 change. Do not copy the target-only local
residual or freeze downstream activations.

Let `L00 = I`, `L10` and `L01` denote neither, first-only and
second-only substitutions. Check that substituting both gives
`L11 = T` within tolerance, then use the verified T for the following
accounting. This check works because each [block](../slrn/model.py)
reads from the same public key features and this is the first query.
Substituting intact reads must also be an identity.

```text
B1 = ((L00 − L10) + (L01 − L11)) / 2
B2 = ((L00 − L01) + (L10 − L11)) / 2
interaction = L00 − L10 − L01 + L11
```

Report all four losses, both single substitutions and the signed
interaction. Averaging over the two substitution orders splits the
interaction equally. Check `B1 + B2 = P` and, for each comparator,
`(B1_D0 − B1_c) + (B2_D0 − B2_c) = C_c` per history. These are
attributions under this substitution rule. Neither block acts in
isolation in the trained network.

## Paired uncertainty and decisions

Freeze one family of **17** decision contrasts before inspecting traces.
Benefits and contributions below are in nats except for probe lifts.

| Count | Per-history effects |
| ---: | --- |
| 4 | G and C against each comparator |
| 4 | Undamped benefits for D0 and M0-d, their difference (D0 minus M0-d), and norm-matched undamped benefit for D0 |
| 2 | Raw and norm-matched uniform-gate benefits for D0 |
| 4 | D0 minus comparator for B1 and B2 against each matrix |
| 3 | Probe minus native target-only correctness for each arm, scaled by 100 |

In A1 manifest order, use NumPy PCG64 seed 11 to draw 100,000 samples
of 1,000 histories with replacement. Generate zero-based int64 indices
in row-major order with `integers(1000, size=(100, 1000))` per batch.
Reuse each batch for all arms, conditions and contrasts. Compute each draw's mean
difference in FP64. Use linear percentiles at `2.5/17` and `100 − 2.5/17`
percent for Bonferroni family coverage of approximately 95%. Report
ordinary 95% paired intervals for each effect and for the individual
penalties, single-block benefits and interactions as context. Use only
the adjusted intervals to qualify effects. These intervals condition on the
existing checkpoints and fixed probe fits. They cannot correct for the
prior inspection of aggregate results or estimate training-seed variation.

Call an effect positive if its adjusted lower endpoint exceeds
**0.10 nat** or, for a probe, **3 percentage points**. A negative effect
uses the mirrored upper bound. An interval wholly inside the corresponding
band means small at this resolution. Otherwise report unresolved. These
are proposed investigation thresholds. A 0.10-nat improvement corresponds
to about 10.5% higher geometric mean probability for the correct token.
Three points mean 30 answers per 1,000 histories. Neither threshold
changes a model acceptance rule.

### What changes next

Apply the following rules separately to G and C. Positive against both
matrices gives priority to the corresponding D0 investigation. Positive
against M0 alone warrants only a comparison with the undamped reference.
Positive against M0-d alone calls for reviewing that comparator's learned
solution. If the signs conflict, report comparator dependence and defer
a general change. With neither positive, close small or reversed deficits
and leave uncertain ones open without escalation. Report all contrasts
regardless of which decisions they support.

| Outcome | Decision for a later proposal |
| --- | --- |
| Only G merits priority | Investigate isolated retrieval. Defer changes aimed at competing writes. |
| Only C merits priority | Investigate sensitivity to other writes. Leave the isolated reader alone. |
| Both merit priority | Keep two separate work items. Require each future change to report both effects so one gain cannot hide a regression in the other. |
| Neither merits priority | Stop general D0 redesign on this evidence. Retain the comparator-specific findings. |

For a prioritized **target-only gap**, use these fixed interpretations.

- A positive undamped D0 benefit supports investigating attenuation.
  A positive D0 minus M0-d benefit shows that the intervention narrows
  their gap. Without that contrast, avoid attributing the extra D0
  loss to decay. If norm matching preserves a positive D0 benefit,
  investigate relative mode weighting. A raw benefit alone motivates
  an amplitude control. A negative raw benefit argues against removing
  attenuation as tested.
- A positive norm-matched gate effect motivates testing allocation.
  If the raw benefit is positive and the matched effect is small,
  investigate scale first. A negative raw effect argues for keeping the native
  gate over a uniform replacement. A matched benefit with a raw loss
  would require a scale-preserving test.
- A positive D0 probe lift warrants investigating the downstream
  decoder. If either matrix also shows a lift, include that arm in
  the decoder investigation. A matrix-only lift gives no such reason
  for D0. Small, negative or unresolved D0 probe effects give no
  support for a decoder change. If no intervention helps, retain
  the gap as unexplained. A binding failure would require separate evidence.

For a prioritized **excess penalty**, a positive block contribution
against both matrices nominates that block for an interference test.
If both qualify, test their joint response. If neither qualifies or
the comparators nominate different blocks, keep the whole-path result
and defer a block-specific change. As a conservative check, compare
the two mean marginal benefits for any nominated D0 block. If their
product is negative, require a joint test before targeting it alone.
Treat negative contributions as offsets.
Do not promote small or unresolved effects based on a trace or lag bin.

## Deliverables after approval

Preserve the revision and hash inventory, environment, ordered case
digest, baseline checks, per-history losses, paired contrasts, probe
fit manifest, trace summaries and all failures in a separate analysis
directory. Report the two decompositions, uncertainty, control results,
limitations and resulting decisions together. Keep raw histories,
weights and individual activations out of the documentation. Any
training change, additional seed or follow-up experiment requires
a separate decision.
