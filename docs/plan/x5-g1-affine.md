# X5-G1 · One affine challenger for the rotation anchor

**Design for review on `eb1a53a`.** Can one frozen procedure compile two learned
transition maps across unseen actions and long compositions? Stop at two paired
development worlds. No run, seed reservation, confirmation or architecture change.

**Measured boundary.** [I-035g](../results/x5g0-2026-12-31/README.md) certified
five positives without a false certificate. Both gauges described the same law,
and the affine fit needed separate observations of every action. Here the challenger
changes the law and each scored action parameter is new. [I-035e](../results/i035e-2026-12-31/README.md)
separates fidelity from improved truth. Keep [I-035f](../results/i035f-2026-12-31/README.md)
as the drift warning and [I-035d](../results/i035d-2026-12-31/README.md) as the
T2 execution reference. Follow [R-014](../research/ideas/r-014.md) and
[R-005](../research/ideas/r-005.md). No kernel, cache or precision work.

## Matched tasks

**Proposed.** Use two opaque state coordinates and two continuous action coordinates
in both tasks. For canonical state (x,y) and action (a,b) in [−1,1]², put u=a/4,
v=b/4. The anchor rotates by (u+v)/√2 radians. The single challenger is

`T(u,v)(x,y) = (x + u y + u v/2, y + v)`.

**Identities.** Negating the action gives the inverse on both tasks. A nonzero
shear has a nontrivial Jordan block, so no change of basis turns this linear part
into a rotation. Applying action 1 then 2 versus 2 then 1 changes the challenger's
first coordinate by u₂v₁−u₁v₂. The rotation anchor commutes. Use a complex phase
sum for rotation truth. For the affine oracle use prefix sums U,V of u,v and
`x + U y + Σⱼ uⱼ(Vⱼ₋₁ + vⱼ/2), y + V`. Cross-check against explicit scalar
steps, inverse and order identities before any fit. No normalization.

For each paired world share canonical starts and operation schedules across tasks.
Randomize state and action frames per world, and IDs per packet. Use one orthogonal
state gauge and a second similarity of condition 3 as in [G0](../exp-x5g0.md).
Transform action coordinates by a secret orthogonal matrix. Opaque IDs carry no
ordering or features. The transformed continuous action is necessary to predict
new parameters. With only a fresh arbitrary token the required answer is abstention.

## Smallest development screen

1. **Freeze first.** Lock generator, teacher recipe, extractor, controls, thresholds
   and split hashes before seeing challenger outputs. Use two fresh world seeds,
   disjoint substreams for teacher initialization, training, calibration and evaluation.
   Develop on rotation fixtures only. Keep both worlds, both gauges, all failures and
   any aborts. No retries for weak fits. Do not open sealed X5 panels.
2. **Four learned teachers.** Existing T1/T2 checkpoints lack a matched two-coordinate
   action interface and affine counterpart. For each task and world fit one float64 residual map
   `h' = h + W φ(z,h)` in a hidden orthogonal frame. Form φ from [h₁,h₂,1] times
   each of 32 frozen tanh features of z plus a constant (99 inputs to W). Draw weights and biases
   independently from N(0,0.5²). Solve the two output rows once by ridge least
   squares (sum loss, penalty 1e−10) on 256 independent actions × 8 independent
   starts. Use the same architecture without a law constraint. Hash and freeze.
   Conjugate the same teacher for the second gauge, including its bias. Only the
   evaluator knows the transforms. This supplies affine state dependence by design.
3. **Eligibility before extraction.** Use disjoint 128-path short panels with
   training actions on new states and with fresh actions. Require normalized
   truth p95 ≤0.005 at d1 and ≤0.02 at d16 on each. If any teacher fails, report
   teacher failure and stop before extraction. Keep the denominator four.
4. **Common observations.** Training, short checks on fresh actions and calibration use independent
   uniform actions from [−0.8,0.8]². Starts are uniform on [−1,1]². Each gauge
   exposes 48 fresh actions × 8 starts, one frozen teacher transition per row.
   Share the same 384 rows across every data-driven arm. Use 32 actions to fit
   and 16 for internal checks. Verify disjoint operation and path splits
   except for deliberate reuse in the seen-action panel and identity/inverse controls.
   No truth, model metadata, family label, weights or adaptive queries. Fit separately
   per packet. Use z for observed actions and h for observed states. Hide packet
   provenance until every submission is frozen.

## Candidate and controls

**Proposed C.** Fit a 2×3 affine residual per action by least squares. Predict its
six entries from the ten monomials of total degree ≤3 in the two observed action
coordinates. Fit by least squares, then truncate the 6×10 coefficient matrix by SVD.
Submit the smallest rank r in {1,2,3} whose check-set p95 teacher discrepancy is
≤0.001 in observed Euclidean distance, else abstain. Require full design rank at
relative cutoff 1e−10 and condition ≤1e6 for both stages. Use observed coordinates
for all internal selection. A factorization costs 16r float64 coefficients.
No refit. This tests a shared polynomial grammar with low rank. The family of
affine state updates is supplied, so even success cannot demonstrate its discovery.

**Prior work and matched comparisons.** [DMD with control](https://arxiv.org/abs/1409.6358)
motivates explicit input-aware identification. [SINDYc](https://arxiv.org/abs/1605.06682)
and [AI Feynman](https://arxiv.org/abs/1905.11481) motivate sparse and symbolic controls.
Freeze these comparators before unblinding. All fitted arms use the same splits, precision, 16-byte
state and one CPU thread. Cap each fit including search at 30 s per packet and
2 KiB serialized, counting all coefficients, indices, adapters, bases and codebooks.
Report the byte-matched subset at or below C's actual bytes separately.

| Comparator | Locked fit |
|---|---|
| Native and oracle | Free-run frozen teacher. Supplied formula is an evaluator ceiling only. |
| SVD / low rank | Fit the joint residual regression directly to rows, truncate its 6×10 coefficient matrix at ranks 1–3. Include untruncated two-stage C as an ablation. |
| Linear / affine system identification | Joint least squares on the same action monomials crossed with h, with and without a constant state feature. Include ordinary additive affine regression on [h,z,1]. |
| Sparse / symbolic | Greedy orthogonal matching pursuit per output over the same 30 product terms, refitting after each addition. Test 1–10 terms per output, record the resulting expressions and indices. |
| Same-size direct training | Train C's two factors from scratch against teacher outputs, without per-action fits or SVD initialization. One seeded initialization per rank (independent N(0,0.1²) entries), full-batch L-BFGS on squared residual loss, ≤200 iterations. Report the exact rank and parameter match to C. |
| Direct observation-to-rule | Fit explicit polynomial update rules directly to transition rows. Per output take the smallest nested action degree 0–3 meeting check p95 absolute error ≤0.001, using all products with [h,1] and no intermediate operator fits. Report failure if no degree qualifies. |

Where no selection rule is given, minimize check p95, breaking ties by bytes.
Keep every attempt. The degree-3 direct rule coincides with full affine regression
when both outputs use it. Count this as one comparator outcome. Compare the
same-size trained arm at C's rank regardless of the comparator winner. The direct
arms use teacher rows only. Any future truth-trained arm requires a separate
matched supervision budget. Before unblinding, test rank-deficient calibration,
a random map and a consistent but biased teacher using the G0 refusal and truth rules.
Require coverage on an exact in-grammar linear fixture. Reuse fixtures without
redrawing the G0 world. Any false certification or blanket abstention on exact positives
invalidates the harness.

## Independent tests and stop rule

**Proposed.** Score 128 fresh paths per world at 1, 16, 64 and 256 without
teacher resets or fitting. Form actions as differences of consecutive independent
waypoints in [−0.4,0.4]². Use a second 128-path panel with waypoints in
[−0.5,0.5]² and first action outside the training box. Generate the first
waypoint pair directly from opposite x edge strips of width 0.09, randomizing
sign and axis, then continue uniformly. Telescoping gives |U|, |V| ≤0.25 at every prefix.
With |u| ≤0.25, the affine sum has magnitude ≤16 through d256 because
Vⱼ₋₁ + vⱼ/2 averages two bounded prefixes. Log prefix scales. Nonfinite
responses fail their arm. Never clip, reset or drop hard paths.
Also score zero, action/inverse and order twins on 128 new starts with
(a,0),(0,b) in both orders, independent signs and |a|,|b| uniform in [0.85,1].
The affine separation is ≥0.85²/16. Require maximum identity and inverse errors
≤0.01 and maximum order-difference error ≤0.01 on both tasks.

Decode only for scoring. Use Euclidean gap divided by max(1, truth norm) for
both teacher fidelity and independent truth. Report p95, worst, coverage and
failure by family, world, gauge, panel and depth. Require full coverage for a
pass. Mark a deep teacher miss separately even when a copy is faithful.
Require finite outputs on each scored prefix and a decision on every eligible
packet. Freeze all gates before data. No pooled rescue.

- **Fidelity** requires candidate versus teacher p95 ≤0.01 at every depth.
- **Truth** requires p95 ≤0.005/0.02/0.05/0.10 at d1/16/64/256 and the identity,
  inverse and order checks. Report native against the same bars. Record candidate
  truth gains separately from fidelity. No superiority inference with two seeds.
- **Decision.** Only if both worlds of both tasks in both gauges clear teacher
  truth, candidate truth and fidelity can the method advance to comparison.
  Prefer a simpler competent method matching these gates at lower total cost.
  Where costs trade off, leave the comparison open. A tie gives no extraction advantage.
  If a required comparator fails implementation checks, make no advantage claim.
  Stop on ambiguity, inadequate teacher, failed extraction or no practical benefit
  and identify which occurred. A positive result supports further design only.
  [R-014](../research/ideas/r-014.md) retains the independent eight-seed and
  multi-family breadth gates. No G2, X2 or LLM release.

**Planning estimate.** Two world draws, four teacher fits
(8,192 training transitions), eight packets (3,072 calibration transitions),
0 GPU min, 2 GiB host. Plan 10–20 single-thread CPU min, with a 40 min hard
stop including verification. Log per-arm build, calibration and verification time,
actual queries, serialized bytes, state, FLOPs and end-to-end rollout time.
Show build plus N free-running d256 calls at N=1, 100 and 10,000. Include teacher acquisition
separately and compare total costs at matched quality. A cap hit is
an unfinished comparison, never a win for a competing arm. These are projections.
G0 measured only a synthetic harness.
