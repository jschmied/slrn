# Track B · How many rotation lanes suffice?

Draft B on SLRN `bc20efd0f6f0a4348f11a3c0c31d457263a934c8`.
Registration for review only. No runs or tuning. Prior screens remain closed.

## Predictions before fitting

Each entry predicts the absolute group classification gate through 256
on each of the two seeds. Expect every cyclic control to pass. Predict
SO3x4 retention against SO4x3 on both D4 and S3. Confidence is lower
for the single-lane fits, where the representation exists but the same
training recipe has less room for optimization error.

| Arm | D4 | S3 | Q8 | Q8 operator and sign prediction |
| --- | --- | --- | --- | --- |
| SO3x4 | Pass | Pass | Miss | Weak central separation if products are accurate |
| SO4x3 | Pass | Pass | Pass | Small product errors and separated signs |
| SO4x2 | Pass | Pass | Pass | Small product errors and separated signs |
| SO4x1 | Pass | Pass | Pass | Separated signs, less certain product accuracy |
| Q | Miss | Miss | Pass | Small product errors and separated signs |
| C | Miss | Miss | Miss | Commuting actions cannot flip swap predictions exactly |

For SO3x4 on Q8 expect a smaller minimum opposite-sign orbit distance
than Q in each seed. A classification pass would be a surprise worth
examining for product violations or word-dependent encoding. A large
sign distance with large relation errors is possible too. These
forecasts add no gates or thresholds.

## Primary question

Can four independent SO(3) lanes retain the D4 and S3 classification
performance of three full SO(4) lanes at equal state width 12? The
primary endpoint is strict both-correct on the length-256 group swap
pairs. The noninferiority margin is **one percentage point**, applied
separately to each task and seed. Predict retention on both tasks.
SO4x2 matches the SO3 transition count at narrower width. SO4x1 is the
single-lane floor. These comparisons are descriptive. Group dimension,
lane count, width and compute cannot all be matched at once.

Q8 is a separate diagnostic. Score finite-word classification, agreement
with multiplication and separation of opposite signs independently.
Report length 512 as stress throughout. No attention or retrieval claim.

## Arms

Use six learned token operators and a bias-free K-class head, K=8 for
D4 and Q8, K=6 for S3. Totals include the head. State bytes are FP32
per sequence. MACs cover one serial dense matrix-vector update, excluding
table construction, lookup, traffic, scratch and the final width × K head.

| Arm | Width | Transition scalars | Total K=8 / K=6 | Bytes | MACs |
| --- | ---: | ---: | ---: | ---: | ---: |
| SO3x4 | 12 | 72 | 168 / 144 | 48 | 36 |
| SO4x3 | 12 | 108 | 204 / 180 | 48 | 48 |
| SO4x2 | 8 | 72 | 136 / 120 | 32 | 32 |
| SO4x1 | 4 | 36 | 68 / 60 | 16 | 16 |
| Q or C | 16 | 96 | 224 / 192 | 64 | 64 |

Keep Q and C as in [C3](track-b-c3.md). For each SO arm exponentiate a
full real skew matrix per lane and token. Order planes lexicographically
(12,13,23 for SO3 and 12,13,14,23,24,34 for SO4), with negative raw
entries above the diagonal. Later operators multiply on the left.
Initialize each lane at (1,0,1) or (1,0,1,0) divided by √(2 × lane count).
Use independent lanes, no injection, mixing or state normalization.
Score by serial FP32 updates and 4 times a linear map with unit head rows.

Reset the CPU generator to base+1 before constructing each model.
Draw the head first and require byte-identical initial heads at equal
width. Use C3's FP64 Gaussian draws, identity center and scalar bisection
to RMS basis displacement 0.1 over all six tokens, lanes and basis
columns of the applicable dimension. Cast to FP32. Clone each arm's
initial arrays across laws, resetting optimizer state. No constructed
solution or previous fit initializes training.

## Pairing and budget

| Task | CPU fixture | Disposable probe | First | Second |
| --- | ---: | ---: | ---: | ---: |
| D4 | 836100 | 836200 | 836300 | 836400 |
| S3 | 837100 | 837200 | 837300 | 837400 |
| Q8 | 838100 | 838200 | 838300 | 838400 |

Use the [transfer](track-b-d4-s3.md) generator for D4 and S3, and C3's
for Q8. Retain the exact alphabets, left-action oracles, internal
noncommuting swaps, joint quotas, independent opaque permutations and
separate cyclic targets Z8, Z6 and Z8 respectively. Keep the S3 identity
trainable. Offsets 0 through 6 select codebook, model, main, diagnostic,
final, bootstrap and warm streams. Seal all inputs before fitting.
Reject duplicates across main and evaluation streams including twins.
All arms and laws within a task-seed see identical input orders.

* Warm up with 125 cycles in fixed order 1,2,3,4, each update using
  192 uniform iid words with replacement. L1 directly teaches token
  labels. Then use 150 fresh permutations of 8,12,16,24,32 with
  96 shuffled pairs per update. No pair metadata or intermediate labels.
* Keep all 1,250 deterministic FP32 AdamW updates, betas (0.9,0.999),
  epsilon 1e−8, zero weight decay, mean final CE, global norm clip 1
  and LR 0.001 + 0.0095(1+cos(πi/1249)) for i=0…1249. Each fit uses
  240,000 presentations and 2,889,600 input positions.
* Diagnostic panels use 288 pairs plus 288 ordinary words per main
  length for D4/S3, 256 plus 256 for Q8. Final panels add 64,128,256,512
  to the main lengths. Use 2,304 pairs plus 2,304 ordinary words per
  final length for D4/S3 and 2,048 plus 2,048 for Q8. At lengths ≥64
  put half the swaps entirely within the first quarter and half in
  the complement, retaining the registered balance within strata.

## Decision order

1. Check pin, reviewed probe linkage, regenerated streams, starts, seals,
   numerical parity, finite arrays, rotor validity and offline recount.
   Fail closed on interruption or discrepancy. Treat any group pair
   both-correct for C as a commuting-control review. Replay from counts
   in FP64 and inspect margins before interpreting that cell.
2. Within each task-seed fit Q and C on both laws first. Require C on
   the cyclic law to reach 95% paired item and ordinary accuracy separately
   at every diagnostic length. On failure stop that cell with final
   panels unopened. On success fit all four SO arms on both laws, even
   if Q struggled. Finish every scheduled fit in the cell before opening
   final panels. Complete the other cells regardless of outcome, subject
   to shared integrity checks. No early success stop or replacement seed.
3. Require C and each compared arm to reach 99% paired item and ordinary
   accuracy separately on the cyclic task at every final length through
   256. Control failure leaves affected comparisons inconclusive.
   For an absolute group pass require ≥99% paired items, ordinary items
   and both-correct pairs separately at every final length through 256.
   Use unrounded counts. A tie misses. Publish every arm's raw results.
4. For D4 and S3 let X and Y be the aligned indicators of both twins
   correct at 256 for SO3x4 and SO4x3 respectively. Report all four
   joint counts and Δ = 100 mean(X−Y) pp. Require a qualified SO4x3
   group pass for a viable reference. Require an SO3x4 group pass and
   **lower bound strictly above −1 pp** in the same cell for retention.
   Use the 2.5th percentile of 10,000 paired whole-pair bootstrap Δ
   draws, NumPy linear interpolation. Use one default_rng(base+5)
   stream across final lengths in ascending order, drawing arrays of
   shape (10000, pair count) of uniform indices with replacement,
   shared by all arms. Report both 2.5 and 97.5 percentiles. A joint
   ceiling gives a degenerate interval. Flag it and report the fraction
   of observed SO4-only wins and the number of additional such losses
   needed to reach the margin. This is a fixed-panel screen conditional
   on trained weights. It supplies no population guarantee at ceiling.
5. Require both seeds per task and all four cells for cross-task
   retention. A miss does not establish superiority in the opposite
   direction. Report the two narrower arms against both primary arms
   with the same counts and intervals, without substituting them into
   the decision. No pooling, best-length selection or stress override.

## Group diagnostics

For D4 and S3 retain the transfer FP64 multiplication, token agreement,
orbit distances, inverse, commutator and insertion checks. The usual
planar polygon action A embeds as diag(A,det A) in SO(3). Append an
identity coordinate for SO(4). The fixed start separates rotations and
reflections via its third coordinate. Verify each constructed orbit
with its own normalized head. Even one SO4 lane can represent these
laws. The learned test also measures optimization.

For Q8 report three distinct outcomes per arm and seed.

* **Classification.** Use the absolute group and cyclic criteria above.
  Q is the positive group reference. Report its status. Keep Q8 entirely
  outside the D4/S3 retention verdict.
* **Relations.** Decode token IDs. In FP64 form R(1)=I, R(−1)=T(+i)²
  and use the six direct learned matrices for the other elements.
  Report the maximum and RMS over all 64 residuals
  ‖R(g)R(h)−R(gh)‖_F / √width, plus per-lane values scaled by √dimension
  in the denominator. Report the three positive-axis squares against
  R(−1), the three fourth powers against I, inverse-token products,
  ij=k, ji=−k and commutator iji⁻¹j⁻¹=−1. Use transposes for operator
  inverses in the commutator and check the direct negative tokens
  separately. The i-square match is definitional.
* **Central sign.** Report ‖R(−1)−I‖_F / √width, the four distances
  ‖R(g)h₀−R(−g)h₀‖ for g=1,i,j,k and their minimum. On every swap
  panel report the fraction of all decoded prediction pairs related
  by central negation, with ties counted as failures. Also report
  both-correct and the sign relation among pairs missing at least one
  target, marking empty denominators. A correct relation can accompany
  two wrong labels.

An exact Q8 homomorphism into SO(3) kills −1. Otherwise its image
would be a half-turn, whose square roots in SO(3) are quarter-turns
around that same axis. The images of i and j would commute, contradicting
their commutator −1. This holds lane by lane in a direct product.
A classifier on finite words need never realize a homomorphism.
Check known quaternion left actions in 4D and the conjugation action
in 3D as fixtures. Both obey the products. Only the former separates
the signs. Retain all continuous diagnostics without post-hoc thresholds.

## Verification and cost review

Test the independent permutation and quaternion oracles, product order,
quota support, seals, swaps, exact solutions, skew gradients and numerical
parity. Exercise closed and expanded paths, margin equality, discordant
pairs, ceilings, ties and tampered receipts on CPU. Compare serial,
tree and prefix logits at rtol=atol=1e−3. Require a separately pinned,
reviewed disposable GB10 probe for each task before scoring. Use C3's
timing protocol for all nine update lengths and 36 final batches per
length for D4/S3 or 32 for Q8. Price four initial fits or twelve expanded
fits per cell, at most 72 fits across six cells. Report training,
table, serial, tree, prefix, head, peak allocation and dispatcher costs.
Arithmetic alone gives no speed verdict.

Seal the environment, pin, probes, codebooks, inputs, initial and final
weights, training traces, progress, logits, scores and timings outside
the checkout. Keep stdout, stderr, status and failed attempts. Regenerate
and recount offline. For every length report denominators, ties,
margins, NLL, item and strict pair scores, relation, early vs remaining
swaps where applicable and conditional paired intervals for contrasts.
No automatic follow-on.
