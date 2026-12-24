# Track B · D4 and S3 transfer

Frozen from the reviewed draft `b0444c1a` on SLRN
`3304e611136e6383acf9ec5d200df1e087aaddde`. The implementation
calls the restricted arm `SO4x4r`. The registered comparison is
restricted minus Q. See [running and verifying](#running-and-verifying).

## Question and prediction

[C3](track-b-c3.md) ended at `candidate_only` on 819300. Q and both
full SO4 controls tied on Q8. Keep that result and the failed 509900
control closed. Transfer the **learning recipe** to new group laws,
with fresh weights and opaque codebooks. No Q8 weights, retrieval,
memory, sandwich action or C4 coupling. One paired seed per task.
D4 is primary and S3 checks whether the direction repeats.

We predict that the real orthogonal arms will compose noncentral
involutions more reliably than signed quaternion left multiplication. Score classification and operator fidelity separately.
A good classifier can encode extra information about the word and
need never implement a group homomorphism.

Write D4 for the symmetries of a square (order 8) and S3 for the
symmetries of a triangle (order 6). In one unit-quaternion lane the
only element of order two is −1. In a product of lanes every involution
is a tuple of central signs. Thus an exact representation sends the
reflection s to a central element, and s r s = r⁻¹ forces the image
of r to equal its inverse. Its image is abelian. This obstruction also
holds with independent learned axes in each lane. It gives **no**
numerical accuracy ceiling for a trained Q classifier on finite words.

## Inputs and independently checkable oracle

Let n be 4 or 3, K = 2n. Encode rᵃsᵇ by 2a+b with a modulo n and b
modulo 2. Start at (0,0). Reading token (u,v) updates the state to
(u + (−1)ᵛ a mod n, v XOR b). Later tokens multiply on the left.
Each row defines six canonical IDs in order. Fit a separate cyclic
positive control on the exact same words by summing the listed steps
modulo K from zero.

| Task | IDs 0 through 5 | Cyclic steps in the same order |
| --- | --- | --- |
| D4 | r, r⁻¹, s, rs, r²s, r³s | 2, −2, 1, 3, 5, 7 in Z8 |
| S3 | r, r⁻¹, s, rs, r²s, identity | 2, −2, 3, 5, 1, 0 in Z6 |

The S3 identity is an ordinary learned token. Never mask it or supply
its action. Independently permute token IDs, group labels and cyclic
labels in that order using NumPy default_rng(base). Expose only opaque
tokens and the final target for the selected law. Each law uses all K
outputs, including identity. No padded output classes.

Swap two adjacent **noncommuting** tokens strictly inside the word.
Equality would let us cancel the shared prefix and suffix and
would imply that those two tokens commute. All counts and the cyclic label are unchanged. Reading r then
s yields r⁻¹s, while s then r yields rs. The reflection bit b agrees
within every pair. In D4 the two rotation indices differ by 2. In S3
they differ by ±1 modulo 3 and the suffix can reverse the direction.
For the relation metric compute the full ordered difference
δ = g_twin g_original⁻¹ from the oracle for each pair. Require the
same difference between decoded predictions. For cyclic labels require
equality. Simply predicting unequal labels is insufficient. Every
commuting fixed-start arm has paired item accuracy at most 50% and
both-correct exactly zero in exact arithmetic.

## Sampling and leakage checks

Use [C3's sampler](../data/c3.py) with the following replacement rules.
The old sign flip and joint-bin formulas are specific to Q8.

- Sample uniform iid canonical tokens. On paired panels select a
  zero-based site j uniformly from 1 through L−3 within the specified
  stratum. Rejection-sample the two tokens uniformly over ordered
  noncommuting pairs. Generate the swapped twin. Enforce quotas by
  rejection, without conditioning on a prediction. Randomize which
  orientation comes first with a fair coin. Keep the two aligned
  halves followed by independent unpaired words for scoring. Shuffle
  the training items together, exposing no pair metadata.
- A cyclic answer z satisfies z mod 2 = b. Put t = floor(z/2).
  An unpaired bin is (b,t,a). A pair bin is (b,t,edge), where edge is
  a mod 2 in D4 and the **missing** rotation index among {0,1,2} in
  S3. D4 has 32 unpaired and 16 pair bins, S3 has 18 of each.
  For evaluation use equal counts per bin separately within each
  swap stratum. For diagnostics this gives 18 D4 or 16 S3 pairs per
  bin. For each long final stratum it gives 72 D4 or 64 S3 pairs per
  bin. Check actual support and exact marginal counts.
- Each main training batch has 96 pairs. Use six per D4 bin.
  For S3 use five per bin plus one for each (b,t) at edge
  (t + c) mod 3, with c the zero-based main cycle. Both marginals
  are uniform in each batch and all pair bins balance every three
  cycles. For each main length generate the 150 batches in aggregate
  and shuffle within bins before allocation.
- Main lengths 8, 12, 16, 24, 32 have diagnostic panels of 288 pairs
  and 288 unpaired words each. Final lengths add 64, 128, 256, 512.
  Each final length has 2,304 pairs plus 2,304 unpaired words
  (6,912 items, 36 batches of 192). At each length ≥64 exactly half
  of the pairs satisfy j+1 < L/4 and the rest use the complement.
  At shorter lengths use all legal sites. Unpaired words have no
  engineered adjacency. Reject duplicates across main, diagnostic and
  final streams per task, including twins. Only short warm-up may repeat.
- Use disjoint bases in the following table. Offsets +1 through +6 are
  model initialization, main sampler and shuffles, diagnostics, final
  panels, bootstrap and short warm-up. Generate and fingerprint all
  streams before fitting. No seed selection, reroll or tuning on panels.

| Task | CPU smoke | GB10 cost probe | Scored base |
| --- | ---: | ---: | ---: |
| D4 | 831100 | 831200 | 831300 |
| S3 | 832100 | 832200 | 832300 |

## Arms and training budget

Keep C3's four-lane Q and C, three- and four-lane full SO4, and Tiny.
Use a K-row head. Counts include the head. State is per sequence in
FP32, excluding weights, scratch and the output. The unrestricted SO4
controls bracket Q's parameter budget. Only the four-lane one matches
its state. The additional restricted fit below tests both matches at
once.

| Arm | Transition parameters | D4 total | S3 total | State |
| --- | ---: | ---: | ---: | ---: |
| Q or C | 96 | 224 | 192 | 64 B |
| SO4x3 | 108 | 204 | 180 | 48 B |
| SO4x4 | 144 | 272 | 240 | 64 B |
| SO4x4 restricted | 96 | 224 | 192 | 64 B |
| Tiny | 192 before head | 224 | 216 | 48L B incremental KV |

For the **restricted SO4x4** comparison use four independent learned
skew entries per lane and token, in one-based planes 12, 13, 23, 34.
Set 14 and 24 to zero, fill the opposite triangle by antisymmetry,
then exponentiate as for full SO4. No dummy trainable weights.
This matches stored scalars and state, without matching effective
degrees of freedom or compute. It also favors a coordinate subspace.
Keep it separate from both full arms and report it even on failure.

- Initialize every lane at (1,0,1,0)/√(2 × lane count). Use C3's
  identity-centered Gaussian initialization and RMS basis displacement
  0.1. Draw heads first and share initial head arrays at equal width.
  Reuse identical starts across the two laws per arm. Use serial dense
  updates for scoring and `4 * F.linear(h, F.normalize(W, dim=-1))`
  on concatenated recurrent states. No bias, hidden injection, lane
  mixing, intermediate losses or state normalization. Keep Tiny's
  architecture, causal mask and unconstrained final linear head.
- As in C3, 125 cycles in fixed order 1,2,3,4, each step 192 uniform
  iid words with replacement, uint8 draws from the +6 stream. Length
  one directly teaches token labels. Then 150 cycles, each a fresh
  permutation of the five main lengths. Same order for all fits on
  that task. Each fit sees 240,000 presentations and 2,889,600 positions.
- One continuous deterministic FP32 AdamW trajectory per fit,
  betas (0.9,0.999), epsilon 1e−8, zero weight decay, clip global
  gradient norm at one. Use mean final-label cross-entropy. Before
  update i = 0,…,1249 set LR to 0.001 + 0.0095(1 + cos(πi/1249)).
  No restart, validation selection or extra steps.

## Before a scored run

1. Test the oracle against explicit permutations of the n vertices
   x ↦ a + (−1)ᵇx mod n. Check every group product, inverse and
   triple, every word through length six, all legal swaps, and the
   orientation of suffix conjugation. Enumerate achievable bins by
   dynamic programming at all requested lengths and swap strata.
   Require quotas, uniqueness, balanced labels and reproducible seals.
   Fail closed on exhaustion or an unreachable bin.
2. As a deterministic reference, use r = R₁₂(2π/n) with identity
   on coordinates 3,4 and s = diag(1,−1,−1,1). Both have determinant
   +1. The orbit of (1,0,1,0)/√2 separates all 2n elements by planar
   angle and sign of coordinate 3. Use orbit points as unit head rows.
   Each rᵃs acts in the first three coordinates as a half-turn about
   an in-plane axis, so the restricted exponential can also express it.
   Check perfect oracle decoding through 512, including identity,
   inverse and repeated-reflection words. Check a cyclic complex-plane
   oracle analogously. Constructed weights never initialize a fit.
3. CPU smoke must exercise both stop and expansion paths, sealed
   recount, parity, gradient, corruption and checkpoint tests. Then
   review a separate sealed probe for each K before either screen.
   Use [C3's cost protocol](track-b-c3.md#cost-calibration) with all
   nine update lengths and 36 batches per final panel. Time head,
   serial, tree, prefix and table work consistently with C3. Check
   serial vs tree/prefix logits at rtol = atol = 1e−3. Report state,
   peak allocation, wall times and dispatcher minutes separately.
   Per task budget four initial fits or twelve expanded fits plus
   fourteen full evaluations including the two Tiny budget checkpoints.
4. For each task compute Tiny's checkpoint from that probe. With W
   and M denoting counted operations per warm and main cycle, take
   k = floor((125 W_Q + 150 M_Q − 125 W_Tiny)/M_Tiny). Require
   0 < k < 150. Save at step 500 + 5k and at equal data. Report the
   actual counted ratio and incomplete counter coverage. For Tiny
   calibration use the first diagnostic example of each cyclic class
   at each main length on the disposable probe, 2,000 AdamW steps at
   LR 0.003 cycling lengths. Require 5K/5K unique-top hits and later
   at least 95% paired **and** unpaired equal-data cyclic accuracy at
   every main length for an interpretable attention comparison.
   Failure leaves attention inconclusive without vetoing recurrent fits.

## Frozen decisions

Apply these rules per task in order. Complete both tasks independently
unless a shared integrity failure invalidates both. A miss on one task
never changes the other protocol. Score ties as misses. Percentages
refer to raw counts before rounding.

1. **Integrity.** Wrong pin, probe or data linkage, broken seals,
   nonfinite arrays, near-zero rotor fallback, failed numerical checks,
   interrupted fits or an offline recount discrepancy give no verdict.
   Any both-correct group pair from C triggers `review_commuting_pair`.
   Inspect FP64 count-based replay and margins before interpretation.
2. **Diagnostic gate.** First fit Q and C on both laws. Reload final
   weights and score only the five diagnostic lengths. Require C on
   the cyclic law to reach 95% paired and unpaired item accuracy at
   each length. Otherwise `diagnose_positive_control`. Either stop
   leaves all final panels unscored. On success fit both full SO4
   models, restricted SO4x4 and Tiny on both laws even if Q struggled.
   Complete all fits before opening final scores.
3. **Positive control.** Require C on the cyclic task to reach 99%
   paired and unpaired at every final length through 256. Failure gives
   `diagnose_positive_control`. Also require the same cyclic check for
   each arm involved in a directional comparison. A failed arm control
   makes that comparison inconclusive. Keep all raw outcomes visible.
4. **Group pass.** Require at least 99% paired items, unpaired items
   and both-correct pairs separately at every length through 256 on
   the noncommuting law. Report pass/fail for each arm. Length 512
   is a prespecified stress test only. If no noncommuting recurrent
   arm passes, record `screen_miss` after the control checks.
5. **Separation.** The primary contrast is restricted SO4x4 minus Q
   on group both-correct at 256. A directional candidate requires
   the favored arm to pass, the other to fail, both cyclic controls
   to pass and a gain ≥2 percentage points with a strictly positive
   lower 95% paired bootstrap bound in the favored direction. Require
   both full SO4 contrasts to support the same direction under the
   same criteria before calling it a family-level candidate. Apply
   symmetrically if Q wins. Report mixed outcomes explicitly. A shared
   pass is a tie at the gate. Otherwise retain `candidate_only` for
   passing arms without a supported separation. No picking a best
   length, seed or rival after scoring.
6. **Across tasks.** Only concordant family-level candidates on both
   tasks motivate a directional replication. Report a D4-only or
   S3-only effect as task-specific. A single seed per task cannot
   establish superiority, speed, a universal representation limit
   or readiness for C4. No automatic follow-on run.

## Evidence for review

- Save the reviewed source pin, codebooks, stream hashes, environment,
  probe and report digests, initial and final weights, Tiny proxy
  weights, per-step losses and gradient norms, full logits, progress,
  stdout, stderr, exit status and timings as in C3. Seal outside the
  checkout, regenerate inputs offline, recount from logits and compare
  to saved scores. Preserve failed attempts.
- Report every length and arm with denominators, both-correct, item
  accuracy, relation, early vs remaining swaps, ties, margins and NLL.
  At each length use 10,000 paired whole-pair resamples of the same
  indices across arms, +5 generator in ascending length order, and
  percentile 95% intervals. These quantify panel variation conditional
  on fitted models. Report both Tiny endpoints separately.
- In FP64 form T(g) in each lane from the fixed spelling sᵇ followed
  by a copies of r, including an empty identity. Compare all six
  direct token operators to these representatives. For the S3
  identity compare its learned operator against the empty product.
  Record the maximum
  Frobenius residual over all T(g)T(h) − T(gh), the minimum distance
  between distinct concatenated orbit points, and residuals for rⁿ,
  s² and srs versus I, I and T(r)ⁿ⁻¹ respectively. Compare the direct
  learned inverse token 1 separately against T(r)ⁿ⁻¹ and T(r)ᵀ.
  The plane-23 half-turn unit test checks the restricted exponential
  for s and all token representatives. Include per-lane values, the
  commutator on the start state and endpoint changes under insertion
  of ss or rⁿ at the start of the first 64 diagnostic L32 and opened
  final L512 words. These are descriptive checks. A task pass alone
  cannot establish faithful internal multiplication.

## Running and verifying

Use Python 3.12 and the C3 environment. Set `OUT` outside the checkout
and use fresh directories. Save each run's stdout, stderr, exit code
and dispatcher time alongside its directory. Check `pin` against the
reviewed value before setting `PIN`. Use the printed report digest for
each verification. The CPU smoke fixtures force expansion even if the
diagnostic gate misses. They use two main cycles, one warm cycle and
a short calibration. Their reported cost projection describes the
full schedule. The tests separately exercise an actual closed gate
with disposable seeds.

```sh
python -B -m pytest -q tests/test_dihedral.py tests/test_c3.py tests/test_clifford_ref.py tests/test_track_b.py
python -B -m slrn.dihedral_run pin
python -B -m slrn.dihedral_run smoke --task D4 --out "$OUT/smoke-D4" --source-sha256 "$PIN"
python -B -m slrn.dihedral_run smoke --task S3 --out "$OUT/smoke-S3" --source-sha256 "$PIN"
```

On GB10 set `TASK` to `D4` and then `S3` in separate probe invocations.
After each run set `PROBE_SHA` to its printed digest and verify it.

```sh
python -B -m slrn.dihedral_run probe --task "$TASK" --out "$OUT/probe-$TASK" --source-sha256 "$PIN"
python -B -m slrn.dihedral_run verify --out "$OUT/probe-$TASK" --report-sha256 "$PROBE_SHA"
```

Review both costs before either screen. Each screen enforces its own
probe linkage. It embeds the matching probe report, plan, measurements
and scores for offline checks. Preserve the original probe too. Record
the screen digest as `SCREEN_SHA` and verify before interpreting results.

```sh
python -B -m slrn.dihedral_run screen --task "$TASK" --out "$OUT/screen-$TASK" \
  --source-sha256 "$PIN" --probe "$OUT/probe-$TASK" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.dihedral_run verify --out "$OUT/screen-$TASK" --report-sha256 "$SCREEN_SHA"
python -B -m slrn.dihedral_run compare --d4 "$OUT/screen-D4" --d4-sha256 "$D4_SHA" \
  --s3 "$OUT/screen-S3" --s3-sha256 "$S3_SHA"
```

The `compare` command requires both verified screens, in their proper
task slots. It reports a replication direction only when the two
family candidates agree. Verification reconstructs streams and scores
from sealed predictions. It cannot certify hardware timings or replay
the training trajectory.
