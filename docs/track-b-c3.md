# Track B C3 · Learning ordered products

## Curriculum-assisted screen

This registration on SLRN `6bf531c` follows the three successful
[adaptive address screens](track-b-stage1.md). It tests ordered
computation in transient state without a memory reader.

Keep the original `855606c` base 509900 outcome closed as
`diagnose_positive_control` (report SHA256
`bcdae7c0004ae5f2b7b33f9b4946cb8540652d4c574ad9d8b188beeea974a266`).
All four fits stayed near chance, including C on Z8. The original
final panels were never scored. The previous pin and probe cannot
be used for this screen.

The new curriculum, head and optimizer schedule were chosen after
exploratory CPU work, including long-length checks. Disposable bases
716100, 716200 and 716300 reached 100% through 256 on C-Z8, Q-Z8,
Q-Q8 and both SO4-Q8 fits. With warm lengths (2,3,4,5), Q-Q8 still
succeeded on all three, C-Z8 on only 716200. That control changes the
token count. L1 directly teaches the six generator labels. Keep it for this screen.
The successful run without L1 shows it is optional for these tasks.
Other exploratory runs had misses at 512. These pilots do not count as
replications. Joint changes cannot isolate the cause of an improvement
or prove that phase drift is eliminated. The new scored base was held
out from all exploration.

## Scope of the claim

The [C3 and C4 proposals](plan/09-later-experiments.md) began at
`f91020d`. D1-relative tested unknown-lag read alignment. CG-K v2 stopped
at the binding and readout signal check. Neither tested learned changing
axes with a final-only composition objective. Keep those retrieval
recipes closed. C3 tests whether a learned token-dependent signed left
action can compose across lengths. Q8 aligns with the quaternion
representation by design. A Q8 result alone has no implication for
general reasoning, linguistic ability, novelty or physical spinor/LLG
claims.

## Execution

Use the repository Python 3.12 environment. The probe and screen use a
GB10, deterministic FP32 and separate fresh output directories outside
the checkout. Keep stdout, stderr and the exit code outside each sealed
directory. Use the reviewed pin and the printed digests from the
producing logs. Only the probe should run before cost review.

```sh
python -B -m pytest -q tests/test_c3.py tests/test_clifford_ref.py tests/test_track_b.py
python -B -m slrn.c3_run pin
python -B -m slrn.c3_run smoke --out "$OUT/smoke" --source-sha256 "$PIN"
python -B -m slrn.c3_run probe --out "$OUT/probe" --source-sha256 "$PIN"
python -B -m slrn.c3_run verify --out "$OUT/probe" --report-sha256 "$PROBE_SHA"
```

Review `probe.json` and `scores.json` for timing, memory, numerical
parity, the operation budget and the Tiny check. Record total dispatcher
minutes including interrupted jobs. After review, the only scored command
accepts the verified probe and uses the fixed first seed.

```sh
python -B -m slrn.c3_run screen --out "$OUT/first" --source-sha256 "$PIN" \
  --probe "$OUT/probe" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.c3_run verify --out "$OUT/first" --report-sha256 "$FIRST_SHA"
```

Smoke and probe are diagnostic only. Smoke exercises the entire comparison
on disposable CPU fixtures even when its gate misses. The screen has
no replication, tuning or seed flag. Never substitute smoke for probe.

## Task and oracle

The model receives six opaque IDs and predicts one opaque label out of
eight from the final state. The two laws use separate fits of identical
sequences with the same token permutation and independent label
permutations. Canonical IDs denote +i, −i, +j, −j, +k, −k for Q8 and
+1, −1, +2, −2, +3, −3 for Z8. Start the oracle at identity. Multiply on
the left or add modulo eight respectively. Reading i then j gives −k.
Reversing the pair gives k. Conjugation or identifying q with −q would
lose the sign distinction.

Swap an internal adjacent pair on distinct axes, preserving the prefix,
suffix and all signed counts. The two factors anticommute. The central
minus sign flips every Q8 answer and leaves Z8 unchanged. Each fixed-start
commuting token-only model gives the same exact endpoint on both items.
Thus its paired Q8 item accuracy is at most 50% and both-correct is zero.
An additive input, hidden read, extra counter or attention breaks that
argument. None enters the recurrent core.

The table generator encodes a basis index times two plus sign. For
(−1)^s i^a j^b, a is also the parity of the Z8 label before remapping.
Balance all 32 reachable joint bins. Three axes avoid the fixed quotient
parity of a two-axis generator. Tests check all products and triples,
every word through length eight against an independent bit oracle, long
words with known real actions, gradients and numerical drift. Constructed
operators give no learned evidence.

- Screen base 819300, offsets 0 through 6 for codebook, model, main
  training, diagnostics, final evaluation, bootstrap and short warm-up.
  Smoke and probe use 819100 and 819200. Generate and fingerprint all
  streams before fitting. Reject duplicate words across the main and
  evaluation streams, including edited twins.
- Warm up for 125 cycles in fixed order 1, 2, 3, 4 tokens. Draw
  192 independent words per step with replacement from six uniform
  canonical tokens using a single NumPy default_rng(base + 6) stream,
  uint8 draws of shape (192, length). Repetitions are expected here.
  Use the same opaque codebook and final-label objective throughout.
- Main training uses 150 shuffled cycles of 8, 12, 16, 24 and 32 tokens
  with fresh examples. Each batch contains six pairs per unsigned joint
  bin, 96 pairs total, random item order. No padding, pair IDs, start
  token, intermediate labels or auxiliary loss. Both laws and all arms
  see the same warm-up and main training order.
- Diagnostic panels have 256 pairs and 256 independently sampled
  unpaired words per main length. Final panels have 2,048 pairs
  and 2,048 unpaired words per length, including 64, 128, 256 and 512.
  At each extrapolation length exactly half the swaps lie entirely
  inside the first quarter, with a long identical suffix. Swap positions
  are uniform within the specified range before balance and deduplication.
  The unpaired panel checks transfer beyond the swap generator.
- The final 512 panel is a stress test. Warm-up uses 96,000 word
  presentations and 240,000 positions. Main training adds 144,000 words
  and 2,649,600 positions. Totals per fit are 240,000 presentations and
  2,889,600 positions. Each full evaluation adds 6,463,488 events.

## Learned operators and controls

Each 4D lane starts at (1,0,1,0) divided by sqrt(2 × lane count). Use one
transition per real token and a bias-free readout on the concatenation.
For all four recurrent arms compute
`4.0 * F.linear(h, F.normalize(head.weight, dim=-1))`. The start state
has unit norm and the transitions preserve it up to numerical drift.
The fixed scale bounds logits without adding parameters. Apply this
same readout to serial, reduction and prefix outputs. No state
normalization between events, feedback, decay,
nonlinear cell or attention in the recurrent arms. Initialize around
identity with distinct Gaussian perturbations independent of the laws.
Calibrate RMS displacement to 0.1 over the four basis vectors and all
token/lane operators. Share the same head initialization at equal widths.
A near-zero rotor normalization stops the attempt for review.

| Arm | Transition | Parameters | FP32 state |
| --- | --- | ---: | ---: |
| Q | Four signed unit quaternion left actions | 224 | 64 B |
| C | Two independent unit complex phases per lane, four lanes | 224 | 64 B |
| SO4x3 | Exponential of a full skew 4×4 matrix, three lanes | 204 | 48 B |
| SO4x4 | Same six degrees per token/lane, four lanes | 272 | 64 B |
| Tiny | Two causal Transformer blocks | 224 | 48L B incremental KV |

SO4 is the primary real rival and contains the quaternion family.
SO4x3 is within the parameter budget, 20 scalars below Q. SO4x4 matches
state exactly and costs 48 more scalars. Report both. The proposed
H(u)H(e₀) fixes a plane pointwise, so its square cannot be −I. Drop it
from the comparison. Dense real replay of Q and compact Hamilton products
share weights. They are numerical checks of the same model.

Tiny uses six width-four embeddings, two pre-norm blocks, Q/K width two,
V/output width four, one head, RoPE at one radian per token, a 4→4→4
GELU MLP and a learned RMS gain only on the first norm of each block.
No biases. Last token only, unconstrained linear 4→8. Parameters total 24 + 2×84 + 32.
This external comparator has a growing cache and access to history.
The disposable probe keeps 2,000 AdamW updates at fixed LR 0.003 on 40 Z8 examples,
one per class at each main length, cycling through lengths. Report
all five hit counts. Require 40/40 to call it memorized. Separately
report whether the equal-data fit reaches 95% paired and unpaired Z8
accuracy at all five main lengths if the comparison opens. A failed
calibration or held-out check makes any apparent attention deficit
inconclusive. No general Transformer claim follows.

## Cost calibration

All primary recurrent fits and scores use the same serial dense matvec
path after constructing the six transition tables. Per lane per token,
16 multiplies and 12 additions. Include 32 MAC per lane for the head.
Q, C and SO4x4 cost 64L + 128 useful forward MAC per word. SO4x3 costs
48L + 96. Tiny costs 160L + 6L(L+1) + 32 useful causal MAC, or
160L + 12L² + 32 with the actual dense masked products. At L=32 the
useful comparison is 2,176 vs 11,488 MAC. Report state, cache, working
memory, table setup and inference separately. The MAC formulas exclude
readout normalization and scalar scaling. Timed application includes them.

The probe times serial application, balanced final reduction and full
Hillis–Steele inclusive prefix scan at all nine lengths on 192 words.
Report median synchronized wall seconds after warmup, five repeats,
table construction separately. The tree has L−1 internal nodes. The
prefix scan uses sum(L−2^j) over 2^j < L. Both use ceil(log2 L) levels.
Later factors act on the left. Per lane, per internal node:

| Representation | Multiplies | Adds | Product bytes |
| --- | ---: | ---: | ---: |
| Two complex values | 8 | 4 | 16 |
| One quaternion | 16 | 12 | 16 |
| Dense 4×4 matrix | 64 | 48 | 64 |

These counts describe operator composition. They exclude final
application, head, allocator, table generation, gathers and scratch.
The batched implementation materializes token operators, so the state
column is a streaming bound. Kernel launch overhead and temporary
storage can outweigh arithmetic differences. No speedup is assumed.
The present operator generator is a lookup. Dynamic projections would
need a separate comparison.

The probe warms AdamW and measures one whole update per length with
PyTorch FlopCounterMode over all four warm and five main lengths, then
times updates separately. These nine disposable batches use the cosine
schedule over nine steps, with repeated updates for timing at each step.
The counted subset includes supported contractions in forward and
backward. Coverage of elementwise work, matrix exponential and optimizer
operations is incomplete. For each arm let W and M be the sums of counts
over one warm cycle and one main cycle. Set B = 125 W_Q + 150 M_Q and
k = floor((B − 125 W_Tiny) / M_Tiny). Stop for review unless 0 < k < 150.
Save Tiny after all warm steps and k complete main cycles (step 500 + 5k)
and at the equal-data endpoint on the same trajectory. Report
(125 W_Tiny + k M_Tiny) / B as a compute proxy. Withhold an exact
FLOP-matched claim. The two estimates in seconds are training for
the first four fits and training plus 12 full evaluations for the expanded
case. Add staging, diagnostics, transfers, seals, CPU verification and
queue costs separately. The synthetic timing probe uses disposable
updates and never initializes the screen.

## Stopping rules and evidence

Use deterministic FP32, AdamW with default betas 0.9/0.999,
epsilon 1e−8, no weight decay, clip global gradient norm at one, final
label mean cross-entropy, 1,250 updates per fit. Each fit, including
Tiny, uses its own continuous optimizer trajectory. Set the learning rate
before each update i from 0 to 1249 to
`0.001 + 0.0095 * (1 + cos(pi * i / 1249))`, decreasing from 0.02 to
0.001 without a restart. Trace loss and gradient norm before the step.
Keep initial and final weights plus the prespecified Tiny proxy.
Score ties as misses.

1. Fit Q and C on both laws. Reload all four and score the diagnostic
   panels. Any both-correct Q8 pair from C triggers
   `review_commuting_pair`. Check roundoff with FP64 and canonical
   token counts before interpreting it. If C misses 95% Z8 item
   accuracy on either panel type at any main length, return
   `diagnose_positive_control`. Both stops leave all final panels
   unscored. Any further changes require a new registration.
2. On expansion, train SO4x3, SO4x4 and Tiny on both laws before final
   scoring. Include both real controls even if Q failed. Report item
   accuracy, both-correct, predicted relation, early vs other swaps,
   margins, ties and NLL. Use 10,000 paired whole-pair resamples per
   length for Q8 both-correct differences against each rival. Report
   percentile 95% intervals conditional on the fitted models.
3. Review any C both-correct Q8 result first. Require C on Z8 to reach
   99% paired and unpaired accuracy through length 256. Otherwise the
   mechanism stays unresolved. A noncommuting recurrent arm reaching
   99% paired, unpaired and both-correct on Q8 at every length through
   256 earns `candidate_only`. Otherwise record `screen_miss`.
   Inspect the fit diagnostics on the first 64 diagnostic length-32
   and, when open, final length-512 words. They include norm drift,
   FP64 replay error, commutators on the start state, inverse consistency
   and sensitivity to inserting an inverse pair.
4. Save both starts and endpoints, loss/gradient traces, full logits,
   source and data fingerprints, progress, timings and file seals.
   `verify` requires the printed report digest, regenerates the data
   and recounts arrays offline. It cannot certify GPU timings or replay
   optimization. Retain the probe with the screen. A missing seal,
   interrupted run, nonfinite evidence or parity failure has no verdict.

## Follow-up outside this bundle

Require two further registered paired seeds and a one-lane repeat before
favoring Q. Compare against both SO4 controls. Seek at least +2 points
both-correct at 256 with positive lower bound and consistent direction,
or within one point with at least 20% lower measured end-to-end inference
time at batch 192 and length 256 under the same caching policy. Ties
favor the simpler real implementation.

**Transfer.** On fresh S3 or D4 tasks, compare signed Q, both SO4
controls and an explicit real permutation or dihedral representation.
Use products with proven order-dependent swaps and balanced labels.
Noncentral order-two elements make this a useful counterweight to Q8.
Unit quaternions have only one element of order two. A sandwich action
identifies opposite signs and would be a separately costed arm. Finite
word classification alone need not learn a faithful group action.

**C4.** After composition and lookup qualify independently, couple the
winning operator to a conventional matrix or Delta reader. Apply each
operation to the value axis and keep keys fixed. Test a single write
first, then two and four keys with distinct ordered suffixes. Swap two
operations between writes so only the earlier answer changes. Two
disjoint sign-flipping swaps straddling a target write preserve the global
product while changing that suffix. Compare against real updates and
forced lookup at fixed load. Only then consider K=1,2,4,8 tied transient
updates with fixed memory commits, read-count and compute controls.
