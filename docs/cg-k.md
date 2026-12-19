# G-C1 proposal for a one-seed key-binding screen

Does right binding by unit quaternions improve key selectivity over
two complex channels at the same state width? The [CPU reference](../research/clifford/ref.py)
establishes isolated inversion. For any unit distractor key k and
unit query q, multiplying a value by k and then by conjugate(q)
also preserves its norm. Selectivity must therefore come from how
different directions combine, how the gate weights modes, or what
the decoder separates. A stronger read alone could amplify noise.

This is a new CG-K screen under [section 9](plan/09-later-experiments.md).
Do not reopen the pilot, spend its remaining A-T positions or train
before protocol review and a separate verified implementation.

## Fixed arms and information available

Use exactly ten fresh FP32 models. All use the original two-block
A-K backbone, width 256, K=1, context 512. Local windows have width
32 except for the full causal T0. Only the public key addresses a read.
No requested time, target index, load, answer, elapsed time feature or
target-only intervention enters a trained forward.

| Arm | Binding and transition |
| --- | --- |
| C2-0, C2-theta | 16 modes × 8 complex pairs, zero or P1 phase |
| Q4-0, Q4-theta | 16 modes × 4 quaternions, zero or P1 fixed-i phase |
| R4-0 | 16 modes × 4 real four-vectors, one key-dependent reflection and zero phase |
| D0 | Native ungained Hadamard, learned gate, zero phase |
| M0-d, M0 | Native decayed and undamped matrix controls |
| T0, T1 | Native full and local attention controls |

For the first five arms use the projection sizes, initialization,
RMS normalization, tanh, fixed decay, right key and left rotor of C2
in section 9. Use the same initial projection tensors reshaped in
canonical order. Tie the query to the key projection. Divide the
value by 16 once. Normalize each key with fallback e0 at norms below
1e−6. For R4 use H(k)v = v − 2 k (kᵀv) for both binding and unbinding
with the respective unit keys. H is its own inverse. This control
identifies antipodal keys, a limitation to report. Use the same
16-way learned softmax gate with zero lag feature and the same
bias-free rank-32 decoder. No read amplification in training.
Advance on every valid position, reset before the event, hold on
padding, write only on WRITE and expose reads only on QUERY.

Each new state costs 256 FP32 coordinates or 1,024 bytes per block.
Record actual parameters, state and KV bytes, real FLOPs, throughput,
peak memory, fallback counts and gradient norms per arm. Q4 has 192
local key degrees of freedom versus 128 for C2. A win cannot isolate
noncommutativity. D1 and A0 are historical context only. Exclude P2,
retraining at another gain, escalation, SIR and other pilot claims.

## Allocation, data and custody

- Use namespace cg-k-v1, initialization seed 51 and data seed 52.
  Keep pilot data code unchanged. Use the A-K seed-52 stream recipes
  in data/manifests.py, tag outputs separately, and freeze the
  ordered IDs and SHA-256 fingerprints before fitting. Check public
  history bytes as in data/gain_audit.py across phases and against
  earlier A-K streams including calibration, training suffixes and
  interventions through data seed 32. Use a separate audit for 52.
  The 41/42 pilot repeat stays closed.
  Preserve intentional within-history pairings. Stop on unintended
  overlap, missing receipts or changed digests. No replacement data.
- Use the first 7,768 training sequences in the original balanced
  near/far and eight-load order for every arm. Use 1,000 histories
  per validation and screening cell. Keep A-Near, A1, A1-sequence,
  A2-H2-K and A-Boundary with the original scoring, cache, leakage,
  memory-off and padding checks. Lock validation before any screening.
- Preserve the pilot optimizer, 122-update warmup, clipping, loss
  and data order. One update uses 8 × 512 = 4,096 positions.
  Ten arms at 977 updates would already cost 40,017,920. Use exactly
  **971** common fitting updates per arm (39,772,160 total). Reserve
  at most five additional update equivalents per arm across all device
  preflights (204,800). Total maximum **39,976,960** of 40,000,000.
  The remaining 23,040 positions cannot fund an extra common step.
  No 2,442-update option. No spending unused capacity on individual
  arms. Preflight uses separate fixtures and discards all state.
- Before a fit, verify arithmetic, masks, parameter matching, phase
  arrays, test vectors against G-C0, parity, gradients, resume,
  throughput and budget for each arm. Keep a single exclusive guarded
  worker. Pin code tree, config, manifests, checkpoint binding, runtime
  forecast and deadline in the implementation review. Charge interrupted
  or uncertain work conservatively. Stop on a failed check, timeout,
  nonfinite value, missing receipt or budget risk. No automatic reroll.

## Stage at 245 updates

First fit T0 and T1. Save their 245 checkpoints and require each to
reach 90% at update 971 on its N=16 validation task (T0 far, T1 near).
Apply the existing A-K screen control and leakage rules. Hold screening
outputs away from training decisions except for those control checks.
If either fails, report and stop. Train the other eight only to update
245 (1,003,520 positions each). Save optimizer, RNG, data cursor and
state hashes. Do the following before any further fitting.

Use the first 128 validation histories per near and far cell at
N=1, 4 and 16 and score the first query. Keep every row. At each block
record the RMS of the final projected memory read divided by the RMS
of the pre-addition residual. Report median and 10th/90th percentiles,
with a 1e−12 denominator floor and count every floor use. Compare
against M0 on the same histories. Replay 1× and 256× from empty
cache at unchanged weights for each memory model. Multiply both
projected reads once, immediately before addition. Check exact
native versus 1× logits, and finite outputs. Record margins, hits
gained and lost, NLL and near costs. Never choose a training gain.

For the far N=1 subset flag an arm as weak when **both** block median
ratios at unity are below 1% of the respective positive M0 medians.
Zero M0 medians invalidate calibration. Stop the entire screen for
signal failure if all four C2/Q4 arms are weak. Report whether the
fixed amplification rescued any isolated answers, including near
regressions. A rescue does not authorize tuning or continuation after
a stop. Otherwise continue all eight at original unity from their
exact checkpoints to 971. No dropping an arm or validation selection.
The 1% rule is a conservative proposed futility threshold. It cannot
establish solvability. Keep early stops and their spent positions.

## Distinguish isolated loss from interference

At both milestones inspect the above validation subset. For every
CG arm and D0 keep the intact query, gate, local residual and write
projections fixed per block. Reconstruct the target contribution and
the sum of other writes separately at the queried state. Use the
correct decay and phase for each actual distance. Check their sum
against the intact matched vector before gating and after applying
the same gate and linear projection (FP32 absolute 1e−4 plus relative
1e−4). Log target, distractor and intact norms, cosine, per-mode
key alignment, phase, damping, learned gate and wrong-key read.
For the wrong key choose the earliest other write strictly before
the first query. If none exists, mark this control unavailable.
Use the native matrix action for M0 and M0-d and compare before and after projection without inventing
a spectral gate. Stop on reconstruction failure. Keep the replay
that reruns the network with only the target write separate from this
linear identity. Later residuals and logits need not be additive.

At the final checkpoint also score first-query intact and target-only
on A1 at N=4,16. Exchange the requested byte with the first other
write's byte, holding keys, times and request fixed. Record equal
bytes as exact no-op controls and exclude them only from exchange
rates. Count both original and exchanged answers strictly winning
over all other labels on the same history. Report original-only,
edited-only, both and neither, plus near gains and losses at every
load. Use the same interventions across arms. No future writes or
other queries contribute extra votes.

## Locked endpoints

The primary result is Q4-0 minus C2-0 in percentage points on A1 far,
averaging query correctness per history then equally weighting N=4
and 16. Give both cells and the pooled contrast. Use 10,000 paired
bootstrap resamples of histories within each load, seed 51, retaining
all queries and arms together, and percentile 2.5/97.5 limits.
One paired seed gives no estimate of variation across fits.

Report the two within-family theta-minus-zero effects, their difference,
Q4-0 minus R4-0, C2-0 minus D0, Q4-0 minus M0-d and Q4-0 minus M0
as descriptive comparisons. Report every load, lag bin, near change,
N=1 floor, full capacity curve, joint exchanges and failed controls.
No picking a phase, subset or operating point.

Flag a follow-up only with passing controls, a primary estimate at
least +3 points and lower endpoint above zero, positive net joint
exchange changes at both primary loads versus C2-0, and no near
accuracy loss exceeding 2 points at any load versus C2-0. If either
primary arm has N=1 A1 accuracy at or below chance plus one point,
stop at the isolated-write failure. A passing signal below M0 is
still a research result only. All other outcomes stop here. No
one-seed result establishes superiority or authorizes confirmation.
