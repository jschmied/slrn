# RD-J1 Stage B CPU protocol

**Implementation lock.** Apply [RD-J1](rd-j1.md) and [Stage A](rd-j1a.md).
This is a paired development comparison. No teacher, new simulator draw,
confirmation panel, GPU or model change is included.

## Execution

Use the same host, numerical environment and unchanged Stage A runner as
3800c14. Keep an existing private directory in `DIR`, the exposure ledger in
`LEDGER` and the unmodified formal Stage A receipt path in `A`. Each output
name must be new. Run from the repository root on an otherwise idle CPU.

```sh
python -m slrn.rdj1b --smoke --out "$DIR/b-smoke.json"
```

Smoke uses 891823 for both the simulator and learner. It exercises every
grid position and both labelings with **two optimizer updates per training
phase**. It checks wiring and serialization. It cannot certify full training
time or quality. After SMOKE, the reservation holder runs once.

```sh
python -m slrn.rdj1b --smoke-report "$DIR/b-smoke.json" \
  --stage-a-report "$A" --exposure-log "$LEDGER" --out "$DIR/b.json"
```

The runner checks the I-037 CONTINUE_REVIEW receipt against its recorded
hash prefixes, replays the original 891846 inputs and requires the same
split digest before claiming 891847 for learner randomness only. It never
opens the Stage A private file during fitting or assessment. No replacement
panel or seed. Preserve failures, both receipts and their `.sealed` siblings,
which are private plaintext. FROZEN means assessment has closed, including
any failed trials. It implies no scientific result. INCOMPLETE blocks closure.

After FROZEN, close the comparison on that host. Only this command reads
the Stage A sidecar. Retain the first timing result.

```sh
python -m slrn.rdj1b --close "$DIR/b.json" --stage-a-report "$A" \
  --out "$DIR/comparison.json"
```

Closure verifies both file hashes and the pre-assessment program freeze.
A smoke closure requires the matching **smoke** A and B pair and always
returns SMOKE_COMPARISON. Do not mix smoke and formal receipts.

## Frozen grid

Use the parent learning rates, AdamW settings, snippet size and four paired
indices in the order (option 1, low LR), (1, high), (2, low), (2, high).
The learning stream uses entropy [seed,732,budget,width,index]. Model, batch,
head and head-batch streams use offsets 0 through 3. Pair initialization,
sampling and relabeling across E1 and E2. Never supply the simulator seed
or cell identity to a fit. Standardize as in Stage A.

Each cell has 15 joint fits and 11 representations crossed with four
deployable heads per index. This gives 1,888 trial slots over eight cells.
The 11 maps are raw 8, PCA and random orthonormal 2/4, and E1 and E2 at
2/4/8. Fit linear readouts for compressed static maps. Keep joint E1/E2
scores alongside the four refits. Charge shared preprocessing and training
to each standalone method. Before data generation match the following
trainable counts within 5% of the E1/E2 target at the output width.

| Model | Width | Hidden units for the two options |
|---|---|---|
| E1/E2, tanh maps | 2, 4, 8 | 24 for all, targeting 2508, 2704, 3096 parameters |
| Direct residual MLP | 8 | 46, 46 |
| GRU | 8 per layer | 82, 56 in input and output maps |
| Causal attention | 8 | 154, 154 in feed-forward block |
| Koopman and SINDy | 2, 4 | 30 for both maps |
| HAE | 2, 4 | 28 at 2 and 27 at 4, action MLP hidden widths 12 |

Train direct and joint controls for 2,000 updates with mean four-step rollout
MSE. Direct options follow the parent. GRU carries all layers. Only the final
action token attends to the state and itself, with one or two heads and
no cache. The joint AEs add reconstruction and consistency MSE. Koopman uses
linear or quadratic action features in an augmented residual operator. HAE
uses an augmented affine residual or exponential generator with zero last
row. SINDy adds mean absolute quadratic coefficient penalty and refits by
thresholded ridge at its penalty value.

Train E1/E2 for 1,000 updates with a shared two-hidden-layer residual
architecture. E1 combines reconstruction with weighted one-step prediction.
E2 sums reconstruction, d1, d4, all-step latent consistency and weighted mean
squared shortfall of latent standard deviation below one. Generic heads
use 24 units per hidden layer, tanh then SiLU options. Refit for 1,000
updates on detached four-step latent targets. No encoder receives refit
gradients. Evaluate only the deployed state and action recurrence.

- Affine uses full then half-rank SVD of the cubic action-to-operator map,
  each at ridge 1e−6 and 1e−3. Include a free translation.
- Sparse uses complete degree 2 then 3 with both parent relative cutoffs per
  output, ridge 1e−6 and at most ten support-restricted refits. Store a bit
  mask and nonzero coefficients.
- Grammar uses the Stage A search. At smaller widths fill short proposal
  lists with products of shifted inputs and variables, shifts 1/32 to 32/32
  in index order. Store selected indices and weights.
- Probe both typed I-035h operator layouts. Its external two-state interpreter
  requires FP64 and the frozen model lacks an FP32 affine cartridge interface.
  Report widths 4 and 8 unsupported. No fifth eligible arm or SLRN claim.

## Assessment and accounting

Use the Stage A evaluator and checks. Freeze every choice and relabel refit
before blind scoring. One validation scalar per trial, minimize worst cell,
then summed fit time then bytes. Infinite dev errors rank last, retaining
the tie-break among complete programs even for all misses. Refit each own
winner and the same-map compiler-index transfers under the paired action
relabeling. Also report E1 at E2's primary index. Carry 2–16 FP32 scalars.
Count the length-prefixed schema, normalization, maps, head and support
in the 16 KiB limit. Oversized fits stay logged and ineligible without
threshold changes. Reload and replay four calibration steps. On fresh d64
apply a negated cyclic permutation only to the initial code as a negative
control and conjugate all interfaces as a positive control (absolute 1e−5
on finite outputs with equal validity). Keep all invalid paths in the gates.

Use one CPU thread, 4 GiB peak RSS check and six-hour CPU and wall timers
for the training and assessment run. Log closure overhead separately. Enforce
10 s per standalone trial including its check. Record updates at 1/5/10 s
per training phase and the complete trial deadlines met, without additional
validation queries. Native calls may return after a deadline. Record such
trials as timeouts. Charge the four attempts including failures plus the
applicable relabel fit. Report batch 1/128 encode, transition and decode counts
and median of five alternating end-to-end d64 timings for each winner.
Project total cost at 1/4/16/64/256 queries. All Stage A trials completed
inside 5 s as required by its prerequisite.

Use E2.2.sparse at 1,024 only. Compare against E1.2.sparse at its own best
index, the same E2 map with a generic refit at the compiler index, and the
best by dev across Stage A, direct and joint controls and E0 heads. Record
both labeling results for each world and law. Apply the parent's gates with
cost at 64 queries, both carried and deployment byte checks, coverage per
panel, d64 fresh gain and generic noninferiority on each free-path panel.
Missing or nonfinite comparison errors cannot establish gains. A timeout,
numerical failure or missing required method blocks a superiority result.
Report representation, external, compilation and runtime tests separately.
DEVELOPMENT_SIGNAL would still require independent confirmation. Otherwise
report INCONCLUSIVE for inadequate comparisons, UNRESOLVED if no contender
clears all gates, or NO_ADVANTAGE for a missed contrast with a competent
contender. No transfer or authorization follows.
