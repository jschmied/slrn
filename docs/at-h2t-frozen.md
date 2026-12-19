# H2-T frozen endpoint diagnostic

The [matrix](results/at-h2t-2026-12-19/README.md) reached the distant
retrieval floor even at one write. Can a change in the requested value
reach the state, the projected read and finally the query margin? Does
the endpoint loss supply a gradient to each memory group? These are
descriptive checks of four final checkpoints. They cannot establish
training dynamics, select a model or settle H2-T.

## Fixed inputs and comparisons

Use the original complete matrix directory at `b01c72a`. The loader
pins the raw report hash
`7fc6faaf113e2987052fd216a99fa5d2f71d2fc130688080820781a16aba414e`,
checks the attempt, stream manifest and training receipts, then hashes
each checkpoint before loading the same bytes on CPU. Only the model
state is installed. Require matching family, permutation, seed, binding,
977 updates, cursor 7,816 and 4,001,792 positions per checkpoint.
The diagnostic uses D0-L, D1-L P1 and P2, and M0.

Reconstruct the committed 8,000-history seen sweep only. Check its
ordered hash, all eight load hashes and offset counts. Keep the first
32 in stream order per combination of N in {1, 2, 4} and requested
offset in {128, 160, 192, 224}. Use the same 384 cases across models.
No replacement or redraw. Holdout, spacing and replication stay closed.

- At N=1 increment the requested byte modulo 256.
- At N=2 and N=4 swap that byte with the candidate at the smallest
  other eligible lag. The choice is independent of payload. At N=4
  leave the off-grid write untouched. Keep keys, times and Δ fixed.
- Record any duplicate candidate values and separately flag equal-value
  swaps. Keep those rows as no-op checks and exclude their null
  `pair_shift` from directional summaries. Report denominators.
- M0 receives the same multiset after a swap, and two local attention
  blocks cannot span 128 positions. Its swap logits and all no-op logits
  must match within absolute 1e-4 plus relative 1e-5. N=1 changes the
  multiset and is outside this invariance check.

## Guarded launch after review

Allow **120 seconds estimated, 240 seconds whole-job cap**, including
setup and 15 seconds reserved for cleanup. The matrix GB10 training
rates were about 18,970, 18,958, 18,934 and 32,142 positions/s in the
order above. Charging both passes at those rates gives a planning
proxy of 74.5 seconds for 393,216 forward positions per model. The
estimate includes extra time for stream checks, loading, read analysis
and output. The edited pass skips backward. This is an estimate on
unmeasured diagnostic code.

Use one exclusive visible GB10 with the reviewed clean revision and
pinned Python 3.12 environment. The dispatcher must guard entry using
/proc/uptime, enforce a cgroup deadline for the entire process tree
from external start, and keep the client alive through cleanup. Pass
the smaller of the remaining allocation and job seconds rounded down
after setup. The parent refuses insufficient time and kills an overrun.
Set MATRIX to the read-only original matrix directory and WORK to
private storage outside both the checkout and MATRIX. Use a fresh
output directory.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m slrn.at_h2t_frozen --matrix-root "$MATRIX" \
  --root "$WORK/h2t-frozen" --dispatcher-id "$JOB_ID" \
  --remaining-seconds "$REMAINING"
```

Require exit 0, on-time cleanup, matching dispatcher and commit,
`report.json` with `passed=true`, and four matching JSONL hashes.
Keep attempt, progress, candidate, interruption and guard logs private.
A candidate alone is incomplete. Preserve failures for review.

## Reading the evidence

Each model file has 48 lines, four batches of eight per cell. Every
history starts from empty state twice in deterministic FP32 with TF32
off. The model sees only the four public fields. The original query
cross-entropy, averaged over eight histories, gets one backward pass.
The edited forward runs without autograd. This gives 3,072 forwards
(1,572,864 positions) and 1,536 backward sequences. No optimizer,
gradient clipping, checkpoint writes or updates. Zero training
positions charged. The cumulative total remains 76,439,552.

- `gradients` reports batch gradient L2, weight L2 and their ratio
  (null for zero weight norm). Norm reductions use FP64. Groups cover
  the shared inputs, head and each block's attention with input norm,
  feed-forward with its norm, memory key, value, gate if present and
  individual read projections. Describe the distribution of batch
  norms separately by cell. Averaging norms loses gradient direction.
  Gradients are cleared between batches. Parameter and buffer bytes
  must match before and after each model.
- `original` and `edited` each contain blocks 0 and 1. Compare
  `target_write_rms` to `target_state_rms` at query time. Read stages
  are matched before the gate, after the gate and after projection.
  `*_over_local` divides by the pre-read residual RMS in that block
  with a floor of 1e-8. Gate entropy uses nats, maximum ln(16). M0
  has null entropy and identical pre/post match. Its match has 16
  coordinates versus 256 for the spectral models.
- Unprefixed stages use the full signal. `target_`, `competing_` and
  `remaining_` measure the requested write, the vector sum of other
  candidates and the off-grid sum. The analytic replay powers the
  rounded spectral transition in complex128 and applies it in complex64.
  Vector sums must reconstruct the native state and reads to absolute
  1e-5 plus relative 1e-4. RMS values themselves need not add.
  `read_delta_rms` measures each projected vector change directly.
- A margin is the label logit minus the largest other logit. Both
  label margins start on the original input. Changes subtract that
  baseline from the edited margin. Positive `pair_shift` favors the
  replacement over the old label more after the edit. Compare this
  with the logit change and the M0 swap control before interpreting a
  nonzero read as useful temporal retrieval.
