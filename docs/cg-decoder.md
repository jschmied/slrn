# CG-K · frozen decoder review

The [read-path diagnostic](cg-read-path.md) flagged block 0 in both
C2-0 and Q4-0. Scale S passed the secondary criteria. Before considering
any fit, distinguish a poor row space, limited width and a change of
metric. Freeze this exploratory table before running. There is no
training, validation refresh, holdout use, hyperparameter search or
automatic dispatch.

## Measurements

Use the original CPU host and environment, deterministic one-thread
FP32, v2 initialization 61 and the stopped 245 weights. Repeat the
read-path custody and native comparisons. Require the previous report
SHA-256 2d5ca984a237296fdc4f2ba6b8b2d320216977272c89f75d5866fa97db361620,
its eight row hashes, state and checkpoint hashes, original scale
calibration, decision and primary key 0/1 geometry. Replay both primary
arms at 245. Keep both blocks. Use the existing first query of the same
128 validation histories per near and far cell at loads 1, 4 and 16.
Verify native and S against the paired CPU rows. Stop on missing,
nonfinite, mismatched or undefined data. Recheck frozen tensors and
source revision at exit.

For isolated writes use all 256 bytes with matching key and zero public
lag features, as before. Keep keys 0/1 at lag 192 for replication only.
Pair consecutive entries of the first 64 IDs after removing 0 and 1
from numpy.random.default_rng(61).permutation(4095). Use the same 32
pairs everywhere. The primary lag is 192. Lags 16, 128 and 255 are
descriptive. Count strict cross-key cosine wins in both directions
(ties miss), 512 comparisons per pair. Average pairs equally. These are
dependent probes of the same weights.

Let x be the gated read, A = W_read_a, B = W_read_b. Examine x,
Vᵀx for an orthonormal basis V of the row space of A, Ax, BAx and
P x for the thin polar factor P = U_r V_rᵀ of BA. Use FP64 for
factorization, offline projections and cosine comparisons. Retain the
native FP32 chain for replication. Record spectra of A, B and BA.
Require all three ranks to be 32 counting singular values strictly
above 1e−6 times the largest. Report rank failure and stop. Check that
B's left inverse recovers Ax, P preserves row-space inner products and
uniform gating gives the same matched dictionaries across keys
(within 1e−6 absolute plus 1e−5 relative). Uniform gating removes the
only key dependence for this tied isolated write in exact arithmetic.

As fixed references take reduced QR bases of four independent 256×64
standard normal matrices drawn in order from numpy.random.default_rng(62).
Use their first 32 and all 64 columns, shared across all comparisons.
Average the four accuracies at each width. No basis selection. A better
random subspace of equal dimension argues against width as a sufficient
explanation. A wider random reference can suggest width sensitivity.
Neither proves irrecoverable information loss or predicts a trained fit.

## Functional control

At 245 compare S to P0 and P1. Replace BA by P in just the named block
and match its projected vector to that history's S norm. Keep the
other S read unchanged. Use native first-query inputs and causal prefix,
check reconstructed BA reads and replayed identity logits (absolute
and relative tolerances 1e−4), and match norms to 1e−5 relative.
Preserve predictions, NLL, strict margins, gains and losses. Benefit is
S NLL minus edited NLL. Average histories within cells and cells equally.
The block 1 comparison tests specificity. A change of cosine geometry
can hurt a downstream head trained for the original coordinates.

## Decision fixed before measurement

Use unrounded values, per arm, block 0, on the 32 new pairs at lag
192. Broad means x beats BA by ≥10 percentage points on ≥16 pairs.
Use mean accuracy differences in percentage points below. Classify
geometry in order and also retain each component difference.

| First applicable observation | Interpretation |
| --- | --- |
| Loss is not broad | Original alarm does not generalize at this threshold |
| x beats Vᵀ by ≥5 and random 32 beats Vᵀ by ≥5 | Poor chosen subspace |
| x beats Vᵀ by ≥5, x beats random 32 by ≥5 and random 64 beats random 32 by ≥5 | Width sensitivity |
| x beats Vᵀ by <5 and P beats BA by ≥5 | Predominantly metric distortion |
| Otherwise | Unresolved or mixed |

Keep the Vᵀ to A and A to BA increments separate. A full-column B
preserves the hidden vector recoverably even if angles change.
“Functional” requires P0 against S to benefit far/1 and the mean of
far/4 and far/16 by ≥0.05 nat each, improve far/1 mean margin strictly,
beat P1 on mean benefit across all three far cells, and cost ≤0.05 nat
and ≤2 accuracy points on **each** near cell.

| First applicable outcome | Recommendation |
| --- | --- |
| Verification or rank failure | Stop and inspect evidence or rank |
| Both arms predominantly metric and both functional | Review scale plus one matched S+P0 control per primary |
| Neither arm broad and neither functional | Review the original scale-only draft |
| Any other outcome including disagreement | Keep fits closed. Investigate the indicated mechanism on frozen states |

The [seven-arm draft](cg-read-path.md) costs 15,155,200 positions.
Two paired controls add 2 × (5 + 245) × 4096 = 2,048,000 for a maximum
of 17,203,200, leaving 506,368 of 17,709,568. Keep all original control
and stop rules. Before adding P0 specify a stable backward path through
the rank-32 factors and norm matching, verify parity and define the
incremental comparison to S. Neither recommendation permits starting
training. No width change or full factorial fits follow from this test.

## Running the review

Use a clean reviewed checkout on the original v2 host. Set WORK to
a private directory outside the checkout containing the full v2 tree
and the original read-path output. Preserve the client log and exit
status. Use a fresh destination.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m eval.cg_decoder --root "$WORK/cg-k-v2" \
  --read-path "$WORK/cg-read-path" --output "$WORK/cg-decoder"
```

Check exit status zero and compare the printed SHA-256 with report.json.
Verify the 34 file digests and row counts recorded there. Preserve the
private directory on any failure. A partial progress file, exception or
missing report cannot support a decision.

Each of the 32 geometry files covers one arm, milestone, block and lag
with 32 key pairs. The two directions follow the listed key order and
its reverse. Gaps are target cosine minus best rival cosine. The worst
byte has the smallest gap. Collisions count predictions beyond the
first occurrence of each predicted byte, with first-index argmax for
this count only. Each functional file contains 768 first-query rows.
The recommendation uses **only** update 245 block 0 at lag 192 for
geometry and the two 245 functional summaries. All initial-state,
other-block and other-lag classifications are descriptive.
