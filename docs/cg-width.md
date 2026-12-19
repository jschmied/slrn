# CG-K · does width limit answer recovery?

**Keep fitting closed.** The [frozen decoder result](results/cg-decoder-2026-12-19/README.md)
shows width sensitivity in cross-key cosine matching. The network gets
the query key. It never has to match two isolated writes across unknown
keys. A rank-32 map can preserve 256 distinct byte vectors, and a
full-column second factor can change their angles without collapsing
any two hidden vectors. A correct answer requires a byte, at most
eight bits, but also has to survive crosstalk and the vocabulary head.
The number of state coordinates alone gives no minimum decoder rank.

This proposal asks where a simple fixed rule stops recovering answers
from real first-query reads. It changes no model. Freeze the following
before collecting scores. All thresholds are exploratory.

## Frozen comparison first

Repeat the [decoder custody checks](cg-decoder.md) on the original
CPU host in one deterministic thread. Pin the decoder report to
`f1c8f95a69ad9e391e2558bd77d8fa1ea4136d71b6df2bac9c310c30db4745df`
and require its closed decision, all 34 original file hashes and
counts, the prior report chain, ordered IDs and frozen tensor hashes.
Check native and S replay against the saved rows. Use C2-0 and Q4-0
at 245, both blocks, the first query of the same 128 validation
histories per near and far cell at N = 1, 4 and 16. Include M0 as a
descriptive reference with its native matrix match and output map.
No new histories, fit, learned probe, optimizer, holdout or gain search.

1. For the actual query take the intact scanned state and unbind with
   its public key. Preserve every causal write. Form a dictionary of
   all 256 possible isolated writes under that same query key, one
   byte each, aged **192 steps for every history**, even near ones.
   Use native FP32 operations and zero public lag features. Never read
   the history's write values to construct the dictionary. For tied
   zero-phase CG, the pre-gate templates reduce in real arithmetic to
   the damped value vectors divided by 16. Cache this common table
   per arm and block after checking it against explicit bind, age and
   unbind for the 64 decoder keys. Require agreement within 1e−6
   absolute plus 1e−5 relative. M0 uses its own unit-key contraction.
2. Apply the same stage to the actual match and every template.
   Compare the pre-gate match, gated x, V32 (coordinates in the
   learned row space), Ax, BAx and V64 below. Include U32, replacing
   the gate by uniform weights on both sides before V32. This costs
   no extra dimensions. Verify BA against the traced native read
   within 1e−4 absolute plus 1e−4 relative. For M0 compare its
   16-coordinate match and W_out only. Report native and S vocabulary
   predictions separately. A positive scale cancels from cosine.
3. For each of four fixed references, **retain** the trained row
   space. Draw four 256×32 standard normal matrices in order from
   NumPy default_rng(63), shared across arms and blocks. For each G
   use reduced QR on (I − VVᵀ)G with V the 256×32 orthonormal basis
   from the previous review. Append the resulting 32 columns to V.
   Require full rank at the prior relative cutoff 1e−6 and maximum
   absolute Gram error ≤1e−8. Use FP64 for offline bases, extensions
   and cosine. This isolates access to complementary coordinates.
   It does not invent a trained map from them into residual space.
4. Save all 256 scores before joining targets. Only the actual read,
   query key, frozen parameters and constants enter the scorer.
   Neither lag, load, split, target address nor answer may enter it.
   Compute cosines per block and average the two **scores per byte**
   equally before ranking. A hit strictly beats every rival. Rank
   equals one plus the number of rivals at least as good. Save target
   gap to the best rival, rank, hits, paired gains and losses by cell
   and block, plus the combined result. Score each V64 draw separately
   and average accuracies over draws. Never pool votes across draws.
   Keep the same histories together. A tie misses. Treat a zero norm,
   nonfinite value, incomplete cell or verification failure as a stop.
5. Verify invariance to removal of all private labels before scoring,
   and permutation equivariance when template rows are permuted.
   Separately reconstruct the target contribution and sum of other
   writes offline. Check additivity at each linear stage. Show the
   target-only and intact gaps to quantify interference. Do not use
   isolated components for the decision. For N=4 and 16 record the
   first stage where target-only wins and intact misses, in order
   pre-gate, x, V32, A, BA (matrix match then W_out for M0). Count
   each history once per view, including a separate none category.
   This locates the first observed loss under competition. Later
   stages may restore a hit. V64 and U32 are parallel alternatives.
   Report actual causal load
   and lag strata after scoring, along with duplicate target bytes.
   Publish no individual histories. Keep private receipts and hashes.

## Decision for the frozen test

Use only combined intact scores, unrounded percentage points, **in
each arm**. Competition is the equal mean of far/4 and far/16.
An extension qualifies only when all of the following hold.

- Pre-gate matching gets at least 90% on far/1. Gated x beats V32
  by at least 10 points on competition and V32 trails x at both loads.
- Mean V64 beats V32 by at least 5 points on competition and improves
  both loads. At least three of four draws improve competition by
  at least 5 points. Mean V64 beats U32 by at least 5 points there.
- Relative to V32, mean V64 loses at most 2 points at far/1 and at
  each near load. All eight arm-by-draw outcomes remain visible.

| First applicable observation | Next action |
| --- | --- |
| Missing evidence or failed check | Stop and repair verification |
| Both arms qualify | Review the conditional 64 versus 32 pilot below |
| U32 matches or beats mean V64 on competition in both arms | Investigate gate concentration at fixed width |
| In both arms BA recovers ≥90% at far/1 while S vocabulary accuracy is ≤5% there | Trace alignment with the residual stream and head before widening |
| Otherwise | Keep fits closed. Report mixed outcomes and where interference first appears |

A template win establishes recoverability by that rule alone. A loss
can come from the rule or lag mismatch. Neither establishes an
information bound. The vocabulary head was trained with native reads.
Projecting new directions straight into that head would confound
width with an arbitrary choice of output basis.

## Conditional pilot for separate review

Ask whether widening both read factors improves **trained recall at
matched initial amplitude**. Keep the [v2 controls and guards](cg-k-v2.md)
and [fixed-scale recipe](cg-read-path.md), initialization 71, data 72
and one common fresh paired stream, disjoint through v2. Retain all
validation and screening sizes, integrity checks, disposable parity,
exact resume, exclusive stage guards, interruption charges and stop
rules for controls. Use the same loss, optimizer, batch size, warmup
and schedule through update 245 for memory. Fix the new namespace
`cg-width-v1` and review the implementation and receipts separately.

Use native32, S32 and S64 for each of C2-0 and Q4-0, plus native M0,
T0 and T1. Native32 anchors scale effects. **S64 versus S32** is
primary. Do not compare S64 only with native32. Start from the same
seed-71 rank-32 tensors. Keep every nondecoder tensor identical within
family. In each block append 32 rows to A and 32 columns to B using
a separate CPU Torch generator seeded 73, in block order, A then B.
Use independent normal entries with standard deviations 1/√256 and
1/√32 respectively. Divide the entire expanded B by √2 to restore
fan-in scaling. Share the additions across C2 and Q4. This nests the
initial subspaces without moving the backbone RNG stream. Calibrate
S32 and S64 separately against the same initial M0 median RMS by
block on the original synthetic grid, freeze before any fit, and
verify the scaled medians. Leave the key, gate, write and state alone.

| Stage | Positions |
| --- | ---: |
| Nine disposable parity and resume checks × 5 × 4096 | 184,320 |
| Two fresh attention controls × 1,220 × 4096 | 9,994,240 |
| Seven fresh memory fits × 245 × 4096 | 7,024,640 |
| Maximum | 17,203,200 |
| Unused out of 17,709,568 | 506,368 |

At 245 compare first queries on the first 128 fresh validation
histories per cell. Require in **both** families an S64 gain over S32
of ≥5 accuracy points on competition, a positive gain at each competing
load, and ≥0.10 nat lower mean competition NLL. Require S64 far/1
accuracy ≥5% and losses ≤2 points on far/1 and each near cell. Report
all paired counts, margins, M0 gaps, native32 versus S32, measured
read norms, interference and resource costs. Stop at 245 in all cases.
No substitute controls, further width, extra step or reroll.

The wider factors add 2 × 256 × 32 = 16,384 parameters and that many
multiply-accumulates per queried block. Across two blocks this adds
32,768 FP32 weights (128 KiB), with recurrent state unchanged. This
tests a wider architecture at equal training positions, with more
parameters and computation. It cannot establish a pure rank effect
or a capacity result across seeds. Rank 128 would change both costs
further without a frozen comparison here. Neither this proposal nor
a passing result authorizes a fit.

## Running the frozen test

Use the original CPU host and Python environment on a clean reviewed
checkout. Set WORK to the private parent outside the checkout. The
first three paths must contain the complete existing evidence, including
raw rows and checkpoints. Adapt only their directory names. Preserve
the console log and exit status separately. Use a new destination.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m eval.cg_width --root "$WORK/cg-k-v2" \
  --read-path "$WORK/cg-read-path" --decoder-path "$WORK/cg-decoder" \
  --output "$WORK/cg-width"
```

Check exit status zero, the printed report SHA-256, all six file
digests and 768 histories per arm. Keep the output private. Preserve
partial progress on failure. Only the completed report supports a
recommendation. There is no training entry point.

Each arm's JSONL records contain the case order, per-block and combined
ranks, gaps and hits. A first loss of null means none observed or N=1.
Per-stage gains and losses use V32 as the reference for CG and pre for
M0 within the same view and read type. For M0 only native head hits
apply. Far strata split at lag 192. The raw score files together use
132 MiB plus separate JSONL and report storage. Each .f64 file stores
little-endian FP64 scores in C order by history, mode (intact then
target-only), block, stage in report order, and candidate byte 0–255.
Reconstruct combined scores by averaging along the block axis before
ranking. No additional ensemble score is used for the four draws.
