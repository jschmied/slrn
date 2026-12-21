# Stage 1 · Does less ridge mixing cost query robustness?

The [interference run](adapter-h2-interference.md) raised recall while
changing the penalty and solve precision together. Compare **1/256 with
1/64 using the same FP64 solve**. Measure how a small change in a query
could move the read. Keep later re-encoding visible even when the
difference between penalties is small.

## Fixed panel

Pin the interference report from `03bdb96` by SHA-256
`7344b5ec5fbfbcbd1ac61ebaf17baca2ceb3dd469b326433a7bed599c9bf8ebb`
and its full parent chain. Rebuild only 64 original calibration and
512 development histories. Freeze isolated addresses, three contextual
value heads, both learned H2 projections, backbone and vocabulary head.
Keep the after-final-norm site and original seeds. No sweep, new fit,
training scores or selection. Test and confirmation remain sealed.

| Parent λ = 1/64 | New λ = 1/256 | Frozen W | Scalar |
| --- | --- | --- | --- |
| LDR | TDR | Direct fit | H2 |
| LRR | TRR | Ridge fit at 1/16 | H2 |
| LDRM | TDRM | Direct fit | Match original DD additive norm |

For each penalty, match the last scalar on original calibration only.
The matched comparison includes this recalibration. The plan retains
the earlier 1/16 replay setting under `ridge`. The two settings scored
against each other are in `comparison`.

Use the same dual Cholesky solve in FP64 for both settings. With C the
isolated keys, U the centered contextual rows and q the query, set

    G = C Cᵀ
    B = (1 + λ) Cᵀ (G + λ I)⁻¹
    S = FP32(B U)
    read = FP32(q S)

Audit each nonzero read independently through the feature-axis FP64
solve. Keep the 1e−5 per-history relative Frobenius limit. Swap whole
states between adjacent donors before taking shuffled reads. Re-encode
wrong assignments. Compare all zero scores with the shared bypass.

## Sensitivity

Archived development keys motivate the single step. From 1/64 to 1/256
the median off-target coefficient L2 falls from .198 to .079, while the
maximum regularized Gram condition rises from 297 to 807. Queries are
within 3e−7 of their target keys. Zero penalty would almost reproduce
the direct control under these addresses. The comparison with P3 explicit
key/value attention remains open.

Record median, 95th percentile and maximum alongside raw arrays. For
each history, compute the regularized condition and the coefficient
operator norm from eigenvalues g of G. The latter is the maximum of
(1 + λ) √g / (g + λ). Compute target weight and off-target L2 per
question. Target slots are used for diagnostics only.

For each original history and value head, take the FP32 state into
FP64 on CPU. Record its Frobenius norm and spectral norm. The spectral
norm is the largest possible absolute read change per unit query change.
For each question report

    relative_gain = ||S||₂ ||q||₂ / max(||q S||₂, 1e−8).

With the state fixed and a non-negligible read, a relative query change
of 1% can produce a relative read change of up to relative_gain percent
in exact arithmetic. This is a worst-direction bound before projection.
It imposes no unit-sphere constraint on the perturbed query and estimates
neither the frequency of such errors nor the probability of a top-ID
flip. The SVD and its inputs never feed the scoring path. Also record
per-history relative Frobenius distance from the original direct read,
with the same denominator floor.

An exploratory CPU calculation using the archived original development
features gave median relative gains 7.31, 7.48, 7.00 at 1/64 and 10.54,
10.89, 10.19 at 1/256 in GADD, GDELTA, COMMON order. These figures
describe archived inputs. GB10 scores remain open.

## Edit and binding checks

For each path keep original, donor shuffle, re-encoded wrong, full edit
and row-only scores. Row only replaces U[e] from edited history and
leaves every other row original. Enforce unchanged earlier rows. Use
the edited answer on both edit conditions. Archive the two read terms
and their raw and projected norms and inner products. Recount the
[registered prediction paths](adapter-h2-interference.md) from original
to row only to full edit separately for earlier and later positions.
Inspect within-cell full minus row effects and the between-penalty
contrasts, including lost hits, gains and changes between misses.

Track full vocabulary and 512-answer list recall, NLL, strict edits,
donor effects, wrong assignment switches and exact binding. Keep fixed
denominators with 1774 earlier, 1810 later, 512 changed edit targets
and 4088 changed assignment targets. Also count lost answers on the
intersection of initially correct questions at both penalties in each
path and space. This subset varies with the predictions. A null paired
interval means at least one resampled denominator was empty. Report
the counts in that case. Use the same 10000 draws of 256 intact adjacent
history pairs, seed 65, 2.5 and 97.5 percentiles. All intervals are
descriptive on previously inspected development data.

## Budget and invocation

One idle GB10 worker, **3–6 minutes estimated**. Plan and cache took
59.5 s in the parent. Allow 72 s for 187 scores at 0.387 s each and
65–200 s for staging, replay checks, sensitivity diagnostics, archive
I/O and recount. Keep the 900 s wall guard. The 45 new list arrays use
360 MiB raw. Keep the 13 hashed artifacts below 600 MiB. Use the pinned
offline environment and a fresh output directory. Retain all parents
and external logs.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.h2_sensitivity --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --site-scale "$RUN2/site-scale" --h2-ridge "$RUN2/h2-ridge" \
  --h2-assignment "$RUN2/h2-assignment" \
  --h2-interference "$RUN2/h2-interference" \
  --out "$RUN2/h2-sensitivity" >"$RUN2/h2-sensitivity.out" 2>"$RUN2/h2-sensitivity.log"
```

## Receipt checks

1. Expect worker and command exit 0, `stop_for_review`, report SHA,
   plan and completed hashes, source and ancestor pins and no interruption.
   Inspect progress and both logs. Require true `diagnostic_only`,
   `baseline_verified` and `frozen`, zero updates and train passes,
   512 calibration questions and 4096 dev questions.
2. The ancestor event follows 70 scores. The baseline event follows
   133 scores, including replay of every parent condition. Expect 1001
   digests there, including byte checks on all 485 arrays across all
   22 interference archives. Then expect 45 new scores and nine zero
   checks for 187 passes and 1055 replay digests in total.
3. Check all file hashes and indices. Use `allow_pickle=False`. One
   geometry file stores T coefficients and both sets of diagnostics.
   Each of three read files contains the five new nonzero reads, split
   and sensitivity arrays. Reuse assignment C, q, original U and the
   interference edit slots, edited and wrong U. Each of nine T cell
   archives contains the index and six arrays per condition.
4. Call `slrn.adapter.h2_sensitivity.metrics.recount(shared, archived, new)`
   for each head with direct-panel dev, the three L archives from
   h2-interference and the three T archives. Compare all cells, seven
   contrasts and common-hit summaries with the receipt. Verify the
   L summaries against the parent. Stop for review.
