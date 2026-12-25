# Priority A · Can Coherence Capital improve operator discovery?

On these three finite groups, use orthogonal Procrustes for observed vectors and a successor table for complete anonymous IDs. Coherence Capital (CC) offered no reliable advantage over these controls. Exact inliers made a robust linear fit particularly effective. Fitting a trained model's own traces recovered its existing errors.

This CPU screen adds files to SLRN 5bd0b5a5ff5531bd3380b134f0f646f4bd07a366. Use the priority-a bundle tip for the exact revision. Measurements used Python 3.12.8, NumPy 2.5.5 and Torch 2.15.0 on one CPU thread. The accompanying priority-a-results.tar.gz has SHA-256 7f8d296f27c36dc433df1e6a54befefa80f1fd15d40bfd8518583853879eccf2.

## Stage 1

Hypothesis A1 predicts that CC discovers operators that generalize better under partial coverage or corrupted successors than the strongest linear fit on identical triples, after charging for discovery. A tie or loss there gives no support. Clean full-rank correspondences allow exact Procrustes recovery. That is a sanity check.

Each entry is the percent of adjacent order-swap pairs with **both** endpoints correct, averaged over three independent seeds (915100, 915200, 915300), seven lengths and three filler rates. Each panel contributes 120 pairs. Ties within 1e-8 miss. A displayed 100 for clean polar with continuation would mask one miss, so it is shown with extra precision.

| Input and method | D4 | S3 | S5 |
|---|---:|---:|---:|
| Exact action | 100 | 100 | 100 |
| Clean vectors, polar / ridge + polar / joint spectral / CC | 100 | 100 | 100 |
| Half vectors, polar / ridge + polar / joint spectral | 100 | 100 | 100 |
| Half vectors, CC | 75.58 | 100 | 100 |
| Wrong successors, polar | 3.12 | 2.01 | 5.61 |
| Wrong successors, CC | 2.04 | 2.41 | 2.06 |
| Wrong successors, robust polar (post hoc) | 100 | 100 | 100 |
| Wrong successors, polar + endpoint continuation | 100 | 67.22 | 33.52 |
| Wrong successors, CC + endpoint continuation | 100 | 66.51 | 35.38 |
| Clean vectors, CC or polar + endpoint continuation | 99.987 | 99.19 | 40.52 |
| Clean IDs, normalized adjacency eigenvectors + polar | 6.9 | 1.7 | 0 |
| Clean IDs, SVD + polar | 0 | 4.0 | 0 |
| Clean IDs, CC + polar | 49.51 | 66.67 | 0 |
| Clean IDs, successor lookup | 100 | 100 | 100 |
| Endpoint only, commuting, 252 updates | 0 | 0 | 0 |
| Endpoint only, random O(d), 252 updates | 47.41 | 37.71 | 0.45 |
| Endpoint only, SO4×3, 252 updates | 0.16 | 0.26 | 0 |
| Endpoint only, SO4×3, full #124 schedule (post hoc) | 100 | 100 | — |

Clean polar differed from the true maps by at most 4.78e-15 across these nine cells. The half-coverage D4 CC failure was seed-specific (100, 100, 26.75%). Its one-step nearest-state score was 100% even on the failed seed. A small error can accumulate through composition. Clean ID CC on S3 gave 100, 100, 0%. Frozen ID methods on incomplete or corrupted graphs all stayed below 3% mean strict per group. These are three draws, with no claim of statistical significance.

With corrupted S5 vectors the small mean CC continuation lead over plain polar was driven mostly by one seed (per-seed CC minus polar in percentage points was +0.67, +5.91, −0.99). Robust polar already solved every panel without endpoint training. Continuing a clean fit also damaged S5 length generalization. Clean polar continuation scored 24.33/35.63/61.59% at 0/50/90% filler and 6.94% across fillers at length 2048. Repeat/inverse strict scores were 39.12/39.00%. Frozen clean polar, robust polar and the full D4/S3 reference were perfect on every applicable stratum.

### What the fits see

* Use #124 dihedral letters and M7 adjacent swaps. Randomize tokens, state IDs, class labels and the orthogonal chart independently within each seed. The generator and oracle know the true action. A known identity bypass applies to all arms. The vector track gets privileged before/after states on an asymmetric orbit in 4, 3 or 5 dimensions and the starting vector. The ID track gets corresponding anonymous IDs and the start ID. Both know the width. The discovery routines receive no true operator, group table, class, parity or relabeling key.
* Observe one successor for every active token and source (48/30/480 triples), half sampled without replacement, or full coverage with 2/8, 2/6 or 30/120 successors per token replaced by uniform wrong states. These conditions share the same generator. Robust polar enumerates d-row subsets up to 128, otherwise draws 128 random subsets per token. Refit on the largest consensus at residual below 1e-7. The recovered counts were 6, 4 and 90 for every token. This descriptive control assumes exact inliers. It says little about continuous measurement noise.
* Polar uses the orthogonal factor of YᵀX, completing missing directions toward identity. Ridge uses 0.1 times sample count divided by dimension before polar projection. The gradient control learns unconstrained maps for 80 squared-error steps before projection. For CC use the p=1 objective from [Paper 5](https://github.com/project-89/platonic-manifolds/blob/f9992cb00b1ab94b81915a81be7fa46c788b536b/papers/05_geometric_extraction_gauge_capital/MANUSCRIPT.md), maximizing ⟨KZ,Z⟩ n² / ‖ZᵀZ‖²_F on unit rows by up to 80 projected steps with backtracking. Independent implementation. No Project 89 code was executed.
* ID embeddings use symmetric degree-normalized adjacency pooled over tokens, plus 0.5I for CC and eigendecomposition. The SVD uses unshifted adjacency with square-root singular weighting. Fit each token by polar on embedded pairs. Lookup defaults to self for unseen transitions. For vectors our adaptation uses K = d(XXᵀ+YYᵀ)/(2m) + 0.5I per token on m pairs, then polar(YᵀZ) polar(ZᵀX). Joint spectral uses the same kernel. These tests cover this particular construction.
* The short matched endpoint curriculum uses 36 cycles of 1/2/4/8 and 36 of 12/16/24, 120 words per step, 289,440 labeled tokens. Continuations and random O(d) fits update by exponentiated skew matrices, fixing the initial determinant component. Random O(d) has an independent start and random signs. Commuting and SO4 controls use six planes and three 4D lanes respectively. The full D4/S3 reference restores the original #124 training sampler, optimizer and 1,250 steps on new CPU seeds, then translates trained token slots and bypasses filler. It also changes the training distribution, so the gap cannot be attributed to step count alone.
* Discard training heads in Stage 1. Fit a normalized centroid per class on a separate short calibration draw of eight labeled length-16 words per class (1,024/768/15,360 tokens). Short training and calibration words can recur. The test words are held out at raw sequence level. Active subsequences after dropping filler can recur, especially at length 32 and 90% filler. The full reference checks raw length-32 overlap after token translation.
* Test lengths double from 32 to 2048. Insert round(length × filler rate) identities, then skip them for evaluation. Both members differ only by a noncommuting adjacent swap. One third each have ordinary, repeated or inverse active context, except the three-active-token panel uses ordinary context only. S5 generators are involutions, so repeat and inverse coincide in distribution. Fixed active length constrains S5 parity. These panels do not guarantee uniform endpoint frequencies. No independent new gate was applied.

## Stage 2 · Frozen M7b traces

Hypothesis A2 predicts that replacing operators inferred from unlabeled model states improves held-out strict pairs or rescues weak seeds. **No strict count changed in any of 48 checkpoint-length panels** for either fit. Each changed one individual prediction out of 184,320, adding one correct O5 endpoint. The largest absolute table change was 5.97e-7 or less. Mean strict at lengths 12 and 512 was 39.25% and 1.08% for HH4, 53.94% and 10.47% for O5, before and after replacement.

Use the 1,250-update generator checkpoints from M7b 117ef80a7f3ca9876cbc3706b4bb564550001879, seeds 871300/400/500. Check the original report, checkpoint hashes and data fingerprints. Record 64 uniform unlabeled length-16 streams per model. Keep the first 64 observations per active token, normalize each lane, fit polar or our CC adaptation within the known block structure and replace the table. Preserve the FP32 start and shared head. Score the same balanced M7 generator panels at 12/16/24/32/64/128/256/512 with original argmax scoring, 1,920 pairs each. This tests copying the model on clean self-generated traces. It supplies no independent correction signal and does not test retraining or hidden block discovery.

## Resource accounting

The report JSONs record per-seed timings, per-panel counts, state and model bytes and work estimates. Use the summary command for individual accuracy, strict, final length and timings for every arm. Values below are medians across the three seeds per group. Timings exclude data generation and are descriptive single runs.

| D4 / S3 / S5 | D4 | S3 | S5 |
|---|---:|---:|---:|
| Clean polar fit ms | 0.130 | 0.121 | 0.108 |
| Clean vector CC fit ms | 10.10 | 8.15 | 10.93 |
| Robust polar fit ms | 9.62 | 2.16 | 13.56 |
| Polar dense discovery FLOPs | 1,536 | 540 | 24,000 |
| Vector CC dense discovery estimate | 1,505,280 | 528,876 | 131,520,000 |
| Vector state / cached model bytes | 32 / 1,184 | 24 / 600 | 40 / 5,840 |
| Vector FLOPs per active token / final read | 32 / 64 | 18 / 36 | 50 / 1,200 |
| Tuned O(d) parameters / train MFLOPs | 68 / 32.6 | 33 / 18.4 | 640 / 150.8 |
| Full SO4×3 parameters / train MFLOPs | 204 / 947.4 | 180 / 912.8 | — |
| Full SO4×3 training ms | 997 | 991 | — |

Count multiply-add as two FLOPs. Train estimates include forward and backward dense recurrence and head work. Discovery estimates include approximate line-search work. Factorizations are separately priced in cubic units, omitting constants and extra nullspace work. Scalar operations, normalization, optimizer, table construction and memory traffic are outside dense counts. Charge calibration replay at the same per-token rate plus centroid accumulation. Evaluation uses cached three-token products for speed, so mathematical per-step counts describe serial use. Timings include evaluation setup. Main fits use FP32 gradient training, FP64 saved tables, starts, centroid heads and evaluation. Parameter counts are gradient-trained scalars, including the disposable training head. Zero gradient parameters still require fitted storage. The ID lookup uses an 8-byte index and 968/584/120,008 model bytes including a dense one-hot centroid head, which could be compressed. Its transition is an indexed read.

For HH4/O5 the original training used 1,512/1,524 parameters, 3,612,000 tokens and 3.603/3.730 billion dense FLOPs. Inference uses 48 state bytes, 6,768/6,888 cached bytes including start and shared head, 96/108 FLOPs per step and 2,880 per read. Charge another 1,024 steps for capture (0.48/0.67 ms), then 0.38/0.39 ms for polar or 36.65/34.99 ms for CC. Replacement adds zero trained parameters. Original training wall time is in trace.json under base_train_s.

## Replay

From the bundle checkout, with dependencies installed and the verified archive unpacked in an external directory R, run the following. Replay checks stored endpoint counts and centroids, regenerates M7b trace fits and comparisons, and does not refit Stage 1 or verify wall times.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python -m pytest -q -p no:cacheprovider tests/test_priority_a*.py tests/test_m7.py
python -m slrn.priority_a_summary "$R" --replay
```

For fresh measurements choose an empty external directory NEW. Keep the existing results and use the six supplied M7b checkpoints and report as inputs.

```sh
mkdir -p "$NEW/results"
for i in 1 2 3; do
  for law in D4 S3 S5; do
    python -m slrn.priority_a_run "$law" "$NEW/results/$law-$i" --rep "$i" >> "$NEW/results.log"
  done
done
python -m slrn.priority_a_extra "$NEW/extra"
cp -R "$R/m7b" "$NEW/m7b"
python -m slrn.priority_a_trace "$NEW/m7b" "$NEW/trace"
python -m slrn.priority_a_summary "$NEW" --replay
```

The measured screen ran the same nine run calls sequentially in one Python process. Fresh processes can change startup costs. The raw log also includes per-cell elapsed seconds.
