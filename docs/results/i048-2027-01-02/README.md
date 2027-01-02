# I-048 · Calibration metric and local transition errors

**Measured · DIAGNOSTIC · 2027-01-02.** On the open hiddenD fixture,
the hybrid passed the full task using a quadratic metric fitted from
observed calibration pairs and one stored scalar per trajectory. Both
square sensors still failed after refitting the transition. A first-order
decoder expansion already accounts for all 1,305 new hybrid misses.

[Protocol](../../plan/reset-local.md) · [Evaluation gates](gates.csv)
· [Paired changes](pairs.csv) · [Local errors and Gram entries](local.csv)

## HiddenD · Which correction works?

The [metric runner](../../../slrn/reset_metric.py) kept the original
latent trajectory and carried the metric length of the decoded start.
The primary comparison used the frozen hybrid with its native decoder.
Each row reports hits out of 128. A gate needs at least 122.

| Metric | Repeat endpoint | Repeat radius | d64 endpoint | d64 radius | Both orders | Full pass |
|---|---:|---:|---:|---:|---:|---|
| Plain | 117 | 110 | 128 | 85 | 128 | No |
| Euclidean | 128 | 128 | 75 | 70 | 1 | No |
| Inverse second moment | 128 | 128 | 117 | 77 | 17 | No |
| Paired invariant | 128 | 128 | 128 | 128 | 128 | Yes |

All three corrections recovered the repeated endpoint. On this discrete
law every action repeated 16 times returns the start, so this panel
alone weakly tests the metric. The paired invariant also recovered d64
radius and preserved order. Repeat endpoint p95 fell from .023981 to
.008368. The d64 radius p95 fell from .021256 to .001315.

The polynomial hybrid also passed only with the paired invariant.
All eight Adam variants failed. Across both fits and readers, estimated
and [I-047 privileged](../i047-2027-01-02/README.md) corrections matched
on all observation hit counts, with median, p95 and worst errors within
1.4e−15. The auxiliary latent gap depends on scalar normalization and
is excluded from this comparison.

### Frame and data audit

- The original 64 training trajectories matched the I-042 training
  digest. Flattening the four adjacent observation pairs per trajectory
  reproduced the metric receipt's pair digest exactly. An independent
  arm64 reconstruction differed by at most 5e−16 in observations. The
  byte check used the original environment's panel.
- Only the two observation arrays enter metric fitting. The frozen
  transition consumes public actions. The added scalar remains constant
  and scales decoded outputs only. The runner checks latent equality
  on the six depth, repeat and inverse panels. The harness has the
  sensor for rendering, provenance and scoring. No sensor, hidden states,
  validation or evaluation targets enter the fit or correction.
- Singular values of the quadratic difference matrix were 13.50877,
  10.16993 and 4.77e−15. The trace-two matrix had diagonal entries
  1.446895 and .553105 and off-diagonal −.058002. Its minimum eigenvalue
  was .549356 and maximum calibration length discrepancy 9.99e−16.
  A separate trace-constrained least-squares solve reproduced the
  matrix within 5.6e−16. A post-fit check agreed with the normalized
  inverse of the sensor product `(Q Qᵀ)⁻¹` within 1e−12.
- Both halves separately and reversed pairs agreed within 1e−12 in
  the independent solve. The runner's projection discrepancy under a
  basis change was 6.66e−16. Independent checks on two basis changes
  were below 1e−12. Identity and shifted targets gave ranks zero and
  three and were refused.

**Mathematical scope.** Rank two gives one null direction among three
quadratic coefficients. A positive form fixes metric lengths up to a
common scale, which cancels in the ratio. This uses a supplied invariant
family, noiseless pairs and an origin-preserving linear sensor. It adds
a static 2 × 2 FP64 matrix and one FP64 scalar per trajectory. The result
does not establish general discovery, transfer or held performance.

## Squares · Where does the last step go wrong?

The [local runner](../../../slrn/reset_local.py) evaluated the same
final predecessors and polynomial readers as I-047. Each entry below
counts hybrid rows at .005. A new miss passes fresh readout and fails
after the learned step. The final column counts new misses whose
decoded displacement alone exceeds .005.

| Panels | Rows | Fresh hits | Learned hits | Refit hits | New misses | Displacement > .005 |
|---|---:|---:|---:|---:|---:|---:|
| squareD | 1,024 | 1,023 | 665 | 10 | 358 | 328 |
| squareC inside | 1,024 | 1,019 | 577 | 196 | 442 | 418 |
| squareC outside | 512 | 510 | 5 | 0 | 505 | 505 |

Fresh readout passed 20/20 evaluation panels. The sum of fresh error
and the decoder derivative applied to the code error already exceeded
.005 on **1,305/1,305** new misses. None required the nonlinear
remainder to cross the gate. That remainder can still be large outside
the calibration angles, with panel p95 up to .02275 versus below
.000195 inside. The decomposition leaves encoder distortion and
transition mismatch confounded.

Both learned and bilinear refit restarts passed 0/20 panels for each
optimizer. In the hybrid, refitting on calibration codes rescued
3 discrete rows and lost 658. Inside the continuous range it rescued
42 and lost 423. Outside it lost all five hits. Full refit rollouts
failed with hybrid paired order counts of 0/128 discrete and 108/128
continuous. All four refit rollouts failed the full evaluator.

## Reproduction and limits

Commit `16b6487` replayed open seed 891871 using the original
[I-042](../i042-2027-01-02/README.md) and [I-045](../i045-2027-01-02/README.md)
inputs. Source pins, panel and weight digests, optimizer exits, native
scores and polynomial readers matched. The audit checked evaluation
gates and paired summaries for 6,464 local and 9,216 metric comparisons.
The local total includes calibration and validation rows. Starts recur
across comparisons. These counts do not represent independent trials.
No change to [RD-J1](../rd-j1-2027-01-01/README.md).

The paired table compares refit with learned restart, and each metric
intervention with plain endpoints. Gram off-diagonals in the local
table enter the total squared error twice. Each replay used one CPU
core with a 4 GiB limit and 900 s cap. Local wall/CPU was 4.52/4.51 s,
peak 775,249,920 bytes. Metric wall/CPU was 3.04/3.04 s, peak
771,186,688 bytes.

| Artifact | SHA-256 |
|---|---|
| local.json | `414c0f955db41bab70daeb3c8d0ed41dfcf41aa0d0b58c7f95e500379b9144ba` |
| metric.json | `3ff8e0d8296456ce82bebffc155bed36f7ad67b15158273b878bb1dac84037a5` |
| Training panel archive | `1f435791fa5d4b59970a05b434edae1c0b191459d57aaabcb009adbca378f6eb` |
| Training panel digest | `3bb59284a454362e502e9146e3020acf3c36932e6287fca531f517ecf8c4f4d0` |
| Observation pair digest | `1594cb7e44377543305f99448721df555ef6de6f92d87d7e58ef900b83ec1664` |
