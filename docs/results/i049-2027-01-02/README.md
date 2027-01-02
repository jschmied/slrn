# I-049 · Square sensor cycles and output scaling

**Measured · DIAGNOSTIC · 2027-01-02.** The estimated metric recovered
calibration radius on both square sensors. Rescaling the frozen hybrid
predictions improved last-step hits from 1,247 to 1,584 out of 2,560.
Even the best nonnegative scalar for each actual target passed **0/20**
restart panels. Cycling the decoder and encoder also failed all 20.

[Protocol](../../plan/reset-square.md) · [Local cycles](cycle.csv)
· [Paired scaling and bounds](scaling.csv) · [Full evaluation gates](gates.csv)

## How much can rescaling recover?

**Measured.** These are hybrid degree-five reader hits at .005 after
one transition from the true last predecessor. Each panel requires
122/128. Columns count rows across panels, including shared starts.

| Evaluation group | Panels | Rows | Plain | Cycle | Restricted metric | Best scalar | Best single panel with scalar |
|---|---:|---:|---:|---:|---:|---:|---:|
| squareD | 8 | 1,024 | 665 | 654 | 852 | 873 | 115 |
| squareC inside | 8 | 1,024 | 577 | 568 | 723 | 741 | 108 |
| squareC outside | 4 | 512 | 5 | 5 | 9 | 9 | 3 |

**Mathematical bound.** For prediction p and target y the closest
point on the output ray is p multiplied by max(0, p·y / ‖p‖²), with
zero output when p is zero. This uses the target only for scoring.
Among 2,560 restarts, at least 937 misses remain for every choice of
nonnegative per-row scalars on those same predictions. The restricted
metric leaves 39 more misses than this bound.

**Measured.** On free rollouts only squareD inverse passed the best
scalar endpoint gate (125/128). It already passed plain (124/128).
At depth 64 the restricted metric recovered every in-range radius hit
in both cells. Endpoint errors remained too large.

| Hybrid d64 | Plain radius | Scaled radius | Plain endpoint | Scaled endpoint | Best scalar endpoint |
|---|---:|---:|---:|---:|---:|
| squareD | 45 | 128 | 95 | 118 | 121 |
| squareC inside | 58 | 128 | 86 | 102 | 102 |
| squareC outside | 0 | 38 | 0 | 0 | 0 |

All 16 in-range panels reached 128/128 radius hits after correction.
Paired order hits rose from 90 to 99 on squareD and 101 to 111 on
squareC. All plain, Euclidean, inverse-second-moment and restricted
full evaluations failed for both readers and both optimizers. The
best scalar passed zero restart panels in all four fit/reader choices.

**Interpretation.** Recovery requires changing the observation direction
or the underlying prediction. A square feature scales quadratically
when its input is scaled. Multiplying the entire observation vector
by one number need not keep its features consistent. These results
leave latent angular error and off-surface decoding unresolved.

## Does a decoder cycle help?

**Measured.** The [cycle runner](../../../slrn/reset_cycle.py)
applied a polynomial decode, then re-encoded the result. Fresh hybrid
targets still passed after this cycle on 20/20 panels. On predicted
codes the cycle rescued 12 rows and lost 32. The ratio of remaining
to original mean squared displacement from the fresh readout was
0.9947 discrete, 1.0246 continuous inside and 1.0005 outside.
The cycle reduced mean squared displacement on only six panels.
Neither the final readout cycle nor feedback at every transition
passed the full evaluator on either law or optimizer. Adam passed
zero fresh-cycle and restart panels.

## Did calibration identify the radius?

**Measured.** The [metric runner](../../../slrn/reset_square_metric.py)
used only 256 adjacent training observation pairs per cell for
identification. The same factor served both optimizers and readers.
It carried one scalar from the decoded start and preserved the
latent paths. The original sensor remained available for scoring.

| Identification check | squareD | squareC |
|---|---:|---:|
| Ambient null directions | 7 | 6 |
| Forms vanishing on observed rows | 5 | 5 |
| Observable invariant directions | 2 | 1 |
| Maximum paired length residual | 9.35e−10 | 8.76e−10 |
| Projection discrepancy under frame change | 2.39e−9 | 1.40e−9 |
| Maximum calibration radius error after scale alignment | 4.21e−10 | 5.27e−10 |

The unrestricted problem did not identify a unique ambient form.
The restricted solve supplied the polynomial degree pattern and a
rank-two positive semidefinite hypothesis. Both cells passed the
independent half, reversal and basis-change controls. Relative matrix
drift stayed below 2.5e−6. Identity and shifted targets were refused.

**Independent audit.** Both original x86 training panel digests matched
[I-042](../i042-2027-01-02/README.md). Their adjacent observation pairs
reproduced both receipt digests. A QR basis check gave raw product rank
31 in both cells and difference ranks 29 and 30. After fitting, the audit
used simulator states solely to check the recovered form. It aligned
each factor with one calibration RMS radius and compared the resulting
matrix with the form from a least-squares observation-to-state map.
Relative discrepancies were 1.07e−6 discrete and 2.63e−7 continuous.
Calibration agreement does not guarantee a unique extension to
off-surface predictions.

## Provenance and scope

The original metric replay on `66aa228` was **INVALID** at the numerical
rank check. It contributed no scores. Both fresh receipts below used
`b442daf` and open 891871 only. GESVD retained the original rank
thresholds. No new seed, held data or additional training.

Source pins, panel and weight digests, optimizer exits, native scores
and polynomial readers matched [I-045](../i045-2027-01-02/README.md)
and [I-047](../i047-2027-01-02/README.md) where applicable. All 52
local comparisons matched [I-048](../i048-2027-01-02/README.md)
on plain restart, fresh readout and code hashes. Checks covered the
displacement energy identity, all evaluation gates, bound ordering,
6,464 paired cycle changes and 65,280 paired scaling changes.
These totals include calibration, validation and repeated rows.
The gate table reports the shared polynomial baseline once per fit
and panel measure.

One CPU core, 4 GiB and 900 s per unit. Cycle wall/CPU 4.61/4.61 s,
peak 774,553,600 bytes. Metric wall/CPU 5.52/5.51 s, peak 787,320,832
bytes.

| Artifact | SHA-256 |
|---|---|
| cycle.json | `6ec9d514a48766121ebc1da8fd8b54e9efd44150cc357c054e7e52d659de3d8e` |
| square_metric.json | `8cce2bf95061f46dfe793935870643568b7d2f37ec9a7e48a438bdc63d205110` |
| Training archive | `9efaf1ebdb71a8fb8d8395d34f4f644563823f2788b27589f0c57709169249c1` |
| squareD pair digest | `1c07d8a16e15d9efad1500df660f2baef9e52a766004493d940f972eda380ffa` |
| squareC pair digest | `78d5aa87afd91ac84d8e2d03114514eab88918502d9cec51022a87fa6702c4ff` |
