# I-067 · IG-4S support and approximation audit

**Measured CPU diagnostic.** The higher-degree fit reaches 97.51%
inside the hidden calibration disk and 48.17% immediately outside.
At 128 pairs the lower-degree fit reaches 81.40% inside, close to the
83.29% from a dense reference projection. These results motivate
IG-4F at fixed evidence. Preserve the [I-066](../i066-2027-01-02/README.md)
STOP. [Polynomial analysis](../../plan/ig-polynomial.md).

## Hidden results

One-step entries are percentages within .020 visible Euclidean error.
Each holdout column has 8,192 transitions. Prefix counts require every
step to pass, across 1,024 starts. Seconds are summed CPU acquisition
times for 32 hidden two-operation systems on this host. They exclude
generation, scoring and neural replay. The full audit used 12.72 CPU s,
12.98 wall s and peak RSS 482,934,784 bytes.

| Pairs per operation | Estimator | Train | Inside | Outside | Through 4 | Through 64 | Fit s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Degree 6 | 100.00 | 61.12 | 10.07 | 504 | 202 | .012 |
| 64 | Degree 6 | 94.68 | 78.41 | 16.81 | 745 | 343 | .014 |
| 128 | Degree 6 | 87.63 | 81.40 | 21.94 | 731 | 312 | .016 |
| 128 | Degree 6 packed | 82.14 | 77.38 | 18.52 | 723 | 242 | .021 |
| 128 | Degree 10 | 99.99 | 97.51 | 48.17 | 1,015 | 952 | .064 |
| 128 | Independent coordinates | 17.11 | 15.54 | 1.03 | 11 | 0 | .492 |
| 128 | Pooled coordinates | 10.97 | 10.74 | .70 | 13 | 0 | .324 |
| 1,024 | Dense degree 6 | — | 83.29 | 24.61 | 700 | 350 | .052 |
| 1,024 | Dense degree 10 | — | 99.67 | 64.97 | 1,023 | 992 | .191 |

**Conditioning.** Median unregularized design condition numbers for
degree six at 32/64/128 are approximately 20,642/2,157/1,821. Degree
ten at 128 reaches 2.08 million. Fits use float64 least squares with
the I-066 penalty on rounded support. Dense controls use unregularized
float64 projections on 1,024 extra evaluator-only points per operation.
They estimate approximation error on this domain. They have extra
information and cannot qualify for a gate or certify the optimum.

**Quantization and clipping.** Evaluate both packed and unrounded
coefficients in float64. On identity, both degree-six fits pass every
one-step probe. At every support size, 1,024 unpacked versus 775 packed
trajectories survive through step 64 without any learned recurrence.
On hidden at 128 the corresponding counts are 312 and 242. Component
clips at ±4 input and ±8 output leave all measured prefix counts
unchanged. At 32 the clipped hidden degree-six execution logged 297
input and 299 output excursions. At 128 it logged zero. Raw escapes
beyond 10,000 or nonfinite values are absorbing failures.

**Coordinates.** Both classical fits see the same two public records
and no sensor coefficients. Use four alternating additive couplings
with three bounded tanh features each, two fixed starts and at most
40 L-BFGS iterations per start. Refit the affine operators at each
candidate. The pooled fit shares one chart across operations. The
independent fit uses one per operation. Both fit identity but have high
training error on hidden. This bounded optimizer and family failed
even on support. The result cannot rule out factorisation.

## Scope and reproducibility

The [runner](../../../slrn/ig_scaling.py) verifies the archived supports
against the original open systems and replays all seven frozen checkpoints
at 32/64/128. Shallow scores match. No new training or exposure draw.
Evaluator-only deterministic spiral grids use the latent disk of radius
1.5 and annulus from 1.5 to 1.8, 128 fresh points each per operation.
Long rollouts use 32 starts in the unit disk, both views and a fixed
repeating token sequence 0,1,0. These probe composition error without
a learned stop or branch choice. Results are exploratory on the same
32 systems. Earlier joint gates are unchanged.

Run `python -B docs/results/i067-2027-01-02/verify.py` to verify
[receipt](scaling.json.gz) integrity, code pins and prefix comparisons
and tabulate all settings. For independent CPU replication use
`python -B -m slrn.ig_scaling --out scaling.json` in a fresh path,
one CPU thread, 4 GiB, 600 s limit. Wall and CPU timings vary.
