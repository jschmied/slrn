# I-047 · Decoder replacement and radial drift

**Measured · DIAGNOSTIC · 2027-01-02.** A better decoder recovered
observations from freshly encoded square-sensor inputs, but one
transition already broke the tolerance. On hiddenD the hybrid passed
the full task with a privileged radius correction under either decoder.
All blind full-task comparisons failed.

[Protocol](../../plan/reset-rollout.md) · [Full evaluation gates](gates.csv)
· [Square comparisons](decoder.csv) · [Radius intervention](radius.csv)
· [Prefixes](prefixes.csv) · [Public actions](actions.csv)

## Square sensors

The [decoder runner](../../../slrn/reset_decode.py) compared native and
degree-five readouts on identical latent paths. For the hybrid fit, the
polynomial decoder cleared initial and re-encoded final reconstruction
on every evaluation panel (8 discrete, 12 continuous). Restarting from
the true last predecessor passed **0/20** panels at .005. Failing a
panel means fewer than 122/128 hits. The following p95 errors are in
calibration observation units. Hits refer to the polynomial free endpoint.

| Hybrid panel | Re-encoded final | Last-step restart | Native free | Polynomial free | Hits / 128 |
|---|---:|---:|---:|---:|---:|
| squareD d1 | .00130 | .00971 | .03181 | .00971 | 86 |
| squareD d64 | .00154 | .00963 | .10463 | .10667 | 95 |
| squareC d1 | .00219 | .01737 | .02755 | .01737 | 64 |
| squareC d64 | .00231 | .01447 | .09300 | .09344 | 86 |
| squareC outside1 | .00229 | .22865 | .23030 | .22865 | 1 |

On d1 the decoder change rescued 85 discrete and 62 continuous rows,
with no losses. On d64 the p95 worsened slightly in both cells even
though individual errors fell on 78 and 89 rows. Only the discrete
inverse panel passed its free endpoint threshold. Neither hybrid nor
Adam achieved a full rescue on either law. The local update or how the
decoder handles its predicted codes already limits accuracy. Long-path
accumulation alone cannot explain the miss.

## Hidden linear frame

The [radius runner](../../../slrn/reset_radius.py) carried one scalar
from the decoded start. It used the **known inverse sensor** to measure
radius and rescaled the decoded output in that frame. No correction
entered the transition. These are native hybrid results.

| Check | Original hits | Corrected hits | Original p95 | Corrected p95 |
|---|---:|---:|---:|---:|
| Repeat radius | 110 | 128 | .017921 | .001508 |
| Repeat endpoint | 117 | 128 | .023981 | .008368 |
| d64 radius | 85 | 128 | .021256 | .001315 |
| d64 endpoint | 128 | 128 | .031706 | .014968 |

The repeated endpoint recovered all 11 misses with no lost hits.
Radius recovery follows from anchoring. Endpoint recovery also requires
adequate direction. On d64, free absolute radial p95 grew from .001315
at the start to .009876 at step 16 and .021256 at step 64. Fresh
decoding at step 64 gave .001353. The signed final mean was −.000096
with 52/128 negative residuals. Opposing errors can hide the tail.

Both corrected hybrid readers passed the full evaluator, including
128/128 paired order checks. Both uncorrected readers failed. Adam
failed all variants. Even supplying true radius at the final readout
gave native Adam only 49/128 repeated endpoint hits and 82/128 at d64.
The privileged intervention demonstrates sufficiency on this hybrid
fixture. It leaves blind estimation of the metric open.

**Next discriminator.** Decompose the local square-sensor update against
the fresh encoding. On hiddenD estimate a positive quadratic invariant
from calibration pairs alone, with the same scalar budget. Neither
result changes [I-037](../rd-j1-2027-01-01/README.md).

## Audit and scope

Commit `393d017`, open 891871 replay only. Both inputs matched
[I-042](../i042-2027-01-02/README.md) and [I-045](../i045-2027-01-02/README.md).
The audit matched panel and parameter hashes, optimizer exits, six
native baselines and polynomial summary statistics. Recomputed gates,
paired counts and error changes covered 21,760 decoder comparisons and
3,072 radius endpoint comparisons. These include repeated observations,
training and validation rows. They are dependent diagnostics.

One CPU core and 4 GiB per unit. Decoder wall/CPU 4.53/4.53 s, peak
777,703,424 bytes. Radius wall/CPU 3.00/2.99 s, peak 787,709,952 bytes.
SHA-256 digests are decode.json, radius.json and their respective runners.

```text
90e87ad0e7b47adbc21487abb72f3551fbf7ab5384251a5e684c7bc52a8ce58d
ff5074840823975d98274e2ffe89563107e9d44708fb950f4027c51b5226618e
72bf30acaae1155a04e8e148161b3c2917b1671766ffefaae890a72470ade33a
9e9e2c0491fce5570c1e5c4d3a9b61023253c251f0300ff85b99a0fb3560c5eb
```
