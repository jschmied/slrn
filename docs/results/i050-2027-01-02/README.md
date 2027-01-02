# I-050 · Action prediction in recovered square coordinates

**Measured · DIAGNOSTIC · 2027-01-02.** A direct bilinear fit in the
two coordinates from [I-049](../i049-2027-01-02/README.md) passed both
full tasks and all 20 last-step restart panels. The frozen hybrid
prediction missed every restart panel even after projecting it into
the same coordinates, anchoring its radius to the observed start
and using the same final reader. Retire this open fixture. Move to AS-2.

[Protocol](../../plan/reset-ranking.md) · [Runner](../../../slrn/reset_coordinates.py)
· [Scores](scores.csv) · [Paired changes](pairs.csv)
· [Coordinate errors](geometry.csv) · [Full evaluation](gates.csv)

## Was the reader adequate?

**Measured.** Each entry counts restart hits within .005 of the true
target in training observation units. A restart uses only the last
action and its true predecessor. Each panel requires 122 of 128 hits.
Rows include shared starts. The fresh control reconstructs the true
target through the chart and reader for scoring only.

| Group | Panels | Plain | Restricted | Projected | Decoded anchor | Observed anchor | Direct | Fresh | Shifted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| squareD | 8 | 665 | 852 | 661 | 859 | 867 | 1,024 | 1,024 | 0 |
| squareC inside | 8 | 577 | 723 | 592 | 775 | 784 | 1,024 | 1,024 | 0 |
| squareC outside | 4 | 5 | 9 | 5 | 27 | 28 | 512 | 512 | 0 |

Plain and restricted reproduce the hybrid polynomial prediction and
its I-049 output scaling. Projected maps the plain prediction into
the chart and reads it back. The two anchors retain that direction
and replace its length with the chart length of the decoded or
observed start. No correction feeds back. Versus projection alone,
the observed anchor rescued 428 rows and lost seven. Versus the
decoded anchor it rescued 19 and lost one.

**Measured.** Before the common reader, every projected hybrid
restart panel had larger p95 unit-direction error than direct.
The two anchors left direction unchanged. Distances below compare
unit vectors in the chart. The .005 gate applies to observations.

| Group | Hybrid direction p95 range | Max direct direction p95 | Max direct restart p95 in observation units |
|---|---:|---:|---:|
| squareD | .00679–.00935 | 1.95e−9 | .00039434 |
| squareC inside | .00701–.01318 | 5.02e−10 | .00029517 |
| squareC outside | .14108–.15881 | 6.49e−10 | .00029447 |

## Free rollouts

**Measured.** Direct hit all 2,560 endpoints through depth 64. Maximum
panel p95 was below .000395 for endpoints, .000343 for initial
reconstruction and 1e−9 for radius and dot errors. Both direct order
checks passed 128/128. Only the discrete AB and BA words distinguish
order. Continuous rotations commute, so their order gate checks both
endpoint predictions. Observed anchoring passed 3/8, 1/8 and 0/4
endpoint panels respectively. No hybrid variant passed either full
task. The privileged positive passed both. Shifting training action
rows cyclically by one yielded zero endpoint hits, including 129
discrete and 138 continuous invalid endpoints scored as misses.
Blank error quantiles in the tables denote insufficient finite coverage.

## Fit boundary and audit

**Measured.** Each law used its own 64 four-step training snippets.
Identification took 256 adjacent observation pairs. The chart, pair
digest, independent half, reversal, frame check and identity and
shifted-pair refusals matched I-049 exactly. Panel hashes, initial
weights, replayed native scores and hybrid reader matched the pinned
records. Both hybrid optimizers exhausted 400 calls. Neither result
establishes optimization convergence.

The direct solve used only products of chart coordinates and public
action components to predict next coordinates. A single degree-five
reader per law used only the 256 predecessors, including for centering
and scaling. Reference states, sensor inverse, true action names and
evaluation targets did not enter these fits. The hybrid projection
also passes through the old hybrid reader before the common reader.

| Law | Action rank | Condition | Training RMS in chart | Reader rank | Reader condition |
|---|---:|---:|---:|---:|---:|
| squareD | 6 | 1.390 | 5.68e−10 | 21 | 91.42 |
| squareC | 4 | 1.887 | 2.82e−10 | 21 | 108.05 |

**Independent audit.** Using the hashed x86 training archive and
I-049 factors, QR solves reproduced both direct and shifted coefficient
arrays within 1e−12. With independently fitted readers and regenerated
open panels, all 5,120 direct restart and endpoint errors agreed within
6.1e−14 absolute. Fresh controls, direct geometry, initial, radius,
dot and order checks agreed. Recounting stored errors reproduced every
method's hits, quantiles and seven paired comparisons per panel and
mode. The full gates were rechecked from their summaries.

**Interpretation.** The estimated coordinates support these laws under
a supplied square feature prior, bilinear model class and public
one-hot or rotated cosine/sine inputs. The hybrid prediction loses
useful direction. The comparison changes coordinates and transition
together and bypasses the hybrid encoder and polynomial prediction.
It cannot assign the loss solely to the transition. This open replay
does not establish general discovery, transfer, AS-4 extraction or
a resolution of RD-J1.

## Provenance

Open seed 891871, runner `9ba6db37eaded77fba0f098ccd23302864f9a8e5`.
One CPU core, 4 GiB, 900 s. Wall 4.919 s, CPU 4.905 s, peak
786,960,384 bytes. No new seed, held data or additional policy training.

| Artifact | SHA-256 |
|---|---|
| coords.json | `dd7693c0d9b8f23ec2edaab9791e666a006f3f89e2441afa6dd7474edc0d7eef` |
| square_metric.json | `8cce2bf95061f46dfe793935870643568b7d2f37ec9a7e48a438bdc63d205110` |
| Training archive | `9efaf1ebdb71a8fb8d8395d34f4f644563823f2788b27589f0c57709169249c1` |
| I-042 | `78cc8b3d37d013470ad17f471036c42ae2c237883be44407b287ac840d07f952` |
| I-045 | `be7d004f959cce51139935d04bd8a3a02d9813f10754d529923a0bd1765886d2` |
