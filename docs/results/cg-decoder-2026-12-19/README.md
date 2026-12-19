# CG-K · frozen decoder review · 19 December 2026

**Keep fits closed.** Both primary arms met the [fixed definition of
width sensitivity](../../cg-decoder.md). Most of the loss in cross-key
byte matching appeared when the 256-coordinate gated read was projected
onto the decoder's 32-dimensional row space. Correcting the metric
within that space recovered some cosine matches but gained **zero far
answers** in the block 0 replay of either arm.

The decision uses only block 0 at update 245 and lag 192 for geometry,
plus the two functional tests. Neither the scale-only draft nor the
scale-plus-polar control advanced to review. The scope remains
investigation on frozen states. The [proposed follow-up](../../cg-width.md)
asks whether the byte can be recovered given the public query key
when other writes compete.

## Where the matches were lost

Each isolated dictionary contains all 256 bytes. For each of 32 fixed
key pairs, a byte had to beat every rival under the other key by cosine
similarity. Ties missed. Both directions counted equally, giving 512
comparisons per pair. The table shows mean accuracy in percent at lag
192. The final column counts pairs losing at least 10 percentage points
from gated input to decoder output. At least 16 such pairs make the
loss broad.

| Stage | Arm | Block | Gated x | Row space V | Ax | BAx | Polar P | Random 32 | Random 64 | Pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Both | 0 | 100 | 61.72 | 59.23 | 56.88 | 61.72 | 61.64 | 83.76 | 24 |
| Initial | Both | 1 | 100 | 57.18 | 52.32 | 48.73 | 57.18 | 62.29 | 85.97 | 29 |
| 245 | C2-0 | 0 | 100 | 63.42 | 61.27 | 58.25 | 63.42 | 60.10 | 83.13 | 23 |
| 245 | Q4-0 | 0 | 99.99 | 63.23 | 61.09 | 58.39 | 63.23 | 59.88 | 82.60 | 23 |
| 245 | C2-0 | 1 | 100 | 60.89 | 56.65 | 53.23 | 60.89 | 62.03 | 85.73 | 28 |
| 245 | Q4-0 | 1 | 100 | 61.58 | 57.40 | 53.96 | 61.58 | 63.11 | 85.54 | 28 |

V gives orthonormal coordinates in the row space of A = `W_read_a`.
B = `W_read_b` maps the hidden vector back to 256 coordinates.
The thin polar factor P of BA preserves row-space inner products.
All A, B and BA matrices had numerical rank 32 at the relative
1e−6 cutoff. B's left inverse recovered Ax within tolerance. Angles
can change even when the hidden vector is recoverable.

At 245 in block 0, the drop from x to V was 36.58 points for C2-0
and 36.76 for Q4-0. Applying A reduced accuracy by a further
2.15 and 2.14 points. Applying B reduced it by another 3.02 and 2.70.
P recovered 5.17 and 4.84 points over BA.
The loss before these metric changes already exceeded the five-point
cutoff for the predominantly metric explanation.

The four shared random bases averaged 3.32 and 3.35 points **below**
V at width 32. The poor-subspace rule required an advantage of at
least five. Both V and random 32 trailed x by more than five points,
and widening the random reference to 64 gained 23.03 and 22.72
points. This supports width sensitivity for this cosine test. It
does not establish irreversible information loss or predict what
a wider trained decoder would do.

### Block 1 and initialization

The [earlier key 0/1 result](../cg-read-path-2026-12-19/README.md)
replicated, including perfect block 1 projected matching. Across the
32 new pairs, block 1 lost **more** than block 0 in both arms. The
original pair gave an incomplete picture of where separation failed.

At initialization the block 0 loss was already broad. In block 1
at lag 192, random 32 beat V by 5.11 points. Both the subspace and
width flags fired, with poor chosen subspace taking priority. By 245
that advantage was only 1.15 and 1.53 points. Both blocks in both arms
then met the width rule at all four lags. Initialization, block 1 and
lags 16, 128 and 255 are descriptive.

## Did better cosine matching help the frozen model?

At 245, S applied the original initialization-calibrated scales of
about 90.08× and 86.01× to blocks 0 and 1. P0 and P1 replaced BA by
P in just the named block, matching that history's scaled read norm
and keeping the other S read. Each entry gives **hits / mean NLL in
nats** over 384 first queries, equally weighting loads 1, 4 and 16.

| Arm | Distance | Native | S | P0 | P1 |
| --- | --- | ---: | ---: | ---: | ---: |
| C2-0 | Far | 2 / 5.68046 | 2 / 5.57402 | 2 / 5.57774 | 3 / 5.57632 |
| Q4-0 | Far | 2 / 5.68050 | 5 / 5.58093 | 5 / 5.58116 | 5 / 5.58590 |
| C2-0 | Near | 195 / 3.80676 | 205 / 3.80670 | 202 / 3.81350 | 203 / 3.81007 |
| Q4-0 | Near | 195 / 3.80689 | 207 / 3.80728 | 207 / 3.81301 | 207 / 3.81200 |

Benefit is S NLL minus edited NLL. P0 had to gain at least 0.05 nat
on both far comparisons, increase the isolated margin and beat P1
on mean far benefit. Neither arm passed.

| Arm | P0 far N=1 | P0 far N=4,16 mean | N=1 margin change | P0 far mean | P1 far mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-0 | −0.00221 | −0.00447 | −0.00285 | −0.00372 | −0.00230 |
| Q4-0 | −0.00185 | +0.00058 | −0.00198 | −0.00023 | −0.00497 |

Only Q4-0 beat P1 on mean far benefit, and both of its edits increased
mean far NLL. P0 left every far hit and miss unchanged. P1 gained one C2-0 hit
at far N=16. Both arms stayed within the 0.05-nat near cost limit at
each load. At near N=16, P0 reduced C2-0 from 54 to 51 hits in 128
histories, a 2.34-point loss beyond the two-point limit. Q4-0 passed
each near check. Changing the read direction at fixed norm leaves the downstream
model trained on the original coordinates. The isolated dictionary
test alone cannot establish a recall improvement.

## Evidence and limits

The [review](../../../eval/cg_decoder.py) used deterministic one-thread
CPU execution, FP32 native replay and FP64 offline geometry. It used
v2 initialization 61 and the stopped weights, with **zero training
positions**. Functional comparisons reused the first 128 seed-62
validation histories in each of six previously observed cells.
The 32 pairs exclude keys 0 and 1 and use the same weights and four
random bases throughout. They are dependent probes of one seed pair.
No holdout was used.

- [Geometry](geometry.csv) gives fractions, percentage-point differences,
  broad-pair counts, component flags and ordered classifications.
- [Spectra](spectra.json) contains every singular value, numerical rank
  and maximum Gram and inverse error for both blocks and milestones.
- [Functional scores](functional.csv) gives all cell and pooled results,
  margins against the best other byte, paired gains and losses and
  accuracy changes in points. Comparisons use S as the reference.
- [Summary](summary.json) records the decision, functional flags, scales
  in block order and the 34 reported file digests and row counts.

| Commitment | Revision or SHA-256 |
| --- | --- |
| Decoder revision | `30f05dd1f90cc452fc1c9aef98ec8bb525dab82a` |
| Decoder report | `f1c8f95a69ad9e391e2558bd77d8fa1ea4136d71b6df2bac9c310c30db4745df` |
| Read-path report | `2d5ca984a237296fdc4f2ba6b8b2d320216977272c89f75d5866fa97db361620` |
| V2 signal report | `2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051` |

Local checks verified the decoder report digest, compared the exports
with its aggregates, matched native and S summaries to the earlier
results and reproduced the decision. The 32 geometry files each
report 32 pairs and the two functional files each report 768 histories.
Raw rows and checkpoint binaries remain on the execution host and
were not independently rehashed here.
