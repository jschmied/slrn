# Track B · D4 and S3 directional replication

Draft for review on SLRN `976f5e42eb584df867da5ab23861b6700a2d9726`.
No run is authorized by this draft. Freeze separately from the original
[transfer registration](track-b-d4-s3.md), which governs each cell.

## Prediction and scope

SO4x4r will beat Q on group both-correct at length 256 under the original
separation rule in **both new seeds on each task**. D4 is primary. S3
checks transfer. The discovery runs 831300 and 832300 selected the
direction and contribute zero replication votes. Keep their results
and the earlier Q8 experiments closed.

| Block | D4 base | S3 base |
| --- | ---: | ---: |
| R1 | 831400 | 832400 |
| R2 | 831500 | 832500 |

Use this row order, D4 then S3. Regenerate opaque codebooks at base,
initialization at +1, main batches +2, diagnostics +3, final panels +4,
whole-pair bootstrap +5 and warm-up +6. Share inputs and matched starts
within each cell exactly as before. No weight transfer, selection,
replacement, reroll or pooling. Independent samplers may share words
across seeds. Keep the original within-cell duplicate checks.

## Implementation boundary

The released runner hardcodes offset 300 for screens and reconstructs
that protocol during verification. Its CLI cannot run this table as is.
Keep the original source set byte-identical and require its pin
`72b7495a20d3fb485633b0876f01e55bc3d504c9e275043aeec1c963ec8fcfa9`.
Before execution review and separately pin a small selector, this
registration and its tests. In a fresh process for each block, derive
the frozen protocol changing only the screen seed from this table.
Apply the same selector to run, verify and compare. Leave probe and
smoke protocols unchanged. No arbitrary seeds or edits to receipts.
Bind the selector digest, block, task, expected seed, original pin,
probe digest and externally reported result digest in a separate
sealed index. Verify all fields against the registration. Test rejection
of old screens, wrong blocks, mixed task slots, missing or duplicate
cells, changed pins, protocol fields and wrong probes. The unmodified
verifier must still accept the original screens.

Reuse the reviewed GB10 setup and original sealed probe for each task,
including Tiny calibration and its budget checkpoint. Verify before use.

| Task | Required probe report SHA-256 |
| --- | --- |
| D4 | `c72c2a9ae51e0e5340c64e65f39107a4f95b84ae55d05621af065fab191f384d` |
| S3 | `8268c62c8cf91ca3950b1a2838a88889eb11b2b42d98b72168adaf1f17a224b4` |

## Decisions

1. Preserve all original integrity, stop, expansion and scoring rules.
   Run Q and C on both laws first. Any C group both-correct triggers
   review. C cyclic must clear 95% paired and unpaired at each diagnostic
   length before expansion. On expansion finish all twelve fits before
   opening final scores, including both full SO4 arms and Tiny. Report
   all fourteen endpoints. Score ties as misses. No early success stop.
2. Count a primary SO4 win only for the frozen `primary == "SO4"`.
   Through 256 at every length require 99% paired and unpaired cyclic
   for C, Q and SO4x4r. Require SO4x4r to pass 99% paired, unpaired
   and both-correct group gates and Q to miss the group gate. Require
   SO4x4r minus Q both-correct at 256 ≥2 percentage points with a
   strictly positive lower bound from 10,000 paired 95% percentile
   draws. Keep the symmetric Q rule. Length 512 remains stress only.
3. For each task require 2/2 new primary wins. Report a one-task result
   by name. Require 4/4 for cross-task primary replication. Separately
   require `family == "SO4"` in all four cells and the original
   `compare` direction SO4 in each matched block for family replication.
   A primary win without unanimous full-arm support stays primary only.
   Report ties, misses, reversals and inconclusive controls individually.
   A missing, invalid or stopped cell precludes confirmation involving
   that cell. Continue independent cells unless a shared defect applies.
   Preserve attempts. No automatic retry.

Publish four rows with hashes, stops, counts, contrasts, intervals,
control results and both block comparisons when available. Retain the
original per-length evidence, FP64 checks, timing, logs, weights and
raw predictions for independent recount. Intervals describe panel
uncertainty conditional on each fit. Two new seeds per task cannot
estimate broad seed reliability, establish exact multiplication or
support a speed claim. Tiny retains its separate eligibility rule.
C4 requires a separate decision.
