# I-034i · X4-R layout effects differ by checkpoint

**Measured on 32 train-family pairs.** Both offq fits score well with layouts ending
before slot 20. On 891816, moving only the filler from slot 18 to 19 drops W3 from
31.25 to zero, then back to 31.25 at 20. Translating an intact layout to end at 19
gives 30.75 at every tested span. On 891815 the strongest gap contrast occurs at
fixed endpoints. **Neither layout pair passes the joint query-transfer screen across
both fits.** No suppression was tested. Keep I-034b on hold and B2 unselected.

[Protocol](../../exp-i034i.md) · [design](../../plan/x4r-layout-t1-drift.md) ·
[formal report](study.json) · [checksum](SHA256SUMS). GB10 CPU, 2026-12-31,
runner `4054d70`, panel 891836, 87 s and 1.1 GB reported by the operator.
Four frozen [I-034d](../i034d-2026-12-31/README.md) 100k checkpoints.
2,016 unique fingerprints including guards, no variant exclusions. Maximum float64
identity error <1.55e−13. The fp32 check required matching decisions (maximum
absolute discrepancy <7.52e−5).

Each entry below is **W3 / W0**, both sides exact out of 32 after averaging four
common orders. W3 contains three off-query words. W0 uses direct rewrites.
An abstention fails exact scoring. Each base fit scored zero on W3 throughout.
Base W0 was 32 on 891815 and 30–32 on 891816. Tables focus on offq.
Intervals use 2,000 shared whole-pair resamples and are descriptive.

## A · Endpoint and span

Hold the 13 core slots fixed and move the same filler, then translate intact
14-record patterns. Slot 1 follows the query.

| Layout | 891815 | 891816 |
|---|---:|---:|
| Filler 14 | 6 / 24.25 | 0 / 0 |
| Filler 18 | 25 / 29.25 | 31.25 / 32 |
| Filler 19 | 25.75 / 29.5 | 0 / 0 |
| Filler 20 | 24.75 / 29.25 | 31.25 / 32 |
| Span 14, end 18 | 30.25 / 30 | 31.5 / 32 |
| Span 14, end 19 | 30.25 / 30.25 | 30.75 / 32 |
| Span 14, end 20 | 30.75 / 29.75 | 31.25 / 32 |
| Span 16, end 18 | 29.5 / 30.5 | 31.75 / 32 |
| Span 16, end 19 | 30.25 / 29.5 | 30.75 / 32 |
| Span 16, end 20 | 30.75 / 29.75 | 31.25 / 32 |
| Span 18, end 18 | 30.25 / 30.25 | 31.5 / 32 |
| Span 18, end 19 | 30.5 / 30.25 | 30.75 / 32 |
| Span 18, end 20 | 30.75 / 30 | 31.25 / 32 |

The 891816 W3 contrast (20−19) minus (19−18) is +62.5 pair units [59.5, 64]
for the single filler. This is a second difference driven by the dip at 19.
It falls to +1.25, +1.5 and +1.25 at translated spans 14, 16 and 18.
All six translated W3 second-difference intervals across fits include zero.
At fixed endpoint, changing between adjacent tested spans moves offq W3 by
at most 0.75. Near-ceiling scores limit that comparison. Moving the pattern
also changes absolute positions, so these results do not isolate a unique slot.

On 891816 at filler slot 19, W3 had 176 abstentions and 80 wrong commitments
across 256 side/order rows. Forced choices were correct on 19. W0 abstained on
all 256 with 70 forced correct. At slot 18 and again at 20 the corresponding
forced counts were 253 and 256. The effect extends to value choice.

## B · Gap placement with slots 1 and 20 occupied

All layouts have six empty slots. The filler order stays fixed within each contrast.

| Filler and gaps | 891815 | 891816 |
|---|---:|---:|
| First, early | 31.5 / 30.5 | 31 / 32 |
| First, late | 21.75 / 29.5 | 30.75 / 32 |
| First, two | 29 / 30.25 | 31.5 / 32 |
| First, six | 30 / 30.25 | 31.25 / 32 |
| Last, early | 30.75 / 30 | 31.25 / 32 |
| Last, late | 24.75 / 29.25 | 31.25 / 32 |
| Last, two | 28.5 / 29.25 | 31.25 / 32 |
| Last, six | 29.75 / 30 | 31.25 / 32 |

On 891815, one early gap run minus one late run gives **+9.75** [5.75, 14.25]
W3 with filler first and **+6** [2, 10.5] with filler last. Six isolated gaps
beat the mean of the two single runs by 3.375 and 2. On 891816 the early−late
differences are +0.25 and 0, both intervals spanning zero. W0 early−late
differences are at most one pair. Gap placement matters on 891815 even when
count, total span, endpoints and record order agree.

## C · What transfers between layouts?

Swap `tail14` with `add0` (14 records), or `F3gap` with compact M0/M7 (13).
S exchanges the layer-2 query and self-key, R the incoming residual. Record-only
swaps align visible post-block-1 rows by identity. Each patch column shows
**forward gain / reverse loss** in pair units. Positive means rescue of compact
or disruption of spaced. The native column is spaced minus compact.

| Offq fit | Format | Spaced | Native | S | R | SR | Cyclic SR | Records |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 891815 | W3 | tail14 | 18.75 | 0 / 0 | 0 / 0 | 0 / 0 | -6 / 19.25 | 18.75 / 18.75 |
| 891815 | W3 | F3gap | 25.25 | 1 / 1.25 | 0 / 0 | 1.5 / 1.75 | -4 / 25.25 | 23.75 / 23.25 |
| 891815 | W0 | tail14 | 5 | 0 / 0 | 0 / 0 | 0 / 0 | -20.75 / 23.25 | 5 / 5 |
| 891815 | W0 | F3gap | 6.25 | 0 / 0 | 1.25 / 0.25 | 1.5 / 0.25 | -19.25 / 24 | 6 / 4 |
| 891816 | W3 | tail14 | 31.25 | 20.75 / 30.25 | 0 / 6.25 | 30 / 31.25 | 26 / 31.25 | 0 / 1.25 |
| 891816 | W3 | F3gap | 31 | 20 / 28.75 | 0.25 / 8 | 29.25 / 30.25 | 25.75 / 31 | 0.75 / 1.75 |
| 891816 | W0 | tail14 | 32 | 23 / 27.5 | 4.25 / 8.75 | 32 / 32 | 28.25 / 31.25 | 0 / 0 |
| 891816 | W0 | F3gap | 32 | 23.25 / 27.5 | 3.25 / 7.75 | 32 / 32 | 28.25 / 31 | 0 / 0 |

- **891815 W3.** Joint SR gains and losses stay below 2. The descriptive
  record-only swap transfers 18.75 / 18.75 for tail14 and 23.75 / 23.25 for F3gap.
- **891816 W3.** SR transfers 30 / 31.25 and 29.25 / 30.25. All four lower
  bounds are ≥26.5. Record-only effects are ≤1.75. A cyclic next-pair donor
  still gives 26 and 25.75 forward. Matched minus cyclic forward intervals
  include zero, so content specificity remains open.

The registered rule requires advantage, SR gain and SR loss ≥4 with positive
lower bounds on **both** W3 offq fits for each layout pair. 891815 fails on the
patches despite ample native advantage. The record swap has no selection gate.
No shared route, binding or composition failure, held-out performance or safe
intervention follows from these exchanges. Per-order flags, gains/losses, interactions,
side metrics and offq−base contrasts are in the report.
