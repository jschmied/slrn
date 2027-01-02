# I-057 · AS-3 pooling under persistent sensor shifts

**Measured · DIAGNOSTIC · 2027-01-02.** Retaining target evidence
gave the lowest unit cost in every stratum and order. The calibrated
readers saved **43 synchronized repeats** across 80 streams, all in
the first episode, for **1,280 extra source resets** per method.
Least squares and classical differences made identical query choices.
All five exact methods certified all 1,280 episodes without error.

[Design](../../plan/as3-shift.md) · [Runner](../../../slrn/reset_as3_shift.py)
· [Receipt](shift.json.gz) · [Independent audit](verify.py)
· [Steering synthesis](../../plan/reset-ranking.md)

## Primary comparison

**Measured.** Each stream exchanges sensor columns at a fixed set of
labels. The diagonal anchors stay unchanged. The primary panel covers
all 28 two-site shifts in both orders. Order 0 starts with two discordant
pairs and order 1 with four. The rest of the evidence is the same set
of episodes in a different order. The calibrated readers know that at
most two sites shifted. They receive no locations or exact count.

| Two-site shifts, 448 episodes per order | Order 0 pooled | Order 0 calibrated | Order 1 pooled | Order 1 calibrated |
|---|---:|---:|---:|---:|
| First-episode repeats across 28 streams | 56 | 56 | 112 | 85 |
| Later repeats | 420 | 420 | 420 | 420 |
| Transitions including passive calls | 7,644 | 7,644 | 7,700 | 7,673 |
| Target resets | 3,584 | 3,584 | 3,584 | 3,584 |
| Source resets | 0 | 448 | 0 | 448 |
| Unit cost | **11,228** | 11,676 | **11,284** | 11,705 |

In order 1, the bounded readers saved one repeat on 27 initial episodes.
The remaining mask (0xc0) tied at four repeats. In order 0 every stream
tied. The unrestricted source method matched the pooled target method
on every query. Any extra reduction here depended on the sparse shift
bound. Starting fresh cost 8,512 transitions and 12,096 units per order.

**Derived price test.** At repeat price s and source reset price r,
the order 1 saving is 27s − 448r. For positive r, source calibration
wins here only above s/r = 448/27 (about 16.59). Order 0 supplies
no repeat saving. A longer stream at the same sensor cannot recover
the initial deficit once both methods use one repeat per episode.

## What did pooling buy?

**Measured.** The one-site order 1 comparison contributed the other
16 saved repeats, two per stream. Stable and dense controls tied on
transitions in both orders. Dense controls use an unrestricted prior.
The following totals cover all 80 streams with the design's actual
weights. Each includes 16 episodes, 128 target resets and 256 passive
transitions. One unit buys a reset or a transition including a repeat.

| Method | First repeats | Later repeats | Transitions | Source resets | Target resets | Unit cost |
|---|---:|---:|---:|---:|---:|---:|
| Fit targets separately | 240 | 3,600 | 24,320 | 0 | 10,240 | 34,560 |
| Pool targets | 240 | 1,200 | 21,920 | 0 | 10,240 | **32,160** |
| Source with unrestricted shifts | 240 | 1,200 | 21,920 | 1,280 | 10,240 | 33,440 |
| Source least squares | 197 | 1,200 | 21,877 | 1,280 | 10,240 | 33,397 |
| Source differences | 197 | 1,200 | 21,877 | 1,280 | 10,240 | 33,397 |

Pooling saved 2,400 units over starting fresh. Each calibrated reader
cost 1,237 more than pooling. [I-056](../i056-2027-01-02/README.md)
had compared against a target solver without memory. Its 6.17% saving
on that batch cannot establish an advantage over pooled identification.

| Cumulative certificates, earlier episodes fully paid | ≤16 calls | 17 | 18 | 19 | 20 or 64 |
|---|---:|---:|---:|---:|---:|
| Fit targets separately | 0 | 0 | 640 | 640 | 1,280 |
| Pool targets or unrestricted source | 0 | 1,200 | 1,240 | 1,240 | 1,280 |
| Either calibrated reader with the declared prior | 0 | 1,200 | 1,248 | 1,275 | 1,280 |

**Mathematical explanation under the protocol.** A solved episode
links the relative orientations of every discordant label it touches.
Phase 1 touches all eight. If phase 0 comes first, its four linked
labels meet every phase 1 pair. In either order all subsequent pairs
can be oriented together. A fresh global channel choice still leaves
two tables with identical passive observations. One synchronized repeat
is necessary and sufficient on every subsequent episode.

## Conditional guesses

**Measured.** The stale reader assumes zero shifts. It refuses if
that assumption fails on the passive log. Otherwise it pays one
repeat to pick a channel. These are conditional guesses. They do
not enter certified coverage or the cost comparison above.

| Shifted sites, both orders | Correct | Wrong | Refused | Episodes |
|---|---:|---:|---:|---:|
| None | 32 | 0 | 0 | 32 |
| One | 64 | 0 | 192 | 256 |
| Two | 96 | 96 | 704 | 896 |
| Dense controls | 0 | 56 | 40 | 96 |
| All | 192 | 152 | 936 | 1,280 |

The reader was wrong on 152 of 344 attempts. Both endpoints of one
discordant pair can exchange columns while another pair stays fixed.
The readings can then look valid under zero shift even though the
channel choice learned on one pair gives the wrong answer on another.

## Audit and limits

**Verified.** The raw digest and all six source pins match the run at
`88b00015aa8dc699572509c9e88c9951fdef4492`. From the repository root run
`python -B docs/results/i057-2027-01-02/verify.py`. The audit imports
no runner code. It builds the Walsh basis recursively, checks both
source readers and reconstructs every evidence hash. It enumerates
possible endpoint assignments and intersects bitsets of compatible
sensor masks. It checks all candidate sets, surviving masks, minimax
choices, repeat responses and stops on 6,400 traces. It replays every
stale decision and recomputes costs and cap summaries. All 1,269,760
word/start checks and 81,920 shortest paths agreed. Separate corruptions
of a mask set, policy cost, candidate set, path and stale outcome each
failed verification.

Python 3.12.3, one core, 4 GiB, 720 s limit, no seed. Wall 8.938 s,
CPU 8.910 s, peak 49,004,544 bytes. The 3,862,607-byte `shift.json` has
SHA-256 `d63a06a8de71b0fa9bb0897e96c271b6ac9ef7a213c7161d5581be8dae90e714`.
The 309,537-byte gzip archive has SHA-256
`e7b8738fe1e95707ec07505c75fbd366a39d511c84a046ee087d8d6da69fe750`.

**Recommendation.** Keep pooled identification as the baseline for
persistent sensors. The 1,280 dependent episodes contain 396 distinct
passive evidence hashes and 11 distinct exports. These finite controls
leave general transfer, neural acquisition and measured speed open.
Revisit source calibration only where a realistic price or a different
observation process changes the first-episode tradeoff.
