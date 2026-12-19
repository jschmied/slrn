# H2-T frozen checkpoints · 19 December 2026

**D1-L carries a weak time-sensitive signal to the logits.** Swapping
two distant values shifted the score difference toward the replacement
on 200 of 255 effective swaps for P1 and 197 for P2, versus 112 for
D0-L. **None** of the three spectral models gained a single new
replacement win. The [matrix result](../at-h2t-2026-12-19/README.md)
remains inconclusive. These paired edits are descriptive diagnostics
on reused examples and cannot rank the models or decide H2-T.

## Where the signal shrinks

At one write there is no competition. The spectral write already
includes a fixed factor of 1/16 after the bounded key and value
product. The target state retains 58–60% of write RMS at query time
by median within-history ratio. Matching with the fixed time decoder
and key leaves 0.219–0.376% of local residual RMS before gating.
The gate then retains only 3.38–31.2% of that matched amplitude.
The final two projections together preserve or increase RMS slightly
(1.01–1.19×, rounded). They could still discard useful directions.

The table reports medians on 128 original one-write histories per
model. Write and state are raw RMS. The three reads are percentages
of the block's local residual RMS immediately before the addition.
H is gate entropy in nats, with maximum ln(16) ≈ 2.77.

| Model | Block | Write | State | Local | Matched % | Gated % | Projected % | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0-L | 0 | 0.0305 | 0.0182 | 2.42 | 0.376 | 0.0401 | 0.0451 | 1.41 |
| D0-L | 1 | 0.0304 | 0.0183 | 3.78 | 0.254 | 0.0653 | 0.0672 | 0.97 |
| D1-L-P1 | 0 | 0.0315 | 0.0183 | 2.3 | 0.335 | 0.0942 | 0.0972 | 0.482 |
| D1-L-P1 | 1 | 0.0332 | 0.0194 | 3.67 | 0.219 | 0.0676 | 0.0781 | 0.133 |
| D1-L-P2 | 0 | 0.0313 | 0.0184 | 2.29 | 0.356 | 0.0139 | 0.0144 | 1.94 |
| D1-L-P2 | 1 | 0.0314 | 0.0189 | 3.67 | 0.224 | 0.0431 | 0.0495 | 0.0777 |
| M0 | 0 | 0.0371 | 0.0371 | 1.17 | 12.6 | 12.6 | 12 | — |
| M0 | 1 | 0.0377 | 0.0377 | 1.13 | 13 | 13 | 12.2 | — |

The strongest attenuation at the gate occurs in P2 block 0, despite
its higher entropy. Entropy measures concentration. Which coordinates
receive weight also matters. M0 has no gate and matches 16 coordinates
versus 256 in the spectral path. The projected residual comparison
uses 256 coordinates for all four. An RMS ratio measures amplitude
and cannot quantify how much label information survives.

### Competitors

Median within-history ratio of competing to requested projected RMS.
Block 0 comes first in each pair. The two competing candidates at N=4
are summed as vectors before taking RMS. The off-grid write has its
own column. Contributions can reinforce or cancel.

| Model | N=2 | N=4 | N=4 off-grid / requested |
| --- | ---: | ---: | ---: |
| D0-L | 1 / 1.02 | 1.34 / 1.33 | 0.958 / 0.907 |
| D1-L-P1 | 1.01 / 0.963 | 1.43 / 1.39 | 0.816 / 0.873 |
| D1-L-P2 | 0.929 / 0.948 | 1.32 / 1.31 | 0.893 / 0.882 |
| M0 | 1.01 / 0.999 | 1.34 / 1.4 | 0.994 / 1.01 |

Competition adds substantial signal from other values, but cannot
explain failure with one write. A common TIME key also makes M0's
unit-decay sum invariant to permuting distant values in exact arithmetic.
The largest observed absolute logit change on M0 swaps was zero at
N=2 and 1.67e-6 at N=4. Its large one-write response can support
value recognition without binding that value to the requested time.

## Did the replacement win?

At N=1 the requested byte increases by one modulo 256. At N=2/4
it swaps with the smallest other candidate lag. All write times and
the request stay fixed. A positive pair shift increases the replacement
logit relative to the old label. A label's margin compares it to its
strongest alternative among all 255 others. A new win requires the
replacement margin to cross from nonpositive to positive. Changes
are edited minus original. Each numeric effect below is a median
in logit units. Near-zero M0 swap signs reflect rounding.

| Model | N | Positive / effective | Pair shift | Old margin change | Replacement margin before | Replacement margin change | New wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0-L | 1 | 60 / 128 | -2.87e-5 | -3.67e-5 | -1.44 | -6.72e-5 | 0 |
| D0-L | 2 | 63 / 127 | -4.47e-8 | 5.96e-6 | -1.43 | 2.32e-6 | 0 |
| D0-L | 4 | 49 / 128 | -1.12e-5 | -2.8e-6 | -1.49 | -3.93e-6 | 0 |
| D1-L-P1 | 1 | 115 / 128 | 0.0014 | -0.000724 | -1.43 | 0.000695 | 0 |
| D1-L-P1 | 2 | 100 / 127 | 0.00166 | -0.000906 | -1.43 | 0.000673 | 0 |
| D1-L-P1 | 4 | 100 / 128 | 0.00142 | -0.000533 | -1.51 | 0.000943 | 0 |
| D1-L-P2 | 1 | 109 / 128 | 0.000571 | -0.000285 | -1.43 | 0.000299 | 0 |
| D1-L-P2 | 2 | 100 / 127 | 0.000725 | -0.00036 | -1.45 | 0.000284 | 0 |
| D1-L-P2 | 4 | 97 / 128 | 0.000465 | -0.000292 | -1.51 | 0.000194 | 0 |
| M0 | 1 | 128 / 128 | 1.17 | -0.601 | -3.14 | 0.583 | 1 |
| M0 | 2 | 0 / 127 | 0 | 0 | -2.68 | 0 | 0 |
| M0 | 4 | 58 / 128 | -7.45e-9 | 0 | -2.41 | 0 | 0 |

The D1-L median pair shifts were positive for every tested load and
lag in both permutations. Yet typical replacement deficits were
about 1.4–1.5 logits, and median gains against the strongest alternative
were below 0.001. A favorable movement against the old label alone
would overstate progress.

## Endpoint gradients

Medians of **batch** gradient L2 norms over 48 batches of eight
original queries per model. The loss is mean query cross-entropy.
Key and value group the corresponding memory projections. A and B
are the two spectral read projections. The final column is the median
of each batch's combined memory norm divided by that block's attention
norm, expressed as a percentage.

| Model | Block | Key | Value | Gate | A | B | M0 output | Attention | Memory / attention % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0-L | 0 | 0.000263 | 0.00139 | 0.000461 | 0.00106 | 0.000468 | — | 1 | 0.192 |
| D0-L | 1 | 0.000459 | 0.003 | 0.000747 | 0.00294 | 0.00107 | — | 0.897 | 0.515 |
| D1-L-P1 | 0 | 0.00045 | 0.003 | 0.000394 | 0.00275 | 0.00106 | — | 1.01 | 0.437 |
| D1-L-P1 | 1 | 0.000222 | 0.0033 | 0.000178 | 0.0032 | 0.00125 | — | 0.942 | 0.522 |
| D1-L-P2 | 0 | 0.000195 | 0.000414 | 0.000349 | 0.000341 | 0.000134 | — | 1.01 | 0.0673 |
| D1-L-P2 | 1 | 0.000193 | 0.00203 | 5.85e-5 | 0.00201 | 0.000785 | — | 0.946 | 0.322 |
| M0 | 0 | 9.01e-8 | 1.42 | — | — | — | 0.193 | 3.78 | 39 |
| M0 | 1 | 1.09e-7 | 0.837 | — | — | — | 0.158 | 3.11 | 28.5 |

The loss reaches the spectral memory groups, weakly compared with
attention. M0's nearly zero key gradient is expected with identical
normalized write and query keys, since their inner product is one.
Its value pathway has a much larger gradient. Group sizes and scales
differ. These end-of-run norms cannot reconstruct gradient directions,
earlier updates or the optimizer's adaptive step sizes.

## Decision

Defer the paired 245-update mixed versus distant-only N=1 experiment.
Six arms would spend 6,021,120 of 23,584,768 remaining training
positions (25.5%). It would change exposure to distant targets, load
and competition together. Success could come from order-insensitive
value recognition. Failure at 245 updates would leave later learning
open. A more direct diagnostic would change only projected read
amplitude at frozen weights, require improvement against the best
alternative on swaps and check the cost to near retrieval.

## Evidence and limits

The [protocol](../../at-h2t-frozen.md) took the first 32 committed
seen histories for each of four lags at each load. Two histories had
duplicate candidate values. The N=2 lag-192 swap was a no-op, retained
in read and gradient summaries and omitted from change statistics.
The N=4 lag-192 swap still changed the requested byte. No redraws.

[Summary and SHA-256 commitments](summary.json) cover the merged
diagnostic at `b2f89d2` and the `b01c72a` matrix. The reported GB10
job passed in 54.17 seconds under a 240-second cap. It used 1,572,864
forward positions and 1,536 backward sequences, zero updates and zero
training positions. The cumulative charge stays at 76,439,552.
The audit checked report and JSONL hashes, checkpoint references
against the matrix, the manifest and seen digest, matched histories,
collision counts, ratios and margins. It used the recorded outputs.
There was no independent checkpoint replay or inspection of guard logs.

[D0-L](D0-L.json) · [P1](D1-L-P1.json) · [P2](D1-L-P2.json) · [M0](M0.json)

Each file gives pooled, per-load and per-load/per-lag summaries.
Arrays are the 25th, 50th and 75th percentiles using linear
interpolation at (count − 1) × probability. Block stages include
all rows. Changes and read deltas use effective edits. Gradient
groups include the complete backbone, weight norms and gradient
to weight ratios. The training history, raw examples, per-case
outputs and checkpoints remain outside this report.
