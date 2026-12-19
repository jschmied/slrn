# CG-K v2 · six-arm key-binding screen

**Question.** Does quaternion binding improve retrieval under competition
over complex binding at equal recurrent state size? The [v1 control](results/cg-t0-cross-2026-12-19/README.md)
failed before fitting any memory arm. Its second attention block rarely
ranked the right distant write first. The gap followed the fitted model
across validation streams. A longer common fit is a hypothesis. This
experiment cannot isolate the effect of training length.

## Fixed design

Freeze namespace `cg-k-v2`, initialization **61**, data **62**, bootstrap
**61** and one fresh matched fit per arm before any device work. Keep
the [v1 architecture and information boundary](cg-k.md) for exactly
these six FP32 models.

| Arm | Role |
| --- | --- |
| T0 | Full causal attention positive control |
| T1 | Width-32 local attention and leakage control |
| C2-0 | 16 modes × 8 complex pairs, zero phase |
| Q4-0 | 16 modes × 4 quaternions, zero phase |
| D0 | Native ungained Hadamard with learned gate |
| M0 | Native undamped matrix memory |

Keep two width-256 blocks, length 512 and K=1. Each memory uses
1,024 FP32 state bytes per block and local attention of width 32.
Only public fields enter the model. The query key addresses each read.
No private lag, load, target or intervention metadata enters training.
C2 and Q4 share the initial projection tensors, fixed decay, right
binding, tied key, unit normalization with the v1 fallback, single
1/16 write factor, gate and rank-32 decoder. Preserve native D0 and
M0. Report trainable parameters, static buffers, KV and state bytes,
logical FLOPs, fallback counts, gradients, throughput and peak memory.
There are 192 local key degrees of freedom in Q4 versus 128 in C2.
Drop the phase, reflection and M0-d comparisons. A difference cannot
establish a benefit of noncommutativity or superiority across fits.

Use the original A-K generator and balanced load and distance order.
All arms see the first 9,760 training sequences. Keep 1,000 histories
per validation and screening cell. Before fitting, verify ordered IDs,
training prefixes and public-history disjointness including suffixes,
calibration, interventions and prior A-K receipts through seed 52.
Preserve intentional within-history edits. Reject missing receipts,
unintended overlap or changed fingerprints. Never replace a history.

## Position budget and order

Use the pilot sequence-balanced loss, AdamW, 122-step warmup to
0.0003, weight decay 0.1 and norm clip 1. Each update uses 8 × 512
positions. Exactly 1,220 updates per completed arm, including the
first 245. The earlier 8,159,232 positions remain charged.

| Stage | Work charged | Added | Cumulative v2 |
| --- | --- | ---: | ---: |
| Preflight | 6 × 5 update equivalents | 122,880 | 122,880 |
| Controls | 2 × 1,220 | 9,994,240 | 10,117,120 |
| Signal | 4 × 245 | 4,014,080 | 14,131,200 |
| Final | 4 × 975 | 15,974,400 | 30,105,600 |

The hard maximum leaves 1,735,168 of 31,840,768 unused. No extra
steps, substitution, reroll or transfer from G2a. Preserve failed
attempts and charge the full stage reservation on interruption.
Every stage requires a separate exclusive guarded allocation, an
unchanged reviewed code revision, an adequate device forecast after
preflight, a private output directory and clean completion including
external cleanup. Verify the entire chain of prior receipts before
admission. Stop on corruption, nonfinite values, deadline or budget
risk. Stage preflight uses disjoint disposable fixtures to verify
arithmetic against G-C0 and the pilot, gradients, masks, cache,
padding, parity and exact resume. No fixture state enters a fit.

## Attention control gate

Fit T0 and T1 first. Save at 245, 971 and 1,220 with sampler, optimizer,
scheduler, RNG and state hashes. The 971 snapshot is descriptive.
Lock both validation reports before screening. At **1,220** require
T0 far and T1 near accuracy each at least 90% on validation N=16.
On failure report both and stop. Otherwise require the existing
[A-K control checks](../eval/decision.py), including T0 and T1
A-Near and T0 A1 far at N=16 each at least 90%, every applicable
T1 far upper 95% bound at most 1/256 + 0.01, and all paired leakage
and integrity checks. Any failure ends v2 before a memory fit.

At each of the three checkpoints, take all queries on the same first
128 far N=16 validation histories in stream order for T0. Record
accuracy, any-written-byte hits and each second-block head's target
rank among preceding writes, with worst tied rank. Sum causal FP32
softmax mass separately on the requested write, all other writes and
all other visible positions including self. Check their sum against
one. Report all queries and the subset where the target byte occurs
once among preceding writes. Show all four heads without selection.
If T0 fails validation despite at least 90% rank-one rate in every
head on the unique subset at 1,220, investigate mass and downstream
decoding before attributing failure to rank. Low accuracy with poor
ranks motivates checking addressing. This diagnostic costs at most
384 sequence forwards and no training. It cannot change a gate.

## Memory signal and interference

After controls pass, train all four memory arms to 245. Save complete
checkpoints and follow the [v1 signal and reconstruction rules](cg-k.md)
on the first 128 validation histories per near and far cell at N=1,
4 and 16, first query only. Check native versus unity and replay
fixed 256× reads at frozen weights. Preserve every gain and loss,
margin, NLL, floor count and near cost. Require positive M0 medians.
Flag a primary arm as weak when both far N=1 block medians of projected
read RMS divided by local residual RMS at unity fall strictly below
1% of the respective M0 medians. **Stop if both C2-0 and Q4-0 are
weak.** Amplification cannot override this decision.

Otherwise resume all four at unity from their exact 245 checkpoints
through 971 to 1,220. Repeat the descriptive measurements at 1,220.
At both signal milestones reconstruct target and other writes using
the intact query, actual distances and fixed intact gate, including
the earliest other prior key control. Require state, matched vector
and projection agreement within the v1 tolerances. Use native matrix
action for M0. Keep this identity separate from a target-only replay.

Lock final memory validation before screening. Use A-Near, A1,
A1-sequence, A2-H2-K and A-Boundary with the original paired, cache,
memory-off and leakage checks. On A1 far at N=4 and 16 also score
the first query intact, with only its source entering memory, and
after exchanging its byte with the earliest other preceding write.
Keep the local inputs intact in the memory-only ablation. Equal
exchanges must be exact no-ops and count only for integrity in the
exchange analysis. Report both, original-only, edited-only and neither
strict full-vocabulary win on distinct exchanges. No ties earn wins.

## Decision at the fixed endpoint

The primary contrast is Q4-0 minus C2-0 A1 far accuracy in percentage
points. Average all query hits within each history and give N=4 and
16 equal weight. Report both cells and the pooled estimate. Draw
10,000 paired bootstrap resamples of histories within each load using
NumPy default_rng(61), retaining all queries and arms together.
Use linear 2.5th and 97.5th percentiles. The interval describes
history variation for these fits only.

Stop for isolated failure if either primary arm scores at or below
1/256 + 0.01 on A1 far N=1. Flag further study only if all checks pass,
the estimate is at least +3 points with a lower endpoint above zero,
Q4 has strictly more joint exchange wins than C2 at **each** primary
load and Q4 trails C2 by at most two points at **every** A-Near load.
Report all cells, offset and capacity curves, near gains and losses,
C2 versus D0 and Q4 versus M0 descriptively, including every negative
result. A flag below M0 is research evidence only. No result authorizes
confirmation, selection of another gain, reopening v1 or changing G2b.
