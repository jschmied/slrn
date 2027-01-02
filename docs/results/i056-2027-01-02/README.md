# I-056 · AS-3 calibrated readers under rule edits

**Measured · DIAGNOSTIC · 2027-01-02.** A frozen linear reader and
a classical difference reader both certified all 48 worlds with one
synchronized repeat after 16 passive transitions. Independent target-only
fitting needed two or four repeats. Both calibrated methods received
the same 16 source resets. **Calibration reuse helped on this batch.
The fitted reader had no advantage over the classical reader.**

[Protocol](../../plan/as3-reader.md) · [Runner](../../../slrn/reset_as3_reader.py)
· [Original receipt](reader.json) · [Independent audit](verify.py)
· [January 2 synthesis](../../plan/reset-ranking.md)

## What did the reader transfer?

**Measured.** Each of three layouts crossed four phases and two slot
orders. Each of the 24 resulting logs had two possible true channels.
Exchanging the true channel changed the rule without changing the log.
Every solver withheld certification through the 16-call comparison.
A synchronized repeat forced both slots to the true successor, making
the result match a named anchor. This intervention supplies information
unavailable from the passive log.

| Cumulative named certificates out of 48 | 0 or 4 | 16 | 17 | 18 | 19 | 20 or 64 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen least squares | 0 | 0 | 48 | 48 | 48 | 48 |
| Frozen differences | 0 | 0 | 48 | 48 | 48 | 48 |
| Fit each target independently | 0 | 0 | 0 | 24 | 24 | 48 |

**Mathematical guarantee under the protocol.** Both calibrated readers
recover the ordered slots. A global choice of channel remains, and one
repeat at any disagreement resolves it. Without source observations,
A is fixed and the discordant B labels form disjoint pairs. Each pair
occurs twice. A permutation must assign its two labels in one of two
orders. Either order is realizable by exchanging the two slot columns
at both labels, leaving the diagonal anchors and observations unchanged.
With two or four such pairs there are 4 or 16 possible tables. Each
repeat reveals at most one pair's choice. The target-only solver reached
this bound on each isolated log.

**Measured controls.** Always trusting the first slot got 24/48 tables
right, failing every channel swap. The commuting-only library made a
unique choice on every log and missed all 24 inverting cases. Neither
guess earned a certificate. Separately, reversing slot order at fixed
channel, layout and phase tested 24 edits. The verified exports preserved
all 192 A entries and followed all 144 changed B entries. Both mixed
orders matched truth. Each episode was fitted anew. These comparisons
do not establish persistent memory editing.

## Calls, calibration and break-even

**Measured counts.** The receipt's `summary.total` counts transitions
alone. Each arm saw 768 passive transitions. Counts charge the passive
log and eight target calibration resets per scored world, including
both members of a pair. The runner shares passive computations across
twins. Each calibrated arm pays for its own source calibration once.

| Arm | Repeats | Transitions | Source resets | Target resets | Unit-price total |
|---|---:|---:|---:|---:|---:|
| Frozen least squares | 48 | 816 | 16 | 384 | 1,216 |
| Frozen differences | 48 | 816 | 16 | 384 | 1,216 |
| Independent target only | 144 | 912 | 0 | 384 | 1,296 |

**Derived costs.** The smallest cap solving all worlds fell from 20
to 17. Mean transitions fell from 19 to 17, saving 96/912 (10.53%).
At one unit per calibration reset or transition, the saving was
80/1,296 (6.17%). One standalone calibrated target costs 41 units
versus 26 or 28 from scratch. On the balanced mix the source charge
breaks even at eight targets. With reset price r and synchronized
repeat price s the batch saving is 96s − 16r. Target-only fitting
starts fresh on each world. A solver pooling earlier target logs
across the shared frame was outside this comparison.

## Verification and scope

**Verified.** All five pinned source files matched commit
`6e29d5514f89cbbc6acf05ebda4f24737153df26`. Run
`python -B docs/results/i056-2027-01-02/verify.py` from the repository
root. The audit uses the standard library and imports no runner code.
It reconstructs the frame by Sylvester recursion, checks both readers
on all 64 inputs and matches each evidence hash. It enumerates all
8! B permutations per log, replays all 144 solver traces and checks
the direct exports, 47,616 word/start pairs and 3,072 shortest paths.
Removing a candidate or repeat, substituting the other export or
corrupting a path each caused the corresponding check to fail.

Python 3.12.3, one core, 4 GiB, 720 s limit, no seed. Wall 0.149 s,
CPU 0.168 s, peak 19,132,416 bytes. The 96,125-byte `reader.json` has
SHA-256 `5d20541b1bc5055a25e135c056b74bec7da04363e50eaffbdd2bd5bcfdc9b64e`.

**Interpretation.** The 48 paired worlds contain 15 distinct named
exports. No source rule was learned. This open control establishes
the value of shared calibration under the specified prices and fixed
sensor geometry. It leaves unseen-family transfer, native SLRN and
measured speed open. Retain the difference reader and a target-only
baseline with memory before testing a changed sensor. The six-state
holdout remains unused.
