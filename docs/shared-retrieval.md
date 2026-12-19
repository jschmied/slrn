# A-K proposal · one shared matrix for both blocks

**Decision requested for a future budget review only.** Spend zero
positions now. Keep the existing vector line closed. Consider a separate
experiment only if better retrieval under competition would be useful.
The storage saving alone is less than 1% of the full context here.

## Question and prediction

Can one 32 × 12 FP32 matrix serve both blocks, improve distant recall
with competing writes over native M0 and preserve isolated byte rank?
In the [frozen trace](results/cg-alignment-2026-12-19/README.md)
the two scaled vector arms favored the written byte, yet their summed reads through the vocabulary
head recovered only 3 and 2 of 128 isolated bytes, versus 67 for M0.
A key-specific template can conceal a poor shared output. Test the
actual vocabulary head and the complete network separately.

[Both blocks](../slrn/model.py) receive the same public A-K keys and
values. Their local hidden states never enter the memory address or
payload. Native [M0](../slrn/matrix_state.py) learns two independent
maps. Sharing one computation is a testable restriction. It gives up
the second independent read and reduces the payload width in exchange
for a larger key space per lookup.

## Freeze one candidate

Keep M0's two width-256 blocks, width-32 local attention, shared public
embeddings, RMSNorm and 256-byte head. Use one memory owned by the
model. Initialize bias-free FP32 matrices K, V and O in that order
after the backbone, with M0's fan-in rule. For public key embedding x
and public WRITE value embedding e use the same fixed RMS normalization
R as M0. Define

```text
u(x) = K R(x)                                 K is 32 × 256
k(x) = u(x) / max(||u(x)||₂, 1e-6)
v(e) = tanh(V R(e)) / 4                       V is 12 × 256
WRITE   S ← S + k(x) v(e)ᵀ                    S is 32 × 12
QUERY   y = Sᵀ k(x),  r = O y                 O is 256 × 12
```

Zero the state before a valid reset event. Padding holds the old state
even on a reset. Start at zero, update only on WRITE and expose r only
on QUERY. Compute r once per query. Add that same tensor after attention
and before the feed-forward branch in both blocks. Accumulate gradients
from both uses. Keep only one state across chunks, with no table of
writes or persistent read cache. Preserve both local KV caches.
Keep the state undamped. Omit phase, gain, gate, extra supervision,
byte lookup on QUERY and key-dependent output decoding. Use the existing
query-only loss. No requested lag, target index, load or private field
enters the model.

For an isolated write and matching query above the norm floor, y is
exactly v in real arithmetic. Every key therefore uses the same byte
map H O v, where H is the vocabulary matrix times the final RMSNorm
weights on its input columns. A positive final denominator preserves
rank. Alignment is a learned requirement measured below. No target
class is forced to win by construction.

For distinct competing keys the other terms are
Σᵢ (k_query · kᵢ) vᵢ. Each coefficient can attenuate an unrelated
value before it enters the output. Under independent isotropic unit
keys, a distractor coefficient has mean square 1/32 versus 1/16
in **each** M0 block. This is a scale estimate only. Two independent
M0 reads may average away as much interference, while injecting the
same error twice cannot. Measure learned correlations and the loss
from compressing the value space. Reject any norm-floor event before
interpreting the isolated identity.

## What is actually saved

Count both blocks together per sequence. Compare useful operations
on actual events, with one multiply and add counted as one MAC in a
dense contraction. Exclude the common backbone, normalization, tanh,
masking and the two residual adds from this table. Identity transitions
need no arithmetic. Report actual executed work including these costs
separately for both implementations.

| Memory resource | Native M0 | Shared matrix |
| --- | ---: | ---: |
| Persistent FP32 scalars | 2 × 16 × 16 = 512 | 32 × 12 = 384 |
| Persistent bytes | 2,048 | 1,536 |
| Trainable projection weights | 24,576 | 14,336 |
| WRITE projection MACs | 16,384 | 11,264 |
| WRITE outer product and accumulation MACs | 512 | 384 |
| QUERY key, contraction and output MACs | 8,192 + 512 + 8,192 | 8,192 + 384 + 3,072 |
| Total MACs per WRITE or per QUERY | 16,896 | 11,648 |

Saving 512 bytes cuts recurrent storage by 25%. A full FP32 local KV
payload uses 2 blocks × 32 positions × 2 tensors × 2 heads × 64 × 4
= 65,536 bytes. KV plus recurrent payload falls from 67,584 to 67,072
bytes, about **0.76%** before position metadata. The 1,024-byte read
can be transient at inference. Charge all live tensors, retained
training activations, optimizer state, metadata and buffers separately.
Measure peak allocation and throughput under the same conditions before
claiming a speed or peak-memory benefit. Do not retain duplicate states
or project a second time to simplify the block interface.

This is a neural retrieval comparison. With unique public 12-bit keys
and 8-bit values, even a packed list of 128 pairs needs only 320 bytes
plus length and lookup work. The proposed saving is relative to M0.
It cannot establish storage optimality for this synthetic task.

## Predeclare a single screen

Use a fresh namespace `ak-shared-32x12-v1`, initialization 81, data 82
and bootstrap 81. Use only T0, T1, native M0 and this candidate.
Inherit the [v2 controls and schedule](cg-k-v2.md) with fresh streams,
including its query loss, optimizer, 1,220 updates, ordered training
prefix, 1,000 histories per validation and screening cell, untouched
screening until validation locks, and no holdout. Verify disjointness
against all earlier A-K receipts including v2. Require identical common
initial tensors and example order. No substitutions of old fits.

1. **Before fitting**, verify the state and operation counts, norm
   bounds, isolated identity, explicit sum versus recurrence, full
   versus cached logits, reset and padding, causal suffix independence,
   single evaluation per query, gradients from both uses versus explicit
   recomputation, and exact checkpoint resume. Use the
   [reconstruction rules](cg-k.md) with FP32 absolute and relative
   tolerances of 1e−4. Keep stricter v2 checks
   such as exact resume. Require one live matrix in the inference cache,
   at most 1,536 recurrent bytes and no increase in local KV bytes.
   Stop on any failure. Train and qualify both attention controls under
   every v2 control gate before either memory arm.
2. **At update 245**, stop both memory arms for a weak or invalid
   signal. Use the first 128 far/1 validation histories in stream order,
   first query only. For each arm apply its own frozen vocabulary
   head directly to the sum of its two injected reads, 2r for the
   candidate. Count the target plus every rival that ties or beats it.
   Require positive finite M0 read and local RMS medians in both
   blocks, at least 32 strict rank-one hits in each arm, candidate
   mean rank at most M0 + 2 and candidate full-model hits at least
   M0 hits minus 8. Record both arms on all six v2 diagnostic cells.
   Never rescale. Resume only from these exact checkpoints.
3. **At 1,220**, lock validation and require all applicable v2 integrity,
   control, memory-off, boundary and leakage checks. On A1 far/1
   screening require each arm to reach at least 90% full accuracy.
   Require candidate mean read-only rank ≤ M0 + 1 and strict
   read-only accuracy ≥ M0 minus two percentage points.
   For each arm also project all 256 isolated WRITE bytes at fixed key
   ID 1 through its summed reads and head. Keep all 256 × 256 scores
   and individual ranks private. Report the rank histogram. This exhaustive
   probe is descriptive.
4. **Competition is primary.** On A1 far/4 and far/16 use all scored
   queries averaged within history, then weight loads equally. Require
   candidate minus M0 at least **+3 percentage points**, with lower
   paired 95% endpoint above zero and neither load negative. Use the
   v2 10,000 paired history resamples within load and linear percentiles.
   Require at most two points of loss at every A-Near load. Report
   the complete curves, paired changes and NLL, including every miss.
5. On each primary load replay the first query under the
   [v2 target-only and exchange tests](cg-k-v2.md). Require more
   strict joint wins than M0 at **each** load on distinct exchanges.
   Equal exchanges must be exact no-ops. Stop if no distinct pairs.
   Record the target and interference vectors separately, their norms,
   cosine, squared other-key coefficients, read-only ranks, full margins
   and native head predictions. Retain all repeated values. Report any
   undefined ratios separately.

All requirements are conjunctive. Use unrounded metrics. A failed
control or invalid receipt voids interpretation. A valid miss closes
this design. The thresholds are proposed practical cutoffs for one
screen, with no search over widths, gains, checkpoints or seeds.

## Cost and interpretation

| Future stage | Updates charged × 4,096 positions | Added | Cumulative |
| --- | ---: | ---: | ---: |
| Disposable parity and resume | 4 × 5 | 81,920 | 81,920 |
| Fresh T0 and T1 | 2 × 1,220 | 9,994,240 | 10,076,160 |
| M0 and candidate signal | 2 × 245 | 2,007,040 | 12,083,200 |
| Both to completion | 2 × 975 | 7,987,200 | 20,070,400 |

Reserve the whole future maximum before starting. This exceeds the
17,709,568 remaining by **2,360,832** even if all were available to
this question. No transfer or start is assumed. Require prior protocol
and implementation review, stage isolation and v2 evidence custody.
Charge interrupted stages in full and preserve failures. No rerolls.

A pass would support a smaller recurrent state and better competing
recall on one matched fit pair. History intervals cannot establish
seed robustness. The design changes sharing, key width and value width
together. It cannot attribute a win to one of them, establish a phase
effect, or imply gains on time queries or natural text. A pass merits
review only. No implementation, run or confirmation is authorized by
this proposal.
