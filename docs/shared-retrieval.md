# A-K proposal · one shared matrix for both blocks

**Protocol frozen before implementation.** This exploratory A-K screen
compares S32 (one shared matrix) with native M0. The earlier vector
line remains closed. The storage saving alone is less than 1% of the
full context here. This amendment replaces the fresh-control design
in PR #55. It changes no earlier result.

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

Freeze namespace `ak-shared-32x12-v1`, initialization 61, training
stream 62, evaluation stream 82 and bootstrap 81. Use only native
T0, T1, M0 and S32. Inherit the [v2 controls and schedule](cg-k-v2.md),
including FP32, 1,220 updates, query loss, optimizer, common initial
backbone tensors and the identical ordered 9,760 training sequences.
Require all training fingerprints and ordered IDs at the v2 milestones.
Fit M0 and S32 from scratch. Resume neither an old memory fit nor a
disposable fixture. Preserve the v2 M0 definition and check initial
tensors against the seed-61 reference.

The v2 results and subsequent frozen diagnostics informed this design.
Their validation and screening outcomes are exploratory. Only the v2
training stream and trained attention controls are intentionally reused.
Use the same fresh seed-82 manifests across all four arms, 1,000
histories per cell, untouched by the earlier diagnostics. Verify ordered
IDs, public fingerprints, disjointness against all earlier A-K receipts
through v2 including edits and suffixes, and all within-study splits.
Exclude intentional paired edits from cross-split comparisons only
where they are part of the same family. Reject unintended collisions,
missing evidence and seed substitutions. No holdout.

Require the original [v2 evidence](results/cg-k-v2-2026-12-19/README.md)
on the execution host. Pin preflight report
`55dbe1c9b9220d7a6b7b4ced138f3b6b35cb62e49c3e340617aa802be9c8d27b`
and controls report
`12607b3974ca1cb89d0c124db4d854951c068a6753b33025e2214c7d49b02d7f`.
Verify the archived chain, complete inventories, milestone metadata,
state hashes and environment before accepting the two frozen 1,220
checkpoints. Recheck custody at exit. Never train the archived models.
Lock both fresh validation reports before fresh control screening.
Require every v2 attention control gate on fresh data before either
memory fit. Original attention rank traces remain descriptive.
Lock both memory validation reports before their screening. No tuning
on the new controls or opening additional evaluation streams.

1. **Before fitting**, verify the state and operation counts, norm
   bounds, isolated identity, explicit sum versus recurrence, full
   versus cached logits, reset and padding, causal suffix independence,
   single evaluation per query, gradients from both uses versus explicit
   recomputation, and exact checkpoint resume. Use the
   [reconstruction rules](cg-k.md) with FP32 absolute and relative
   tolerances of 1e−4. Keep stricter v2 checks
   such as exact resume. Require one live matrix in the inference cache,
   at most 1,536 recurrent bytes and no increase in local KV bytes.
   Stop on any failure. Re-score and qualify both frozen attention
   controls before either memory arm.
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

## Decision table

Apply in order. All comparisons use unrounded values, strict rank counts
include tied rivals, and accuracy gaps in points are absolute.

| First applicable observation | Decision |
| --- | --- |
| Evidence, identity, finiteness, isolation, parity, resource, reset, resume or leakage failure | Invalid. Stop and retain the attempt |
| T0 far or T1 near validation N=16 below 90%, either near or T0 far N=16 screen below 90%, any applicable T1 far upper 95% bound above 1/256 + 0.01 or another v2 control failure | Stop before memory fits |
| At 245 either direct hit count below 32/128, S32 mean rank more than 2 above M0, or S32 full hits more than 8 below M0 | Stop both for weak isolated recall |
| Valid 245 pass | Permit review for exact continuation to 971 and 1,220, with 971 descriptive |
| At 1,220 either far/1 full accuracy below 90%, S32 mean direct rank more than 1 above M0 or direct accuracy more than 2 points below M0 | Close for isolated failure |
| Pooled advantage below 3 points, lower endpoint ≤0, either load negative, no strict joint-win advantage at either required load, or any near loss above 2 points | Close for competition or near cost |
| All requirements pass | Flag a one-seed follow-up for review only |

## Cost and interpretation

| Future stage | Updates charged × 4,096 positions | Added | Cumulative |
| --- | ---: | ---: | ---: |
| Disposable parity and resume | 4 × 5 | 81,920 | 81,920 |
| Re-score frozen T0 and T1 | 0 | 0 | 81,920 |
| M0 and S32 signal | 2 × 245 | 2,007,040 | 2,088,960 |
| Both to completion | 2 × 975 | 7,987,200 | 10,076,160 |

The ceiling leaves **7,633,408** of the 17,709,568 positions available.
Reserve the whole future maximum before starting. Charge interrupted
stages in full. Require review, stage isolation and v2 evidence custody.
No rerolls, automatic dispatch or release of prior charges.

A pass would support a smaller recurrent state and better competing
recall on one matched fit pair. History intervals cannot establish
seed robustness. The design changes sharing, key width and value width
together. It cannot attribute a win to one of them, establish a phase
effect, or imply gains on time queries or natural text. A pass merits
review only. This protocol alone grants no dispatch or confirmation.
