# A-K proposal · functional isolation of a shared read

**Separate exploratory study for review.** Can a smaller shared
memory keep the answer tied to the requested byte and improve recall
when writes compete? The [stopped comparison](results/shared-retrieval-2026-12-19/README.md)
failed its direct rank requirement. The [controlled substitutions](results/shared-causal-2026-12-19/README.md)
show why direct readability and full-network recall merit separate
measurements. Leave the old decision, both 245 checkpoints and all
prior charges intact. This proposal authorizes no execution.

## One new fit, three frozen references

Freeze namespace `ak-functional-21-22-v1`, initialization 21, training
stream 22, evaluation 92 and bootstrap 91. Use the existing
[S32 architecture](shared-retrieval.md) exactly. Keep the 32 × 12
undamped matrix, normalized public keys, tanh payload divided by four,
one read and two injections. No extra decoder, gate, gain, auxiliary
loss, alternate width or private input. Only public event fields reach
the model. The two width-32 attention blocks cannot directly carry an
isolated value across 128 positions before the first query. A strict
answer switch under a matched-payload edit tests the memory path.

Use the completed [21/22 archive](results/ak-read-gain-replication-2026-12-18/README.md)
at `94921e926c545d1f8488464e049ea87f10e5e1e0` for native M0, T0 and
T1. All three are ungained, P1, FP32 A-K models trained for 977
updates. This is a different fit pair from the 61/62 signal. The
stopped M0 has only 245 steps. Pairing it with a completed S32 fit
would confound training length with architecture.

Before reserving device work, verify the following files from the
archived results directory against these SHA-256 commitments.

| File | SHA-256 |
| --- | --- |
| runs.csv | `208e558fa228e287d318218c7997109107d01c5f8ca1a6a6a3c55e58f26da211` |
| gain-audit.json | `b0c6f88b1f19edb067d89e8b28bbd0d39d5282d230da3533a0f7e399ad04c11b` |
| gain-summary.json | `19633c1bfa00931a61d06b05e3dc0454ef20f8da96ce1f8369a6aecd5dd9a0f3` |

Apply the [21/22 evidence checks](../eval/d0_inputs.py) to the T0,
T1 and M0 rows explicitly. The existing diagnostic arm list omits
attention. Check original code and configuration hashes, per-run
reports, paired files, checkpoint bytes, training cursor, optimizer
and scheduler metadata. Verify the bytes actually loaded, model
identity and state, no gains, and native logits and cache parity
with any evaluation adapter. Preserve original identities. Require
common initial backbone tensors produced from seed 21 on the original
host. Keep all archives read-only. Recheck hashes and trained states
at exit. Missing artifacts or failed parity stop the proposal before
fitting. No replacement reference, fallback seed or restart of an
earlier study.

## Training and evaluation boundary

Train S32 from scratch on exactly the archived 7,816 sequences with
45,923 queries. Rebuild the seed-22 prefix in order, including the
last half of its shuffled group. Verify the concatenated case
fingerprints and ordered UTF-8 IDs without separators.

| Prefix at 977 | SHA-256 |
| --- | --- |
| Training fingerprints | `4c85df6f8dc1c5b51f91155ec41df09d21496d62909e579aee1fcce694fa2f3c` |
| Ordered IDs | `3fbcba46b1fe87b1757dd8e3e5261c67e4dd18547017b9ba56ddedba93ca9394` |

Match the [original training loop](../slrn/training.py) with
sequence-balanced query loss, batches of eight × 512, AdamW with
foreach disabled, weight decay 0.1, norm clip 1, 122 updates of
linear warmup to 0.0003 then constant LR. Preserve step, gradient,
resource and checkpoint receipts. Only update 977 is eligible for
evaluation. Do not select or extend a checkpoint using earlier scores.

Before fitting, extend the [public-history audit](../data/shared_retrieval.py)
through the complete seed-82 receipt
`623a172d130ae1b470b7739b26b52bd57642e52cf06ba1fd852ad6d4f63f6968`.
Register the 384 matched XOR-85 edits from the CPU diagnostic as well.
Reuse the registered training prefix by reference. Generate fresh
seed-92 A-K validation and screening manifests in the established
order, 1,000 histories per cell (16,000 validation and 30,000
screening). Verify ordered IDs, counts, public fingerprints, suffixes,
calibration, all earlier interventions and the 3,000 new payload edits and 3,000 leakage edits. Reject
unintended cross-split or prior overlap, changed seeds and missing
evidence. Only the same history can supply a paired intervention.
Freeze the canonical audit digest before running the models. Open
no holdout or A-T stream.

Re-score the frozen attention controls on 92 before training S32.
Lock both validations before screening. Require the [v2 controls](cg-k-v2.md)
including ≥90% at validation N=16 T0 far and T1 near, ≥90% on both
A-Near and T0 A1 far at N=16, all ten T1 far upper bounds ≤0.01390625
and all 3,000 leakage checks within 1e−5. Reuse no earlier scores for
decisions. Lock both memory validations before memory screening.
Run both memory arms on identical histories. Retain every cell,
paired query record, memory-off control, boundary check and leakage
test even on a miss.

## Functional isolation at one distant write

Use all 1,000 A1 far/1 histories in manifest order. For zero-based
history index i, replace the requested payload byte b with
`c = b XOR (1 + (i mod 255))`. The masks cycle independently of the
model and byte. Each pair uses a distinct alternative to b. Reuse the
same edit in both arms. Count every history. Require all of the
following for each model.

- Full strict recall ≥90% on originals and ≥90% on replacements.
- At least 85% strict joint switches. The same history must uniquely
  predict b intact and c after substitution. A tie fails. Two 90%
  marginal rates alone guarantee 80% overlap. The extra five points
  require success on more of the same histories. As practical
  comparison limits, require S32’s joint rate to be no more
  than four percentage points below M0 and its intact recall to be
  no more than two points below M0.
- Verify the full public edit against the fixed-context read
  substitution as in the [CPU replay](shared-causal.md). Keep the
  address, local inputs and all unrelated payloads fixed, recompute
  both query branches and compare every logit with absolute and
  relative tolerance 1e−4. Require exact same-byte no-ops, unchanged
  prefix positions, unchanged local context and memory-off logits
  within tolerance, zero strict off-path switches and memory-off
  original accuracy ≤0.01390625. Preserve old and new margins,
  strict ranks, NLL, signed logit gaps and paired switch counts.

**Report direct alignment separately.** At key ID 1, write each
byte 0…255 into its own empty state, query that key, and apply the
frozen head to the sum of injected reads (2r for S32). Verify the
isolated identity and reject key norm floors. Use the
[exhaustive probe](../eval/shared_endpoint_reads.py). Retain the
256 × 256 scores privately, report each rank, histogram, mean rank
and strict hits, with rank one plus the count of rivals tying or
beating the target. An invalid probe voids the evidence. Its rank
values never gate this study. Report first-query direct ranks on
the actual histories alongside the full results.

## Competition and decision

The archived M0 achieved 99.9% at four writes, 93.15% at 16 and
67.6% at 32 on its old A1 screen. Four writes leave little room for
a gain. Use **16 and 32** as the two equally weighted primary loads,
fixed before seeing seed 92. Retain far/4 and the whole capacity
curve for continuity. This changes the estimand from the earlier
4/16 comparison. Do not pool the studies.

For each primary A1 history average all eight full-model query hits.
Use the paired S32 minus M0 difference within history, then average
within load and across the two loads. Draw 10,000 paired history
bootstraps, using NumPy default_rng(91) once, load 16 then 32,
1,000 indices per draw per load in manifest order. Weight the
loads equally in each draw. Report linear 2.5th and 97.5th percentiles,
paired gains and losses and NLL. Use unrounded values to decide.

On both primary loads repeat the first-query payload intervention
above, restarting i at zero per load. Keep repeated values even if
the replacement occurs in another write. Require full reconstruction,
memory-off isolation and no-op checks as above, including the
original off-path accuracy ceiling. Report target-only
and interference norms, squared other-key coefficients, undefined
ratios, original and replacement full margins, and joint switches.
The comparison uses identical histories. Retain the 10 and 01 masks
as descriptive site checks on far/1. Neither single-site score
licenses removing an injection.

| First applicable observation | Decision |
| --- | --- |
| Evidence, isolation, parity, resource, finiteness, leakage, reservation or replay failure | Invalid. Stop and retain evidence |
| Attention controls fail | Stop before the S32 fit |
| Either model misses isolated full or joint floors, or S32 exceeds an isolated deficit limit | Close for functional isolation |
| Pooled full gain below 3 points, lower endpoint ≤0 or either primary load negative | Close for insufficient competing recall |
| S32 has fewer strict joint switches at either primary load, no net switch gain across them, or any A-Near loss above 2 points | Close for switch or near cost |
| All pass | Flag a separately reviewed replication only |

This asks about one matched fit pair. A history interval cannot
settle training-seed robustness. The models differ in sharing,
address width and payload width together. Keep the actual S32
recurrent state at 1,536 bytes versus M0’s 2,048, with no extra
retained read or KV cache. The saving is only 512 bytes alongside
66,048 bytes of local KV and positions. Report parameters, useful
and executed work, peak live and reserved memory, throughput and
the single read per S32 query. No speed claim follows from state size.

## Cost ceiling and order

| Separate stage | New positions | Cumulative |
| --- | ---: | ---: |
| Archive and manifest verification | 0 | 0 |
| Disposable parity and restart, ≤5 update equivalents × 4 arms × 4,096 | 81,920 | 81,920 |
| Re-score frozen T0 and T1 | 0 | 81,920 |
| One new S32 fit, 977 × 4,096 | 4,001,792 | 4,083,712 |
| Frozen S32 and M0 evaluation, probes and interventions | 0 | 4,083,712 |

Reserve **4,083,712** from **15,620,608**, leaving **11,536,896**
if fully charged. Fixtures are disposable. No optimizer steps touch
the three archived references. Reusing them avoids 12,005,376 new
fit positions. Four new fits plus preflight would exceed the balance
by 468,480 positions.

Require a separate reviewed implementation, pinned inputs and
device forecasts before dispatch. Use one reviewed revision and the
original GB10 environment. Guard each device stage independently,
with exclusive allocation, fixed cap, prior digest, cleanup and
retained exit receipts. Check reset, padding, causal suffix, cache,
single-read reuse, both gradient contributions, explicit recurrence
and exact restart before the fit. Charge interrupted stages in full.
Stop on missing receipts or failed cleanup. No rerolls, substitution,
concurrent builds or automatic successor.

## Frozen execution table · 19 December 2026

This supplement fixes stage boundaries before implementation. Apply
the decision table above in order. An invalid receipt always takes
precedence. External isolation and cleanup still require host review.

| Stage | Required outcome before the next allocation | Cap in seconds |
| --- | --- | ---: |
| preflight | Verify archived native models and frozen receipts, the pinned 92 audit and disposable parity and restart checks | 1,500 |
| reference | Both archived attention controls pass all validation and screening gates on 92 | 1,500 |
| fit | Fresh S32 reaches exactly 977 with valid training and checkpoint receipts | 2,400 |
| final | Score that checkpoint and frozen M0 together, then report the decision and close | 3,600 |

Verify the source archive and canonical audit on CPU before allocating
the device. Repeat custody checks in the guarded stages. Reference
scoring means T0 and T1 only. M0 stays sealed for paired evaluation
after S32 training. Record integrity failures immediately. No early
accuracy check, selection at 245, score-based extension or rerun is
permitted. A complete valid final measurement can close for a miss.
Only the last row of the research decision table merits replication
review. Each stage needs separate admission and the previous verified
report digest. No automatic successor.

Use original accuracy on the memory-off first query (argmax with
lowest index on ties) for the ceiling at each of 1, 16 and 32 writes.
An off-path strict switch or a missed ceiling invalidates the run.
For intact competition and near comparisons use the existing full
argmax scoring. For isolated original and edited hits, joint switches
and their relative limits use strict winners. A loss of exactly two
points on intact isolation or any near cell, or exactly four points
on isolated joint switches, remains eligible. Compare integer counts
before rounding. The switch advantage across the two primary loads
requires at least one additional joint win in total and no loss in
either load. The direct probe never votes.
