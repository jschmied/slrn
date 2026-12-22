# Stage 2 · Can memory drive the last two frozen blocks?

**Development screen.** Base after #79 is
`e604301d0c1740eb22c2243bda1222c976182e02`.
Record the plan digest before coding. Memory must enter before further
attention and nonlinear computation. Only L and L-D can qualify. H and
KV diagnose the cost of moving the intervention upstream. Even a strong
H result cannot qualify the output head as the memory interface.

## One controlled comparison

| Arm | Delimiter intervention | Training | New steps |
| --- | --- | --- | ---: |
| H | After final RMSNorm | Frozen #79 FC256, 256 matched steps already paid | 0 |
| L | After block 26 of 28 | Fixed relative norm throughout, full-vocabulary CE | 256 |
| L-D | Same as L | Same CE plus train-only teacher alignment | 256 |
| KV | After final RMSNorm | Frozen Stage 1 COMMON-H2, different prior budget | 0 |

Use the same frozen Qwen2.5-1.5B-Instruct, BF16 SDPA, COMMON writer,
isolated pre-value keys, query projection and 16 explicit BF16 key/value
rows (8,192 bytes per history). FP32 dot product, first maximum, one
retrieved 128-vector. Slot labels are audit-only. Share cached writes,
reads and isolated suffix prefixes across arms. Keep both foils, the
512-position jump, revision 6 exact stems and eight independent questions.

Check the #79 report and plan, #79 reader pins, model files, environment,
COMMON and address tensors, training and writer digests against verified
receipts. Pin the [frozen readers](adapter-stage2-fresh.md) including
calibration, the [training protocol](adapter-stage2-h2.md) and original
[teacher](adapter-stage2.md). Inspect only the needed artifacts. No
historical training, trace replay, scale fitting or development rescoring.

- #79 report SHA256 `fa9f585a8bbe50f18407c56135107f47b866678ed3f38cd1cc60033ffe987dc9`
- Training SHA256 `98f7d7a08227d340aa511681887b72729cc526d6ba614f3e13a7d7bff5561598`
- Training writer SHA256 `f65beb668cd08f9c6a9a1f224062573f89c96e79f879984126a2e68c49cebae8`
- Teacher SHA256 `adb5ffa37651e0483691c50692279631acbd60bfa736dc227879f944c583a0c5`

## Two sequential fits

Use the identical ordered 512 training histories and seed 61 as FC.
Initialize each bridge independently from the first 128 columns of
block 15's attention output projection. Only this 1536 by 128 FP32
matrix trains. At the clean block 26 delimiter h and retrieved v, use
FP32 delta = 0.5345966219902039 × norm(h) × Wv / norm(Wv).
Differentiate through normalization at every step. Reject nonfinite or
degenerate nonzero reads. Zero input bypasses exactly. Cast the delta
to BF16 and add once at that delimiter. Run blocks 27 and 28, final
RMSNorm and head with gradients to the bridge and frozen model weights.
Measure the realized change locally after rounding. Keep KV's original
scale 5.803248501732393.

Run L then L-D. Reset AdamW per fit, betas (0.9, 0.999), epsilon 1e-8,
matrix decay 0.01. Use eight ordered passes of 32 batches, 16 histories
by eight questions per batch, 32,768 labels per fit. At zero-based step
i use 0.0005 × (1 + cos(π (i mod 64) / 64)). Never reset within a fit.
Log LR, CE, alignment, total loss and FP32 bridge gradient norm before
each update. Save final matrices and their hashes. Retain the original
FC256 training log as the H gradient reference.

For L-D only, add mean (1 − cosine similarity) with weight 1 at the
post-final-RMSNorm delimiter in FP32. Cache detached targets once from
the frozen unmodified model on each original training write plus one
suffix ending before the answer. Preserve the position jump with an
explicit causal mask spanning the gap. Verify the concatenated BF16
target bytes against the original C digest above. No teacher on edits,
development, inference or the other fits. Charge the teacher separately.

## One fresh development draw

After plan lock, draw 512 histories with 16 facts using
`_draw(16, i, "dev", Random(f"slrn-s2/90/dev/{i}"))`, i from 0 to 511.
Use the #79 edit and wrong-assignment rules. Reject duplicate unordered
key sets and collisions with the 9,584 prior sets plus all 512 seed-87
sets. Check the latter against #79's key-set digest. Stop on collision.
Shuffle once with Random(91). Preserve 256 adjacent donor pairs.
Pin history, writer, value, target, donor and model hashes before
training. Keep test and confirmation pools sealed.

Score step 256 only, once per arm on the same 4,096 questions.
Recompute causal writes on the edit and wrong assignment. Also rotate
stored values by one with keys fixed, zero memory and swap complete
banks within donor pairs. Keep all six per-question outputs, selected
slots and realized norms. Record full-vocabulary top-1 and mean NLL
in nats against original gold except for edited answers. Strict requires
both original and replacement hits on the changed query (512 trials).
For unchanged questions report earlier and later flips, losses among
initial hits and losses on common initial hits by write order. Flag
increased later flips or common losses versus either reference.

For original, edited, shuffled and bypass, trace the clean path and both
intermediate arms at the delimiter just after injection at 26 and after
27 and 28. Record local change versus bypass, raw head and final-RMSNorm
lens logits for gold, space and strongest other listed value, rival ID,
both gold margins and their paired changes. Track margin gains retained
or lost by block. H and KV share the clean upstream path. Score their
actual final injections separately. Check block 28 lens against actual
L and L-D output. Intermediate probes are descriptive.

Require all clean slots correct, true bypass equal to zero, stock-hook
output and gradient parity on a training batch, identical initial L and
L-D logits, finite nonzero bridge gradients, unchanged frozen tensors,
complete hashes, steps, pairs and traces. Keep failures and partial logs.
Integrity drift or timeout makes the experiment inconclusive.

## Decision fixed before scoring

Use 100,000 common resamples of 256 intact adjacent pairs from NumPy
default_rng(92), int32 indices with replacement, linear quantiles.
For each candidate X in L and L-D use 16 one-sided bounds, 32 total,
tail 0.05/32. All margins below are percentage points.

- Require X minus H lower bounds above −5 clean and −10 strict. These
  are proposed tolerances for upstream processing. They preserve over
  half the clean point advantage and nearly half the strict advantage
  H showed over KV on #79. They do not assert equivalence.
- Require X minus KV lower bounds above zero for both clean and strict,
  plus lower mean clean NLL than KV. Report NLL differences from H.
- For each of four substitutions require X's clean minus substituted
  lower bound above zero and X minus each of H and KV under the same
  substitution to have upper bound below +1. That gives 4 + 8 bounds.
- Require zero earlier flips for X. Report every later collateral flag.
  Check H and KV each beat all four substitutions and have zero earlier
  flips. A failed reference check blocks qualification.

An arm works in this screen only if all its criteria pass. Report each
independently. Show L-D minus L paired clean and strict differences
with descriptive 95% intervals, NLL and collateral. No teacher benefit
claim from which arm passes. If either passes, review propagation and
cost before a separate replication. If neither passes and either clears
all point thresholds but misses a bound, report uncertainty. If both
miss point criteria with healthy references and valid execution,
propose native attention integration next. Preserve all negative rows.
Stop for review in every case. No automatic expansion or sweep.

The fallback would expose the retrieved memory as extra key/value
entries to existing attention heads with native Q and O frozen. First
verify causal and padding masks, memory visibility only at intended
queries, grouped KV head layout, position IDs and RoPE exactly once,
native score scaling and exact masked-out bypass. Include donor and
zero controls. An unmasked zero key can change the softmax denominator.
This fallback is outside this screen.

## GB10 budget

Estimate **3.3–5 GPU minutes**, one offline worker, 600 s hard wall
including startup. Prior measurements gave 80.7 s for 32 teacher batches
(1,180,800 real positions), 18.5 s to cache training, 13.5 s for half
this dev count, and 0.052–0.061 s per initial late update. Budget
25–40 s for setup, 45–65 s for features, 80–95 s for teacher targets,
25–40 s for 512 steps and 25–55 s for scoring, traces and receipts.
These components give roughly 200–295 s.

Time representative cache, teacher, gradient, scoring and trace work
on training inputs before committing the full budget. Retain useful
cache and teacher batches. No disposable optimizer steps. Project the
remaining work with 25% margin, recheck with measured early retained
updates and stop if it cannot fit. Record wall time, CUDA peak memory,
per-phase costs and hashes for independent recount.
