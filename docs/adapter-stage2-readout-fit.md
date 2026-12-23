# Stage 2 · Does fitting the readout to independent writes help?

Register on `ccbc2ad8953ab62d38e6e58e2c6d40f78522c7c6` before drawing,
coding, fitting or scoring. One Track A development comparison. The
[moment study](adapter-stage2-writer-moments.md) found that a global
shift recovered much of L's deficit. Test whether a small supervised
readout refit on independent values improves on that cheap correction,
and use an equally trained contextual copy to control for extra updates.
L is primary. Report H and KV alongside it without reader selection.
The composition experiments remain parked.

## Admission and separation

Require the completed moment report SHA256
`3aec2e3956d478c2325864a4b0d15dd32a2cd7313f8336a079f63879326a8124`,
its plan, source pins, linked files, calibration seal and parent chain
through the writer, readers, address probes and text model. Verify the
ledger extension through the combined and component manifests using
their pinned receipts, including #95 report SHA256
`97ff252e87b6da2d48fb5e78fd68a8790605ee956c538fa8118ca7d64db8731d`.
No historical examples, activations, calibration statistics or scores
enter the new fit or evaluation. Keep the existing frozen COMMON
centering and reader constants. No Track B model calls.

Reconstruct the exclusion ledger through seed 123. Require 16,976
distinct unordered key sets and sorted digest
`6c5bbbf4e7ea44739026fd93ce90d6a19da7b8e460ae483216b602f1824882cc`.
Draw exactly two panels with the revision 6 renderer. For indices
i = 0 through 255 in each panel use the following generators.

| Panel | Draw | Processing order |
| --- | --- | --- |
| Fit | `_draw(16, i, "train", Random(f"slrn-s2/128/train/{i}"))` | Increasing i |
| Evaluation | `_draw(16, i, "dev", Random(f"slrn-s2/129/dev/{i}"))` | Shuffle indices once with Random(130) |

Use split plus index for identity. Require 17,488 distinct sets after
both panels. Reject reuse within or across panels or with any prior
ledger entry. Require disjoint train and dev name pools, zero shared
names, keys, rendered stems, complete records and question token
sequences across the two panels. Relations and the 512 answer tokens
are shared by design. Report counts and label coverage. Use only the
train pool for fitting and estimating means. Test and confirmation
stay sealed. No replacement on collision or exclusion of hard cases.

Seal both manifests, order, model and source hashes before fitting.
Only input construction and disjointness checks can inspect the new
dev panel before the fit seal. No dev forward pass, early stopping,
choice of checkpoint, hyperparameter search or reader recalibration.

## Common frozen path

Use the moment study's offline GB10 environment and BF16 SDPA
Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
Keep the tokenizer, 16 records, both foils, 512-position jump, eight
isolated questions and two questions per physical quarter. Work in
batches of 16 backgrounds. Use short histories only. Right pad A and
all 16 I passes with zeros to the same batch maximum short write
length, positions starting at zero. Retain all 16 rows in their
original physical order.

- A writes the original 16-record context. I writes each complete
  record with the common header alone as in #92. Keep the original
  causal tap, normalization, COMMON projection, centering and BF16
  storage. Require first-record equality on every background.
- Make one isolated pre-value key bank and one clean suffix path per
  background for all arms. Use decoded BF16 keys, FP32 dots and the
  first maximum, then gather the actual stored value. No target slots
  in retrieval or substitution of the correct row on a miss. All
  readers share this choice. Keep 16 pairs of 128-component BF16
  keys and values, 8,192 bytes per active bank.
- Compute two global 128-component FP64 means over every decoded
  train bank row in background then slot order (4,096 rows per bank).
  M transforms I by (I − mean_I) + mean_A in NumPy FP64, then casts
  through FP32 to contiguous BF16 once, before gathering. Use the same
  two vectors for every reader and every evaluation history. No
  per-history mean, scaling or paired A information at evaluation.
  The means cost 2,048 shared bytes. Rebuild them from saved training
  banks and seal them before any optimizer step.

## Six matched projection fits

At each site keep F, the original frozen reader. Make two independent
copies of that site's pinned matrix. Fit one on raw A inputs and
the other on raw I inputs. These are warm starts from the same
weights within site. The experiment measures adaptation at a fixed
budget. Reuse the exact #93 reader
artifacts identified by `stage2_replication.protocol.PINS`.

| Reader | Intervention | Fixed multiplier |
| --- | --- | --- |
| L | After block 26, then frozen blocks 27–28, final RMSNorm and head | Relative 0.5345966219902039 |
| H | After final RMSNorm, diagnostic | Relative 0.5345966219902039 |
| KV | Original COMMON-H2 site after final RMSNorm | Linear 5.803248501732393 |

For L and H add ratio × norm(clean) × Wv / norm(Wv) at the clean
delimiter. Differentiate through the normalization. For KV add
scale × Wv. Cast the delta to BF16 and add once. Zero input bypasses
exactly. Reject degenerate nonzero reads. Changing the fitted KV copy
leaves the original KV reference untouched.

Only W, a bias-free 1,536 × 128 FP32 matrix, learns. That is 196,608
parameters (786,432 bytes) per fit and 1,179,648 fitted entries over
six saved matrices. One active fit at a time. No other trainable
parameters, adapters, teacher, alignment loss or changes to writing,
addressing, scales or backbone. Preserve all original checkpoints.

Cache detached training prefixes, actual gathered signals and labels
once. Fit L on A then I, H on A then I, KV on A then I. Reset seed
131 and AdamW for each copy. Use betas (0.9, 0.999), epsilon 1e-8,
weight decay 0.01, no clipping. Minimize mean full-vocabulary next-token
cross-entropy on the train answers. Use four identical passes over
16 ordered batches of 128 questions. At zero-based step i = 0…63,
use LR 0.0005 × (1 + cos(π i / 64)). Never reset within a fit.
This gives 64 updates and 8,192 label presentations per fit from
2,048 distinct question rows, 384 updates and 49,152 presentations
total. No additional optimizer steps for checks. Record every batch
index, LR, loss, gradient norm and elapsed time. Reject nonfinite or
zero gradient norms and nonfinite weights. Report mean loss by pass.

Verify exact initial weight equality and first-batch logit parity
with F on both training inputs before each fit. Check disjoint
storage and optimizer scope. Keep frozen weights
and cached inputs unchanged. Save each final FP32 matrix in a separate
safetensors file, reload and verify its hash and exact tensor values.
Seal training receipts, means, six final weights and all logs before
dev execution. Freeze all six copies. No subsequent updates.

## Crossed evaluation

Use every combination below at each site. A cell label gives the
training source first and evaluation input second.

| Projection | Contextual A | Independent I | Mean-corrected M |
| --- | --- | --- | --- |
| Frozen F | F/A | F/I | F/M |
| Fit on A | A/A | A/I | A/M |
| Fit on I | I/A | I/I | I/M |

Use FP32 full-vocabulary logits, first maximum by token ID, and
natural-log NLL. Score in reader order L, H, KV, then table row and column order.
Use the same 256 fresh backgrounds for all 27 cells. That gives
2,048 full-vocabulary predictions per cell and 55,296 in total.
Report top-1 hits and NLL overall, by physical quarter, on slot zero
and on correct lookups. Keep all questions in the main comparisons.
Record paired gains, losses and changed misses for simple differences.
Report realized injection norm ratios and matrix displacement from F.
Report per-site prior budgets separately. Only the added cost is matched.

## Decisions fixed in advance

Primary contrast is **I/I − F/M for L overall**, the practical choice
between supervised adaptation on raw independent values and the
training-only offset. Positive changes are gains in hit percentage
points. Use these ten contrasts for each reader.

| Contrast | Interpretation |
| --- | --- |
| F/A − F/I | Frozen contextual advantage |
| F/M − F/I | Benefit of training-only mean correction |
| I/I − F/I | Gain over the untouched independent baseline |
| I/I − F/M | Gain over the corrected frozen baseline |
| A/A − F/A | Effect of extra training on contextual values |
| A/I − F/I | Transfer of contextual training to independent values |
| I/I − A/I | Matched training advantage on independent input |
| I/A − A/A | Transfer cost or benefit on contextual input |
| (I/I − A/I) − (I/A − A/A) | Training source by evaluation input interaction |
| I/I − A/A | Remaining difference between equally adapted readers |

Compute per-question differences, then within-background means for
overall, early (slots 0–3), late (12–15), and late minus early.
Early and late each contain 512 questions per cell. Use one shared
NumPy default_rng(132) draw of 100,000 × 256 int32 indices with
replacement, resampling whole backgrounds. Use linear percentile
intervals with Bonferroni tails 0.05/240 over 120 hit contrasts.
Give descriptive paired 95% intervals for cell accuracies, NLL and
NLL differences. Intervals condition on one training panel and seed.

Call a gain or loss only if its adjusted interval excludes zero.
Require positive lower bounds for I/I − F/M, I/I − F/I and I/I − A/I
in the same reader and subset to claim that independent adaptation
beats both frozen alternatives and the equal-update control. Require
a positive interaction separately to claim input-specific benefit.
Report contextual harm explicitly. A late-minus-early difference
measures change only. An unresolved interval cannot establish parity
or a capacity ceiling. H and KV cannot rescue the primary L result.

## Controls, budget and private handoff

Verify original A against an independent rewrite and I against reverse
record processing on the first batch of each split. Check clean prefixes,
zero versus bypass, all lookup dots, first maxima, BF16 gathers and
reader input bindings. Check all nine projections for zero bypass
on the first dev batch. Reproduce every M row from the sealed train
means, including unused rows. Save raw banks, masks or lengths, slots,
targets, queries, inputs, selected signals, prefix and logit hashes,
top IDs, ties, margins, NLL and norm changes. Recount from saved
arrays. Report wrong slots in either split and withhold attribution
if any occur. Mark drift, bad controls or incomplete work inconclusive.

One idle offline GB10. **600 seconds wall time** from parent start
through admission, fitting, evaluation, recount and output. Budget
up to 15 synchronized GPU seconds per 64-step fit, 90 in aggregate.
Measure each optimizer loop with CUDA synchronization before and
after, including forward, backward and optimizer work. Record CUDA
event elapsed time and synchronized wall time. Enforce the per-fit allocation on
synchronized wall time, checking at each step. Charge feature creation and scoring separately
inside the same parent deadline.

The earlier L fit took 12.91 s for 256 cached steps. The moment study
took about 9 s per calibration batch and 11 s per scored batch with
long padding. Here allow 12 s per train batch, 14 s per scored batch,
90 s for fits and 90 s for admission, controls, checks and output.
That totals 596 s before savings from short padding. These estimates
are planning figures. After each training batch project remaining
cache work at the larger of first and running mean batch time, plus
90 s for fits, 224 s for evaluation and 60 s for controls and output.
During fitting reserve 15 s per unfinished fit plus 284 s. Recheck
after each completed fit. Stop if the projected work exceeds the
remaining parent time. After each dev batch require 1.25 ×
(remaining dev batches × larger of first and running mean batch
seconds + 45 s) to fit. Record all decisions and peak memory.
On interruption keep partial evidence and stop. No smaller fallback.

Return the manifest, plan, parent and source pins, split audit, raw
arrays, train and fit seals, six matrices, step logs, control receipts,
timings, report, completion or interruption, stdout, stderr and exit
code privately. Stop for review on every outcome.
