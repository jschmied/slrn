# Stage 2 · Frozen replication of the block 26 screen

**Plan before generation.** Base after #80 is
`169145b47b202e2a32176083ed44c027d8e901b0`.
L is primary because it needs no teacher. L-D is the prespecified
secondary reader. Keep both in the same 32-bound family. Ask whether both [intermediate readers](adapter-stage2-intermediate.md)
retain their registered performance on an independent development draw.
Keep the screen separate. No pooled decision or claim across training seeds.

## Frozen inputs

Pin the block 26 report and the following weight files by SHA256.

| Artifact | SHA256 |
| --- | --- |
| Intermediate report | `2adedfe90b0ba52321f45fe84e09c50eb8f8ba4ce1731312fb1fa6c5affdd01b` |
| L | `322651bc62346038b761fcd9a53d1143a2f2062ccfe080f853d842cd23ebc27b` |
| L-D | `e1ecaf1534183836ef2a1a46e3fdfbc57cb29cb30c4384550bc35f77c2a78dc3` |
| H (FC256) | `ab11ac5e3f2e15940d1596b287a80d5c1dac93a15dc25defc30a5dccdf3ac3d8` |
| KV (COMMON-H2) | `d7c4ceeaef5448666c81591768d7b67bcf0b38faa66636eae1faca7ca8e65beb` |

Verify the intermediate plan, completion and linked receipts. Check
model, tokenizer, libraries, COMMON and address tensor identities. Load
only required frozen tensors. No fitting, teacher calls, recalibration,
historical scoring or checkpoint selection. Use frozen Qwen2.5-1.5B,
COMMON writes, isolated addresses, 16 explicit BF16 KV rows and hard
lookup. L and L-D inject once after block 26 at local ratio
0.5345966219902039. H applies that ratio after final RMSNorm. KV retains
scale 5.803248501732393. H and KV remain diagnostic references.

Use 512 new 16-fact histories, eight isolated revision 6 questions each.
Draw once with `_draw(16, i, "dev", Random(f"slrn-s2/93/dev/{i}"))`
for i from 0 to 511. Preserve both foils, 512-position jump, edit and
wrong-assignment rules. Reject repeated unordered key sets and overlap
with the 10,608 prior sets. Verify the 10,096 exclusions from the screen
and the 512 seed-90 sets against its plan before union. Stop on any
collision. Individual keys may recur. Shuffle once with Random(94).
Keep 256 adjacent donor pairs intact. Pin ordered history, isolated
writer, target, donor, value and model hashes before scoring. Leave
test and confirmation pools sealed.

## Repeat the same decision

One pass at the frozen weights. Keep the original, edit, wrong assignment,
one-row value rotation, zero and swapped-bank conditions. Record all
slots, per-question full-vocabulary predictions, NLL, logits, margins and
local relative norms. Recompute the full causal write for edit and wrong
assignment. Score controls against original gold. Strict means correct
both before and after the edit on the changed query. Report earlier and
later flips and losses on initial hits and pairwise common hits. Keep
the L-D versus H later-loss flag visible even if it reverses. Flag any
higher later flips or common losses versus either reference.

Use 100,000 common resamples of 256 intact adjacent pairs from NumPy
default_rng(95), int32 indices with replacement, linear quantiles and
one-sided tail 0.05/32. Report all bounds and signed point differences.
For each X in L and L-D apply the same 16 bounds as the screen.

- X minus H lower bounds must exceed −5 percentage points clean and
  −10 strict. X minus KV lower bounds must exceed zero on both.
- X minus each of its four substitutions must have lower bound above
  zero on clean hits. For each substitution, X minus each reference
  under that substitution must have upper bound below +1 point.
- Also require mean clean NLL below KV and zero earlier flips for X.
  Each reference must beat all its substitutions and have zero earlier
  flips. Failed references block both qualifications.

Report L-D minus L clean and strict with descriptive paired 95% intervals,
NLL and collateral. No teacher effect claim from qualifying separately.
Record the cost of the original teacher only as historical context.

Repeat the registered raw and final-RMSNorm probes at 26, 27 and 28.
For original versus shuffled report the paired gold-minus-best-other-value
margin gap at each block, its change from 26 to 28 and a descriptive
paired 95% interval using the same resamples. Also give bypass-relative
changes and space margins. A larger final gap supports stronger separation
under the probe. No mechanistic gate or claim of causal necessity.

## Disposition and budget

Report the decision independently for each reader. Passing all criteria
replicates that frozen reader on fresh development histories. Distinguish
point misses from insufficient precision. If L replicates, propose it as
the first composition reader. If only L-D
replicates, review its collateral and cost before a composition experiment.
If neither replicates, inspect reference health, error types and bounds
before advancing. Retain the original screen and every negative result.
Stop for review on every outcome.

Require 4,096 correct clean slots, zero equal to bypass, final lens
agreement, unchanged parameters, complete pairs and traces, finite
scores and a successful archive recount. Any integrity failure or
interruption is inconclusive. Keep partial evidence. Return the plan,
report, completion, arrays, hashes, progress, stdout, stderr and exit code.

Estimate **90–150 GB10 seconds**. The first run used 33.3 s for dev
features and 29.7 s for scoring and tracing. Allow for setup, recount and
I/O. Use a single offline worker with a 600 s hard wall including startup.
Retain the first measured 16 histories. Require 1.25 × (31 × first-batch
seconds + 30 s) to fit in the remaining budget. Stop for review after this one
pass.
