# Stage 2 · Frozen H2 confirmation on fresh development histories

**One question.** Do the fixed-norm cyclic weights at step 256 retain
their clean and strict advantages over both native cyclic and frozen KV
on a disjoint sample from the same development generator? The previous
[H2 screen](adapter-stage2-h2.md) used its development set four times.
This plan on `05b91bc` fixes the sample and comparisons before generation.
No fitting, recalibration, checkpoint selection or new residual arm.

## Frozen readers

Verify the previous receipts through `507beaa`. Load only FC256, NC256
and COMMON-H2 KV for scoring. Keep the same frozen Qwen2.5-1.5B,
COMMON writer, 16-row BF16 hard lookup and single BF16 delimiter
addition after final RMSNorm. Use the saved calibration ratio
0.5345966219902039 for FC and native scale 5.803248501732393 for NC
and KV. Verify these SHA256 digests.

- H2 report `a0e7e350545eecdcc7d9ce78c8c6977f2fb8cec7fed82975cd2cd538f11a090a`
- FC256 `ab11ac5e3f2e15940d1596b287a80d5c1dac93a15dc25defc30a5dccdf3ac3d8`
- NC256 `cb7dab9ef8ec5f5b1785e7599b4b60b2eedcb77f52fd0f214e2ea91fcfc7e157`
- KV `d7c4ceeaef5448666c81591768d7b67bcf0b38faa66636eae1faca7ca8e65beb`
- Calibration `280529f29a8f15bf83e09f313dbbd0cbcd45888d2fa19859a50287bc4cc7bbd9`

## Histories and measurements

Use exactly 512 histories of 16 facts and eight questions, 4096 questions
total. Generate indices 0 through 511 once with
`_draw(16, i, "dev", Random(f"slrn-s2/87/dev/{i}"))`. Keep the revision 6
renderer, Stage 2 case construction, isolated writers and original edit
and wrong-assignment rules. Shuffle once with `Random(88)`. Preserve
256 adjacent history pairs as donors and bootstrap units.

Check unordered key sets for duplicate histories within this draw and
against earlier histories. Include Stage 0/1 development, P3 load study,
Stage 2 seed 85 development, Stage 1 through its extended training prefix,
calibration and probes, and Stage 2 train and calibration. Individual
keys and vocabulary can recur. Stop on any collision without replacement.
Do not sample the test or confirmation pools. Record ordered history,
writer, target, donor and model digests before scoring.

Keep original, edited, wrong-assignment, shuffled-value, zero and
other-history predictions with the same full-vocabulary and margin
probes as H2. Verify clean slot identity, zero versus bypass, immutable
parameters and complete pair coverage. Record per-question slots,
scores and realized relative norms. Strict requires both original and
edited hits on the changed query. For unchanged queries split flips
and initially correct losses by earlier versus later write order.
Include later losses on common initial hits for each FC comparison.

## Decision and budget

Use 100,000 common paired bootstrap draws with NumPy default_rng(89),
drawing 256 pair indices per replicate with replacement as int32.
Use linear quantiles and tail 0.05/12. For FC256 minus each of NC256
and KV require all of the following.

- Clean and strict hit rates each have a one-sided lower bound strictly
  above zero. There are four lower bounds.
- For each of wrong, shuffled, zero and other-history hit rates against
  original gold, the upper bound is strictly below +1 percentage point.
  There are eight upper bounds.
- FC clean mean cross-entropy is lower than the comparator's.

Also require each reader to beat each of its four substitutions on clean
hits and all three to have zero earlier flips. Report every bound, check
and later collateral count. Flag increased later flips or common-hit
losses for review. These are diagnostics outside the twelve bounds.

One offline GB10 pass, estimated 2–4 minutes. Cap the entire worker at
600 seconds including setup. Retain the first 16 histories and require
the projected remaining work plus a 25% margin to fit. Preserve partial
evidence on error. A broken audit or interrupted run is inconclusive.
A completed comparison missing any requirement fails. Stop for review
on every outcome. No switching rows or drawing another sample. A pass
supports only this H2 comparison on fresh development histories.
A residual-site fit and any multi-fact or paraphrase evaluation remain
separate decisions.
