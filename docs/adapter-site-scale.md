# Stage 1 · Does the direct-value interface transfer across histories?

The [direct-value panel](adapter-direct-panel.md) found that a later
injection or a larger scale helped fit one batch. The three longer
runs improved development recall, but their online losses average over
different weights. **Score each final projection on both the full
training set and dev.** If the frozen projection recovers most training
answers and few dev answers, investigate transfer. Weak results on both
sets leave optimization and value readability open.

## Fixed design

Use the verified panel at `c130b0b` with report SHA-256
`c37e6e4f0d6b286a0ad74c549a88e827ab14d091235b0def298c956c7e1811c7`.
The four cells below apply independently to GADD, GDELTA and COMMON.
Keep the existing privileged slot and the same centered contextual
value after block 14 in every cell. Only the linear projection learns.

| Cell | Injection | Initial ratio | Projection |
|---|---|---|---|
| M1 | After block 14 | Prior calibrated ratio for this head | Replay stored step 236 |
| M2 | After block 14 | Twice M1 | Fresh fit |
| H1 | After final RMSNorm | Match M1 locally | Fresh fit |
| H2 | After final RMSNorm | Twice H1 | Fresh fit |

Measure the ratio of the additive delta norm to the clean delimiter
norm over all 512 calibration questions. For H, use the copied W to
match the M ratio locally before applying the multiplier. Freeze the
scalar and log the realized ratios and BF16 unchanged fractions. Moving
to H removes the suffix blocks and normalization from the response to
the injection, leaving a frozen linear vocabulary head with a cue-dependent
offset. This comparison cannot identify a particular suppressing layer.

- Verify all parent hashes and shared metadata. Reproduce the off
  arrays and all three M1 final original, donor, wrong and edited dev
  arrays byte for byte before fitting. Reuse indexed M1 checkpoints.
- Reset copied W, seed 61 and AdamW each time. Use the same FP32 bridge,
  single BF16 addition, two ordered passes of 118 batches of 128 answers
  and one 236-step cosine schedule as the parent. Verify each cached path
  against a stock hook. Check labels, bypass, zero input, untouched
  earlier positions and relative gradient error at most 1e-4.
- Score original dev at steps 118, 220 and 236. At 236 also swap
  adjacent donor value banks, derange assignments and edit one label
  per history. Reload each saved W and freeze it for final scoring.
  Evaluate all 12 frozen projections on the same 15,104 original
  training questions, including the three archived baselines.
- The 512 dev histories have informed earlier designs. Keep all cells
  and stop for review. No selection, ridge input, fresh histories,
  paraphrases, test or confirmation in this diagnostic.

## Read the results

Primary endpoints are unadjusted full-vocabulary top-1 and NLL.
Report restricted results separately. For each head compute M2−M1,
H1−M1, H2−H1, H2−M2 and the interaction (H2−H1)−(M2−M1).
Apply coefficients to question-level accuracy, negative NLL and
negative rank before resampling. Use 10,000 shared draws of 256 intact
adjacent dev history pairs with seed 65 for descriptive 95% percentile
intervals. Each masked comparison resamples numerator and denominator
together. Never pool heads. Positive interaction means doubling helps
more at H for that endpoint.

Call a dev benefit only if both full accuracy gain and NLL reduction
intervals are above zero. Check ranks and log list mass for loss-only
changes. Report adverse controls even when both primary metrics improve.
Inspect 236 versus 220 separately. A small late change under cosine
decay cannot establish convergence. Training summaries include the
first and last 59 batches to expose order effects. Positive gaps favor
training, using train minus dev accuracy and dev minus train NLL.

Report both exact answers under original and wrong assignments
separately from correct two-label preference switches on 4,088 changed
targets. Check strict success on the 512 edited questions and top-ID
flips on 3,584 unchanged targets. Split flips into 1,774 before and
1,810 after the edited write. Earlier scores must be invariant. For
later flips, distinguish lost hits, gained hits and changes between two
misses. Increased collateral or donor hits and weaker strict or switch
performance deserve attention. These are contextual re-encodings.

## Command and receipts

Use the pinned offline environment, one idle GB10 and the same run
root as the previous diagnostics. Keep all earlier receipts, including
the 17 direct-panel NPZs. Use a fresh output directory and retain both
logs. Estimated runtime is 11–13 minutes, extrapolating H costs from
the small fits. The worker has a 1,500 s deadline. The 54 new dev list
arrays occupy 432 MiB before compression. Compact training readouts
avoid retaining dense training logits.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.site_scale --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --out "$RUN2/site-scale" >"$RUN2/site-scale.out" 2>"$RUN2/site-scale.log"
```

1. Check exit zero, printed `stop_for_review` and SHA-256 of
   `report.json`. Inspect `progress.jsonl`, `worker-stack.log`,
   `plan.json`, `completed.json` and their recorded hashes. A successful
   run has no `interrupted.json`. Preserve incomplete attempts separately.
2. Expect `diagnostic_only`, `baseline_verified` and `frozen` true.
   Verify `panel_sha256`, the earlier pins and source hashes. Check
   `replay_sha256` against C-order array bytes. The baseline event
   follows 13 dev passes and precedes any training. Count nine fits,
   `updates=2124`, `dev_passes=67`, `train_passes=12`, three recounts
   and worker exit 0. Check `questions=4096`, `changed=4088`,
   `train_questions=15104`, `calibration_questions=512`, `total_s`,
   `cache_bytes`, `head_hidden_bytes` and peak memory. Fit seconds
   include the two intermediate dev scores.
3. Check all 40 hashes in `files` and `artifact_bytes` below 600 MiB.
   Expect shared `train.npz`, 12 `<head>-<cell>-train.npz` files and,
   for each of the nine new fits, JSONL, safetensors and NPZ with
   stem `<head>-<cell>`. Inspect the 12 `fits` entries. M1 has
   `steps=0`, `source_steps=236` and the prior weight digest.
   Each new fit has 236 rows, batches 0–117 repeated twice, a single
   FP32 weight matrix, calibration, checks and matched loss reductions.
4. Load with `allow_pickle=False`. Each new dev archive has the index
   and six arrays per key for 118, 220, 236, shuffle, wrong and edited.
   Each train archive has the index, target logit and both spaces'
   top token IDs, ranks and log normalizers. Restricted ties follow
   word-list order. Stored train top IDs in both spaces use vocabulary IDs.
5. For each head call `slrn.adapter.site_scale.metrics.recount(shared,
   train_meta, dev, train)` with dictionaries from the parent dev NPZ,
   new train metadata and four per-cell archive dictionaries per split.
   Use the parent's per-head NPZ for M1 dev. Compare against
   `results[head]` allowing reduction roundoff. Check `cells` for train
   summaries, dev conditions, gaps, controls and late comparisons.
   Check `contrasts` for all five paired changes in both spaces.
   Switch and log list mass contrasts appear once under `full`.
