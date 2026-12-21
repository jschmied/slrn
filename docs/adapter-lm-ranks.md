# Stage 1 · frozen rank and answer preference diagnostic

The [LM screen](adapter-lm-read.md) failed both scoring spaces on every
head. Its deranged state still favored the reassigned answer over the
old one on 69–74% of eligible questions with half credit for ties.
Meanwhile the ten most frequent predictions of each head occupied
72–78% of its restricted outputs. This development-only analysis asks
whether the target often ranks near the top and whether removing a
fixed calibration mean reveals assignment-sensitive predictions.

**No optimization or model selection.** Keep the layer-14 writer, C,
centered value heads, scales, W and backbone frozen. This command can
only return `stop_for_review`. It cannot open the word-order run, test
or confirmation. Keep all earlier receipts.

## Locked measurements

1. Verify the prior screen at `62f8af0` with SHA-256
   `e38b7134600a8206db43477cba4b742b0f293a6ccb67a877c73f41d89b3be198`,
   its 20 hashed files, plan, completed record and preflight reference.
   Require the same old source, environment, manifests, tokenizer, device
   and earlier input pins. Regenerate the prior CPU plan. Only calibration
   and exact-stem dev enter model evaluation.
2. For each head, use its normal original memory to score 64 calibration
   histories × eight independent queries. Gather the 512 answer logits
   in fixed list order. Compute the per-word arithmetic mean in FP64 over
   the 512 rows, without labels. Save and hash all three calibration
   arrays and offsets before dev model execution.
3. Reproduce the shared off pass and each head's original, donor
   (`shuffle`), deranged (`wrong`) and edited predictions. Require exact
   indexed equality with the saved raw top IDs and losses, including
   wrong-original losses. Recompute the original dual gates, foil groups
   and binding contrasts. Seal these results before the last three
   passes, which substitute direct target V through the same W. Require
   identical privileged receipts. Never use these privileged inputs
   during ordinary prediction.
4. Subtract the same head-specific vector from every restricted row,
   including that head's copy of off, donor, wrong, edited and direct.
   No temperature, label-dependent offset, development centering or
   tuning. Full-vocabulary ranks and probabilities stay raw. The two
   logits used to compare y and z are part of both score spaces, so raw
   two-answer preferences coincide.
5. The primary target is the original y except for wrong (the reassigned
   z) and edited (the edited assignment). Rank is one-based, higher score
   first, then lower index within the score space. This agrees with
   argmax even under BF16 ties. Report counts at 1, 5 and 20, median and
   mean rank, MRR, target tie count, target minus strongest rival, mean
   target probability, NLL and prediction concentration. For original,
   wrong and direct also rank among the distinct values in the history,
   split by single versus repeated targets. This last analysis uses
   history labels only after scoring. It never filters a prediction.
6. For original and deranged states read the y and z logits under
   **both** assignments. Exclude the eight accidental equal labels.
   The 3 × 3 switch table has original-state rows [y wins, tie, z wins]
   and deranged-state columns [z wins, tie, y wins]. Top left counts
   both strictly correct and bottom right both strictly reversed.
   Half credit applies only to each direction's separate preference
   statistic. Report all ties. Compare wrong and correct memory on y
   for the same-label NLL gap. Scoring z against wrong memory measures
   reassigned recall.
7. Keep the 256 donor pairs together for 10,000 percentile resamples,
   seed 65, with two-sided 95% descriptive intervals. Recompute masked
   denominators on each draw. Pair adjusted minus raw hit rates and
   raw minus adjusted ranks so positive means better. Include changes
   in accuracy gains over off and donor, strict switches and collateral
   flips. A positive collateral change means more damage. The prior
   one-sided pass tests remain in the replay receipt only.

## Run on an idle GB10

Use the original pinned environment, cached snapshot and run root.
Reserve 200 MB for compact artifacts and logs. Allow 3–5 minutes.
The worker limit is 600 seconds including planning. This estimate uses
the prior 76.5 s plan, 25.6 s for lower features and about 59 s of upper
passes, plus staging, reductions, compression and checks.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.lm_ranks --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --out "$RUN2/lm-ranks"
```

Use a fresh output directory and keep stdout and stderr separately.
Expect exit zero, printed `stop_for_review` and SHA-256 of `report.json`.
Keep `plan.json`, `completed.json`, `report.json`, `progress.jsonl`,
`worker-stack.log` and any interruption evidence. Require no
`interrupted.json` for success. Check the five artifact hashes in `files`.

| Artifact | Contents |
|---|---|
| `calibration.npz` | Per-head FP32 logits [64,8,512] and FP64 `<head>/offset` |
| `model.npz` | Indices, labels, list token IDs, shared off and four conditions per head |
| `replay.json` | Frozen probe drift, matrix errors and both original gates |
| `direct.npz` | Three privileged conditions scored last |
| `ranks.npz` | Index and `<head>/<restricted or adjusted>/<condition>/<rank or top>` arrays |

For each model or direct key (`off` or `<head>/<condition>`), `logits`
holds [512,8,512] restricted scores. `log_z`, `top`, `rank`, `ties` and
`rival` are full-vocabulary statistics for the same forward. No full
logit dumps. Load NPZs with `allow_pickle=False`. To recount, pass the
union of model and direct arrays and the calibration dictionary to
`slrn.adapter.lm_ranks.metrics.summarize(data, calibration, indexed)`
with an empty dictionary for `indexed`. Compare its return value with
`report.arms` and its indexed outputs with `ranks.npz` apart from `index`.

Expect `updates=0`, `calibration_questions=512`, `questions=4096`,
`changed=4088` and true `diagnostic_only`, `frozen`, `offsets_sealed`,
`indexed_replay`, `gates_reproduced`. Check elapsed time, memory, artifact
bytes and journal ordering. Inspect each head's `restricted`, `full`,
`adjusted` and `paired` entries. A rise in correct and reassigned ranks
relative to controls would motivate investigating answer preferences.
Weak direct ranks would leave projection training and decoder capacity
open. Adjusted results are exploratory and cannot change the prior gates.
