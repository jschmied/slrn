# Stage 1 · Can the fixed H2 projection use the ridge read?

The [site by scale comparison](adapter-site-scale.md) used the known
query slot to gather each contextual value. At H2, GADD, GDELTA and
COMMON recovered 2151, 2078 and 2544 full-vocabulary answers out of
4096 on dev. Training accuracy was 10.41, 9.79 and 11.08 percentage
points higher. How much survives when the query must retrieve the
value through the frozen address projection?

H2 was chosen after seeing these development results. Keep every head
and every cell. This diagnostic stops for review with no selection.
Test and confirmation stay sealed.

## Cross training and evaluation inputs

The first letter names the signal used to fit the projection W. The
second letter names the signal used for frozen evaluation.

| Cell | W | Evaluation | Question |
|---|---|---|---|
| DD | Archived H2 | Direct | Can we reproduce the baseline exactly? |
| DR | Archived H2 | Ridge | How much does substitution change recall? |
| RD | New ridge fit | Direct | Does training on ridge transfer back? |
| RR | New ridge fit | Ridge | How much does matched training recover? |

Keep the head-specific H2 scalar fixed across all four cells. Inject
once in BF16 at the delimiter after final RMSNorm, before the frozen
vocabulary head. D gathers the centered value at the known slot. R
uses the recipient query q and the shared state
`S = (17/16) Cᵀ (CCᵀ + I/16)⁻¹ U`. C contains the 16 isolated
pre-value keys and U the centered contextual value rows. Use the same
FP32 Cholesky solve and frozen supervised address projection. The R
path receives qS without a slot, classifier score or direct fallback.
It still requires known writes, a second lower-model pass and a batch
state rebuild. These results cannot establish streaming, persistent
edits or memory savings.

1. Pin the site-scale report from `dd9891c`, SHA-256
   `3cb10750adae430163cee81a1165c417f8fb644ab2135bf7cda1c9b17893d84c`,
   plus its ancestors. Regenerate only original train, calibration
   and dev plans. Check all three writer records, shared indices,
   off scores, frozen classifier anchor, reset, permutation and FP64
   dev expansion. Reload all three H2 projections. Verify the exact
   bytes of each DD final dev condition and compact train readout.
   Reuse the archived DD intermediate scores.
2. Finish all frozen DR evaluations before fitting. For each archived W
   measure calibration norms, signal and delta cosines, unchanged BF16
   fractions and the effective target coefficients. As a secondary
   check, multiply the DR scalar by the ratio of DD to DR additive
   norms over the 512 calibration questions. Score original dev once
   and restore the primary scalar. This tests magnitude sensitivity.
   Any residual can also reflect direction or interference.
3. Fit one fresh copied FP32 linear W per head on R, in GADD, GDELTA,
   COMMON order. Reset seed 61 and AdamW each time. Use two identical
   passes of 118 batches with 128 answers per update and one 236-step
   cosine. Verify stock-hook logits and gradients, labels, bypass,
   earlier positions and frozen parameters. Record RR dev at 118 and
   220. Reload and freeze step 236 for RD and RR. With each direct
   and ridge W require zero-state R to reproduce off exactly.
4. For every endpoint score 15104 original train questions and 4096
   dev questions. On dev include donor, wrong and edited histories.
   Swap adjacent value banks before D gathering and complete states
   before R reading. Keep the recipient slots or queries.

## Reading the results

Use full-vocabulary top-1 and NLL first. Also inspect 512-way ranks,
tails, margins, log list mass, train halves and gaps. Positive gaps
favor training, using train minus dev accuracy and dev minus train NLL.
Report both-exact assignment hits and directional preference switches
on 4088 changed questions. Strict edits require both correct answers
on 512 edits. Split 3584 unchanged questions by write position, 1774
earlier and 1810 later. Check earlier value rows and require invariant
earlier D scores. A ridge state can mix later writes into earlier
answers. Report those R flips separately, including lost hits, gained
hits and changed misses on each side.

Compute DR−DD for substitution, RR−DR for recovery, RD−DD for transfer,
(RR−DR)−(RD−DD) for differential training benefit and RR−DD for the
remaining end-to-end difference. Subtract within question before
drawing 10000 shared bootstrap samples of 256 intact adjacent history
pairs with seed 65. Resample masked numerators and denominators together.
Use descriptive 95% percentile intervals. Describe a gain only when
both full accuracy gain and NLL reduction intervals clear zero. A
crossing interval leaves the direction uncertain. Check adverse donor,
edit and assignment results even with a primary gain. Keep the DR
norm sensitivity and DD and RR step 236 versus 220 changes separate.

## Command and receipts

Use the pinned offline environment and a fresh output directory. Keep
both external logs and all previous inputs. Allow about 5–7 minutes on
an idle GB10. Queue contention may extend runtime. One sequential
worker has a 900 s deadline. The 45 new dev list arrays occupy 360 MiB
before compression. Total hashed artifacts must stay below 600 MiB.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.h2_ridge --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --direct-fit "$RUN2/direct-fit" --direct-panel "$RUN2/direct-panel" \
  --site-scale "$RUN2/site-scale" --out "$RUN2/h2-ridge" \
  >"$RUN2/h2-ridge.out" 2>"$RUN2/h2-ridge.log"
```

- Require worker and command exit 0, printed `stop_for_review` and
  SHA-256 matching `report.json`. Inspect `progress.jsonl` and
  `worker-stack.log`. Preserve any interruption and partial files
  separately. A completed run has no `interrupted.json`.
- Check `plan.json`, `completed.json`, their hashes, `site_sha256`,
  earlier parent hashes, source hashes and writer records. Expect
  `diagnostic_only`, `baseline_verified`, `substitution_verified` and
  `frozen` true. Inspect `geometry`, per-head `checks`, `fits`,
  `cache_bytes`, `head_hidden_bytes`, peaks and `total_s`.
- Count `baseline/verified` at 13 dev and 3 train passes, then
  `substitution/verified` at 31 and 6 before any fit. Expect three
  fits, `updates=708`, `dev_passes=64`, `train_passes=12`, three
  recounts, `questions=4096`, `changed=4088`, `train_questions=15104`
  and `calibration_questions=512`. Check the 163 C-order array hashes
  in `replay_sha256`, including six zero-state checks against off.
- Check `artifact_bytes` and all 24 digests in `files`. Each head has
  an RR safetensors file and RR JSONL with batches 0–117 repeated
  twice. DR, RD and RR each have `<head>-<cell>.npz` and
  `<head>-<cell>-train.npz`. Load with `allow_pickle=False`.
  Dev stores the index plus logits, log_z, rank, top, rival and ties
  for 236, shuffle, wrong and edited. DR adds matched. RR adds 118
  and 220. Train stores index, target_logit and each space's rank,
  top vocabulary ID and log_z. Restricted ties follow word-list order.
- Use `direct-panel/dev.npz` and `site-scale/train.npz` for shared
  metadata and `site-scale/<head>-H2` archives for DD. For each head
  pass those dictionaries and four cell dictionaries per split to
  `slrn.adapter.h2_ridge.metrics.recount(shared, train_meta, dev, train)`.
  Compare to `results[head]` within reduction roundoff. Check `cells`
  for train and dev summaries, `positions`, `late`, `matched_minus_DR`
  and controls. Verify all five `contrasts` in both spaces. Switch
  and log list mass contrasts appear once under `full`.
