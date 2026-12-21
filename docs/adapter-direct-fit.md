# Stage 1 · privileged direct-value projection fit

## Interpretation fixed before the run

The [rank audit](adapter-lm-ranks.md) substituted the true value row through
a projection trained on ridge reads. This experiment separates the input
used to **fit** W from the input used to **evaluate** it. Only development
data and the existing training and calibration splits enter this diagnostic.
No outcome unlocks word order, test, confirmation or a model decision.

| W training | Direct evaluation | Ridge evaluation |
|---|---|---|
| Ridge | #4025 privileged | #4025 original |
| Direct | new direct original | new ridge original |

For each head compare the two rows at fixed evaluation input. Positive
gains mean higher accuracy, lower mean rank or lower NLL. Use the same
questions for the difference between the direct and ridge gains.
Interpret full-vocabulary NLL and top-1 jointly, with restricted scores,
rank, controls and edits as diagnostics. Read the paired 95% intervals
as descriptive, without choosing a winner or tuning on these outcomes.

- If direct fitting improves direct recall and NLL clearly beyond the
  donor/off controls, and the gain disappears on ridge evaluation, the
  ridge training distribution limited the old direct substitution.
  A large direct-minus-ridge interaction also points to read mismatch.
  Measure ridge distortion before redesigning the decoder.
- If the direct-trained W also improves ridge recall and NLL, the old
  ridge-input training likely limited the projection. Investigate transfer
  in a separate experiment. Oracle training remains privileged.
- If even matched direct input leaves recall weak and both training loss
  and dev loss have flattened, prioritize the W capacity, injection site
  and frozen decoder. This cannot identify a capacity ceiling. Falling
  losses at 118 leave optimization budget open. A train-only gain suggests
  generalization issues. Inspect norm ratios for scale mismatch.
- Rank or NLL movement alone, noisy intervals, failed controls, divergent
  heads or worsening collateral leave the explanation open. Report all
  three heads. There is no old direct control panel beyond original.

## Locked protocol

Pin the [LM screen](adapter-lm-read.md) and #4025 receipts. Rebuild the
same tokenizer, 500k manifest, train order, writers, causal contextual
values and isolated suffixes. Verify the old off and each old privileged
pass against both archived model outputs and indexed LM predictions.
Keep Qwen, the heads, probes and training means frozen. Check that the
original ridge calibration reproduces the saved c. Apply that exact c to
both reads, logging calibration injection norms before and after each fit.
Do not recalibrate on direct values or subtract word offsets.

For direct input gather centered value rows by known query slot. For
donors swap the adjacent histories' entire original value banks before
gathering the recipient's numeric slots. For edits and derangements
re-encode the changed history and keep the query slots fixed. Ridge uses
the existing query times state and whole-state donor swap. Only direct
training and evaluation receive oracle slots.

Initialize fresh W from the first 128 output columns of layer 15 attention
for GADD, GDELTA and COMMON independently. Reuse seed 61, ordered batches
of 16 histories × 8 cues, 1888 original histories, full-vocabulary CE,
AdamW and cosine schedule for 118 updates per head. Save direct original
at initialization, original/shuffle/wrong on direct at 59, and all three
plus edited on both reads at 118. No checkpoint selection. Resample 256
intact adjacent donor pairs 10,000 times with seed 65. For same-y binding
and switches exclude eight y=z collisions. Score reassigned z separately.
Strict requires both correct endpoints on 512 edits. Collateral counts
changed predictions on 3584 unedited questions.

## Run once on an idle GB10

Use the existing pinned environment and snapshot. Allow 8–10 minutes
including planning and 40 dev passes, 1200 s hard worker limit and
600 MiB for compact output. Use a fresh directory. Preserve both logs
and any interruption evidence.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.direct_fit --snapshot "$LARGE" --screen "$RUN2/screen" \
  --selection "$RUN2/selection" --stable-address "$RUN2/stable-address" \
  --lm-screen "$RUN2/lm-screen" --lm-ranks "$RUN2/lm-ranks" \
  --out "$RUN2/direct-fit" >"$RUN2/direct-fit.out" 2>"$RUN2/direct-fit.log"
```

## Expected receipt

- Expect exit zero and printed `stop_for_review` with SHA-256 of
  `report.json`. Check `plan.json`, `completed.json`, their hashes,
  `progress.jsonl`, `worker-stack.log` and absence of `interrupted.json`.
  Preserve any failed run separately. The plan pins `lm_sha256`
  (`e38b7134…`), `ranks_sha256` (`46e5d919…`), source and common plan.
  Require the verified baseline event before training, 40 completed
  predict events, 3 training phases, 3 summaries and worker rc 0.
- Require true `diagnostic_only`, `frozen`, `indexed_replay` and
  `stable_reproduced`. Check `updates=354`, `train_questions=15104`
  per fit, `calibration_questions=512`, `questions=4096`, `changed=4088`
  and `dev_passes=40`. Check elapsed time, memory, cache sizes and
  `artifact_bytes`. There is no pass list.
- Verify all ten hashes in `files`. The shared archive `shared.npz`
  holds indices, labels, list token IDs and off. Each head contributes
  `<head>.jsonl` with 118 steps, `<head>.safetensors` with one FP32
  1536 × 128 weight and `<head>.npz` with index plus 12 sets of raw
  scores. Each set has restricted logits and full log_z, top, rank,
  ties and rival. Keys are initial, midpoint/{original,shuffle,wrong},
  direct and ridge with the same three suffixes plus edited.
- Check each arm's `steps`, `checks`, `zero_verified`, `anchor_drift`,
  `errors`, `calibration`, `initial_ratios` and `final_ratios`.
  For each of `restricted` and `full`, inspect `ridge_fit` (saved cells),
  `off`, `initial`, `midpoint`, `direct`, `ridge` and `paired`. The
  two-answer switch is common to both spaces and stored under restricted.
  For an offline recount load NPZs with `allow_pickle=False`, check
  indices, then call `direct_fit.metrics.summarize(shared | head, arm,
  prior)` where prior is the union of #4025 model.npz and direct.npz.
  Both spaces should match up to floating reduction roundoff.
