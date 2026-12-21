# Stage 1 · can Qwen use the shared ridge read?

The [shared-address diagnostic](adapter-stable-address.md) recovered the right
word on 3,708 / 3,731 / 3,725 of 4,096 dev questions with a supervised
classifier. This experiment asks whether Qwen itself can answer through a
single learned projection. All three fits reuse supervised projections,
known write locations, the complete history length and the exact-stem task.
The second lower pass and batch solve count as work. A pass establishes
neither streaming operation nor KV savings.

## Frozen protocol

- Pin the 2M screen, selection and shared-address receipts at
  `9bb58d7b…`, `6268ade4…` and
  `fa97f03760692517afa9a6f0dada527c0a71363402f07ee498e4bea6f8350dbe`.
  Rebuild the 500k manifest, tokenizer and four writer plans. Keep the
  512 N16 dev histories, both foils, G512 position offset without gap
  computation and seed-64 adjacent pairs. No test or confirmation access.
- Freeze Qwen2.5-1.5B-Instruct, the saved supervised query projection and all
  three trained value heads in GADD, GDELTA, COMMON order. Generate C from
  all 16 isolated stems under the fixed wrapper. Recompute the contextual
  value rows U, centered with the saved train mean, for each assignment.
  Solve S = (17/16) Cᵀ (CCᵀ + I/16)⁻¹ U by FP32 Cholesky. Only this
  128 × 128 matrix (64 KiB) carries history content into the read.
  Rebuild each suffix independently. Cache qS because q and S are frozen.
  Swap whole matrices for donors. Check reset, predecessors, causality,
  row reversal and FP64 expansion. Replay the old classifier with its
  restored mean for audit only, with identical top IDs and absolute score
  drift ≤1e−5.
- Before layer 15, add c W(qS) only at each completed cue. Earlier suffix
  positions remain untouched. Centering is retained so zero state gives
  the exact bypass. Only W is trainable, initialized separately from the
  first 128 columns of layer 15's attention output projection, no bias,
  196,608 FP32 parameters. Calibrate c to a norm ratio of 0.1 on 512
  held-out calibration delimiters. Freeze c. Run the entire upper suffix,
  final norm and original vocabulary head. No oracle slot or classifier
  scores enter the model path.
- Train W on original histories only. Each fit uses seed 61, 118 updates,
  1,888 histories, 15,104 answers and full-vocabulary cross-entropy.
  Reuse [Stage 1 AdamW and cosine decay](adapter-stage1.md). Record
  initialization, step 59 and step 118 without selecting checkpoints.
  Off is shared. Save correct, shuffled and wrong-key predictions at
  midpoint and final, and edited predictions at final. Seal every head's
  final predictions and gates before substituting the privileged centered
  target value through the same W and c. This last comparison uses
  original questions only and never changes eligibility.
- Compute the original one-sided 95% Stage 1 gate **separately in both
  spaces**, using actual token IDs in full vocabulary. Within each head
  require off and shuffled upper bounds ≤1%, gains over off, shuffled
  and wrong-original lower bounds ≥20 percentage points each, correct
  minus off NLL upper bound <0, strict lower bound ≥30% and collateral
  upper bound ≤5%. Strict requires both endpoints correct. Use seed 65,
  10,000 resamples of the 256 intact donor pairs, 512 edits and 3,584
  unchanged questions. Exclude eight collisions from both sides of
  wrong-original. Also report reassigned accuracy, descriptive two-sided
  binding NLL gaps, foil and order counts, and disjoint collateral groups.
- Only a head passing both spaces makes the separate word-order run
  eligible. Rebuild the gates from indexed receipts before that run.
  Report all three locked projections with their exact eligibility flags.
  Change only the suffix wording from “The {relation} code for {name} is”
  to “For {name}, the {relation} code is” with the same leading space.
  Keep all writers, c, W and suffix start positions fixed. This adds one
  token per query. Compare geometry, paired accuracy, NLL and the same
  gates. One wording change cannot establish broad paraphrase transfer.
  Stop at development review in all cases.

## Offline commands

Use the original pinned GB10 environment and a fresh output directory per
command outside every input. Run one command at a time. Keep stdout and
stderr outside the output directory. Set `LARGE` to the cached snapshot
and `RUN2` to the existing 2M run root. The following uses Bash.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
inputs=(--snapshot "$LARGE" --screen "$RUN2/screen" --selection "$RUN2/selection"
        --stable-address "$RUN2/stable-address")
python -m slrn.adapter.lm_read preflight "${inputs[@]}" --out "$RUN2/lm-preflight"
```

Allow 2–5 minutes for preflight, 8–12 for the screen, 2–4 for word order
and 200 MB total for compact results plus logs. Worker limits including
planning are 600, 1,200 and 600 seconds. Preflight runs two disposable
probe updates per head with seed-59 histories. Check the returned rates,
memory and projected core seconds before scheduling any fit. The estimate
uses 2,347,927 lower, 1,096,455 upper training and 2,760,744 upper
evaluation positions. Planning, rechecks, staging, audit and reporting
add time. Use the reviewed printed preflight digest as `PREFLIGHT_SHA`.

```bash
python -m slrn.adapter.lm_read screen "${inputs[@]}" --previous "$RUN2/lm-preflight" \
  --receipt-sha256 "$PREFLIGHT_SHA" --out "$RUN2/lm-screen"
```

Only after `word_order_eligible`, use the reviewed screen digest as
`SCREEN_SHA`. No stage schedules another automatically.

```bash
python -m slrn.adapter.lm_read word-order "${inputs[@]}" --previous "$RUN2/lm-screen" \
  --receipt-sha256 "$SCREEN_SHA" --out "$RUN2/lm-word-order"
```

## Receipt checklist

- Require exit zero, printed decision and SHA-256 of `report.json`,
  no `interrupted.json`, a complete `progress.jsonl` and inspect
  `worker-stack.log`. Preserve these, external logs, `plan.json`,
  `completed.json`, `report.json` and every entry of `files`, including
  adverse or interrupted evidence. Check plan, predecessor, completed and
  artifact hashes, staging, free and peak memory, cache sizes and total time.
- In every report expect `frozen`, `controls_checked`, `stable_reproduced`,
  4,096 questions and 4,088 changed labels under derangement. Check
  `geometry`, each arm's `anchor_drift`, `errors` and `calibration`.
  Check the four writer plans under `common.data.writers` in the plan.
- Preflight prints `stop_for_repricing`, zero retained updates, three
  JSONL traces, two disposable steps per arm and no saved W. Inspect
  `checks` for direct versus cached logits and loss agreement, gradient
  relative error ≤1e−4, label isolation, delimiter-only injection, zero
  and bypass. Review `rates` and `projected_seconds`.
- Screen reports 354 updates, 20 hashed artifacts and either
  `stop_for_review` or `word_order_eligible`. Inspect `passes`, `gates.json`,
  `off.json`, each head's JSONL, W safetensors, initial, mid, final and
  privileged prediction JSON. Compare `arms.<head>.restricted.gate` and
  `arms.<head>.full.gate` including failed checks, `midpoint`,
  `binding_nll`, `vs_initial`, `zero_verified` and `privileged`.
- Word order prints `stop_for_review`, zero updates and five hashed
  artifacts. Check `alternate_errors`, `exact_passed`, `vs_exact`, both
  gates and 102,694 useful / 107,392 padded alternate positions. No fit,
  calibration update or privileged substitution occurs here.
