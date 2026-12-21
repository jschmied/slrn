# Stage 1 · one 2M development screen at layer 14

**Budget.** Allow roughly 25–30 minutes on an idle GB10 including a fresh
preflight, two CPU planning passes and overhead. Use the existing pinned
1.5B snapshot. Reserve 100 MB for results, apart from the snapshot,
environment and external logs. Check the estimate against the new preflight
before starting any fit.

## Why extend the budget once?

The 500k [Stage 1 screen](adapter-stage1.md) at `f9744d2` returned
`consider_2M`. All leakage checks passed. None of the four candidates
qualified. The table shows restricted scores on the same development draws.
Each strict count was zero out of 512 edits. Off scored 7/4,096 with mean
negative log likelihood (NLL) 9.80446 nats. A uniform prediction costs
ln(512) ≈ 6.23832 nats.

| Candidate | Hits / 4,096 | Flips / 3,584 | Midpoint NLL | Final NLL | Shuffled minus correct | Wrong key minus correct |
|---|---:|---:|---:|---:|---:|---:|
| ADD0 | 6 | 473 | 6.61389 | 6.61967 | +0.00351 | −0.00023 |
| GADD | 7 | 744 | 6.72263 | 6.64666 | +0.00755 | +0.00060 |
| GDELTA | 7 | 788 | 6.69609 | 6.62659 | +0.01028 | −0.00002 |
| COMMON | 7 | 764 | 6.68100 | 6.58944 | +0.00942 | +0.00076 |

The last two columns were computed from the final indexed predictions.
Shuffled memory retained more than 99.6% of the NLL improvement over off.
Correct histories did slightly better than shuffled histories. For the
same bag of values under permuted keys, the paired 95% intervals all
included zero. This is consistent with adapting the answer distribution.
It leaves little evidence for retrieving a specific binding. N = 1 would
remove the need to select among keys.

Three candidates improved from midpoint to finish, triggering the planned
scale check. This amendment changes the training budget and adds midpoint
measurements. It preserves the model, two-field keys, both foils, dev
draws, gate thresholds, donor pairing, training objective, calibration,
candidate order and conditional MARK and BLIND diagnostics.

## Frozen choices

- Set `--budget 2M` explicitly. The default remains `500k`. Use layer 14,
  N16, G512 with gap computation off, seed 61, batch size 16 and eight
  isolated labels per history. Use the longest whole-batch prefix. The
  expanded training stream begins with the original 1,888 histories.
- Train from fresh head copies and fresh AdamW state. Run 473 updates on
  7,568 histories, 60,544 labels, 1,999,000 write positions and 1,464,859
  suffix positions per fit. The next batch adds 4,246 write positions.
  Use learning rate 0.0005 × (1 + cos(π i / 473)) for i = 0 through 472.
  No checkpoint import. The first 118 updates have a different schedule
  from the first experiment, so avoid treating the two runs as one trajectory.
- The sorted JSON manifest SHA-256 is
  `175233d5a1fd368fcef0de15aa5be19cf61086262ad42ebb2683f12e6b778bfd`.
  Screen admission requires matching source, manifest, workload and
  environment. A 500k receipt cannot admit a 2M screen.
- The frozen feature cache and indices use 6,078,143,488 bytes. Preflight
  measures a smaller cache. Model weights, labels, optimizer, temporary
  host staging and workspaces are additional.

| Scenario | Lower forward | Upper training with backward | Upper evaluation | Projected compute |
|---|---:|---:|---:|---:|
| Four fits, no winner | 3,994,431 | 5,859,436 | 2,859,342 | 13.85 min |
| Six fits, including diagnostics | 3,994,431 | 8,789,154 | 3,253,734 | 18.99 min |

These are unpadded positions extrapolated from the previous probe.
Four candidates each require three midpoint and four final evaluation
passes. Off is shared once. Two matched diagnostics add four final passes.

## What changes a decision?

For each candidate, save correct, shuffled and wrong-key predictions at
step 236 (floor of half the updates) and step 473. Include edited predictions
at step 473. Read `arms.<candidate>.binding_nll` in the report. Both
`midpoint` and `final` contain `restricted` and `full` results.

- `shuffle` compares correct and donor states on all 4,096 original labels.
- `wrong_original` compares the original and deranged writes on identical
  original labels. Exclude eight value collisions from both sides. Use the
  wrong-key receipt's `original_nll` field. Its `nll` field scores the
  reassigned answer and addresses a different question.
- Each estimate is mean control NLL minus mean correct-memory NLL in nats.
  Positive numbers favor the correct state. Save both means, the denominator
  and a descriptive two-sided 95% percentile interval from 10,000 paired
  resamples of whole donor pairs, seed 65. These exploratory intervals
  carry no multiplicity correction and do not enter the gate.

Only the original one-sided gate can nominate a candidate for more seeds.
Keep the existing tie-breaks and run MARK and BLIND only for that winner.
If all arms fail leakage checks, return `stop_leakage`. Otherwise, a miss
at 2M returns `diagnose_addressing` even if raw NLL keeps falling. Examine
whether a clean pre-value key helps selective readout on dev. A small
control gap alone cannot identify the failing component. Never return
`consider_2M` from 2M. No follow-up starts automatically. Test and
confirmation remain sealed.

## Execution

Use the [Stage 1 environment and interruption procedure](adapter-stage1.md#6-offline-execution).
Use a new private root in `$RUN2` and keep all earlier evidence.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.stage1 preflight --budget 2M --snapshot "$LARGE" --out "$RUN2/probe"
```

The CPU plan precedes the 300-second worker limit. Require exit zero,
`stop_for_repricing`, the printed SHA-256 of `report.json`, matching
`plan.json` and `completed.json`, and no interruption marker. Check
`metadata.manifest` for cap 2000000 and 473 updates. Check
`metadata.workload.positions` against the six-fit row. Inspect `staging`,
`rates`, `projected_seconds`, `projected_minutes`, `peak_allocated`,
`peak_reserved`, `frozen`, `label_invariant`, `single_write_equal` and
the 12 arm receipts with two disposable updates each. Keep the journal,
stack log, stdout, stderr and occupancy record even on failure.

Stop for a receipt check and repricing. Only then use the new receipt hash
in `$SHA2` in a separate invocation.

```sh
python -m slrn.adapter.stage1 screen --budget 2M --snapshot "$LARGE" --out "$RUN2/screen" \
  --preflight "$RUN2/probe/report.json" --receipt-sha256 "$SHA2"
```
