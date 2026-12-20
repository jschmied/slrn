# A-K frozen wide evaluation

This is an inference-only follow-up to the [wide pairs](results/ak-wide-2026-12-19/README.md).
The exploratory loss on writes 1–8 motivates a fresh test. The
[dispatcher plan](../slrn/frozen_run.py) has SHA256
`517fddceabf92e4ad8fd82a38d39456273e502a0f098bc5841816e9503b395b7`.
Both stages reserve zero training positions. There is no fit, calibration,
candidate selection or confirmation run here. Seed 195 remains untouched.

## Admission

Use a clean checkout of the same runner commit for both stages, one GB10,
the original software environment and a private destination outside the
checkout and the original wide root. The dispatcher supplies one ticket and
remaining allocation per invocation. Give preflight up to 900 seconds and
screen up to 3,600. Each includes a 30-second cleanup reserve. Admission
uses minimum estimates of 180 and 1,200 seconds plus guard checks. The
screen also checks a forecast based on the archived batch-eight rates.

```sh
python -m slrn.frozen_run --wide-root "$WIDE" --root "$FROZEN" \
  --stage preflight --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Only after a passing preflight, pass its printed report digest to a new allocation.

```sh
python -m slrn.frozen_run --wide-root "$WIDE" --root "$FROZEN" \
  --stage screen --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING" \
  --prior-sha256 "$PREFLIGHT_SHA256"
```

The required input is the complete original wide run at
`48b282306d2b3aaa0bcee8ca94472512d9900136`. The three pinned report
digests bind the stage chain, wide plan, all six 977-update checkpoints,
optimizer records, training streams 125–127, ordered IDs, initialization
and calibration records. The worker checks the source inventories before
and after use. Restore verifies the checkpoint and stream bindings without
regenerating training examples. Any mismatch stops the stage. There is
no fallback to a different root, seed or model. Retain all attempts and
partial files.

Preflight checks first-write and reset invariance, a repeated-key correction,
padding and serial versus packed updates at half subtraction in both blocks.
It scores the original first 32 seed-192 histories, with the original edit
slots and batch shape. The canonical rows must match SHA256
`3cb1f94a88f14183237a99090d487b243c39347184a0f6b4dc67627534cb5ff3`.
These histories contribute no new estimates.

## Natural recall

Use 4,096 shared A1 far/32 histories from seed 193. Compare calibrated b10
minus M0 for each initialization 25–27. The two primary outcomes are accuracy
in percentage points and original query negative log likelihood in nats on
chronological writes 1–8. Count every eligible query, report distinct histories
and resample whole histories with all paired observations intact. The denominator
in each draw is the summed eligible count. Use 10,000 shared NumPy PCG64(3663)
draws, equal pair weights within each draw and linear percentile 95% intervals.
Intervals condition on the three fixed fit pairs.

1. Keep b10 if the accuracy lower bound exceeds −0.5 pp and the NLL upper
   bound is below +0.02 nats. This practical rule takes priority.
2. Otherwise confirm the deficit only if the accuracy upper bound is negative
   and the NLL lower bound positive.
3. Hold on any other outcome. Statistical results never launch further work.

Guardrails include all-query accuracy and strict joint switching. Permute
512 tiles of eight slots using PCG64(3664). Edit the selected payload by XOR
with one plus the zero-based history index modulo 255, identically in all
arms. Require strict rank one on both original and replacement, and retain
memory-off leakage checks. Report quartiles, slot-specific loss and edit
success counts separately.

## Frozen replay diagnostic

On the first 512 of these same histories only, compare b10 with itself
under the update `S' = S + β k (vᵀ − 0.5 kᵀ S)` in both blocks. Reuse
the input, edit, full-strength scores, gains and weights. Only the predicted
component changes. The scope restores the normal factor even on failure.
Flag the candidate for deprioritization if oldest accuracy falls, oldest NLL
rises and overall accuracy falls in every pair. This comparison cannot predict
how a newly trained model would adapt.

For each history probe the oldest *queried* write, which need not be among
writes 1–8. Measure target logit minus best other logit at the original query
with both memory write masks stopped just after that target, then with all
writes. Keep all public inputs and the local path in place. These descriptive
margins measure the effect of letting later writes update memory. They have
no role in the primary decision.

## Query order diagnostic

Freeze 1,024 constructed 512-position layouts before scoring, 32 per focal
write rank. Use independent Python Random strings made from seed 194, a colon
and the zero-based layout index. Draw focal time t in 256–440 and 32 write
times without replacement in [t−252, t−129]. Redraw until seven nonfocal
writes exist at distances 197–227. Save rejection counts, assign distinct
keys and random bytes, and shuffle seven sampled companions once. Fix every
write and the focal query, target, time and lag across all three views.

| Focal query | Companion query offsets from t |
| --- | --- |
| First | +4 to +28 in steps of four |
| Last nearby | −28 to −4 in steps of four |
| Last distant | −69 to −63 in steps of one |

Score only the focal query. Check both traced focal matrices against their
final caches and require both matrix digests to match across views. With
two causal width-32 blocks, the distant companions lie beyond the 62-position
local path. Distant versus first must have identical predictions and maximum
absolute FP32 logit change at most 1e−5. Stop on failure. Report nearby minus
first per model, then b10 minus M0 on that difference. Bootstrap whole layouts
as above. This tests local query context under this construction only.

## Evidence

Return the two stage directories, logs and exit statuses privately. Preserve
`natural.jsonl` and `order.jsonl`. The parent checks canonical sparse histories,
edits, model scores, all layouts, matrix hashes and the distant control, then
rebuilds the estimates using NumPy without importing PyTorch. The natural file
contains predictions and losses. The order file retains full focal logits.
Report every pair, uncertainty, control failure or interruption. A passing
stage certifies evidence consistency regardless of the statistical direction.
