# A-K capacity experiment

Can b10 close the oldest-write gap against M0 by doubling the key width?
The two matrices now each store 64 × 16 FP32 elements, or 4,096 bytes per
block. This adds 4,096 bytes per sequence and 16,384 parameters per model
relative to 32 × 16. The experiment tests the complete configurations.
Wider keys, changed projections and the new b10 calibration all matter.

## Dispatch

Use one clean commit and the original single GB10 environment. The plan
SHA256 is `b13a530128ef066da140c3778a77940e1ac914f680842f861501ff17ffa46025`.
Supply the complete original wide root from
`48b282306d2b3aaa0bcee8ca94472512d9900136` and a fresh private destination
outside both the checkout and the archive. Keep thread settings fixed for
parent and worker, including single-thread BLAS for receipt replay.

| Stage | Cap in seconds | Minimum estimate in seconds | Training positions |
| --- | ---: | ---: | ---: |
| preflight | 1,800 | 600 | 221,184 |
| fit | 3,600 | 900 | 24,010,752 |
| screen | 5,400 | 1,800 | 0 |

Use a separate dispatcher ticket and fresh remaining time for each command.
The cap includes 30 seconds for cleanup. Verification and forecasts may
require more than the minimum. Advance only after a passing report and use
its printed SHA256 for the next stage.

```sh
python -m slrn.capacity_run --wide-root "$WIDE" --root "$OUT" \
  --stage preflight --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

```sh
python -m slrn.capacity_run --wide-root "$WIDE" --root "$OUT" \
  --stage fit --prior-sha256 "$PREFLIGHT_SHA256" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

```sh
python -m slrn.capacity_run --wide-root "$WIDE" --root "$OUT" \
  --stage screen --prior-sha256 "$FIT_SHA256" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Charge each reserved stage even on interruption. Retain the attempt,
logs, exits, reports, per-arm files, both JSONL files and any partials.
The 24,231,936 total leaves 2,432 from 234,368 plus 24,000,000.
No retry, alternate width or hybrid fit is budgeted here.

## Control and training

Preflight authenticates the wide reports and files. Before any new probes,
it replays the six frozen fits on 4,096 open seed-193 histories. Its zero
training position control writes `control.jsonl`. The pinned baseline hash
covers one canonical JSON line per history with the case ID, fingerprint
and map of model names to predictions and NLL vectors from the original A
evidence. The full replay must match exactly.

For each history preserve all queried writes and ranks 1–8. Select the 16
lowest SHA256 digests of canonical JSON arrays containing the label
`capacity-3730`, case ID and eligible one-based rank. Suppress those writes
at both memory inputs, keeping public events, queries and labels fixed.
The selection uses future query knowledge. It diagnoses interference and
cannot serve as a deployment policy.

On the intact b10 pass capture the actual key, gate and query projections.
Start each queried direction at its normalized write key. For every later
write apply `u ← u − β k (kᵀu)`. All writes precede all queries. Report
squared norm and query alignment before and after contraction by block and
write quartile. These statistics describe the linear contribution given
the realized features. Other writes and local paths also affect logits.

The six disposable probes reserve 20,480 positions each. One three-pass
seed-11 calibration against the original M0 read/local targets costs
98,304 positions. All three b10 probes and fits share its two FP32 gains.
Check sequential ratios, replay, bits, matching projections, archived
backbones, serial parity, gradients, cache, padding and exact restart.
Each M0/b10 pair shares one materialized stream. Initializations 25, 26
and 27 match streams 125, 126 and 127. Check ordered IDs, fingerprints and
query counts against the archive. Each fit gets 977 updates of 4,096
positions and a verified checkpoint. Validate loaded gains and model
state before and after screening.

## Confirmation and interpretation

Only screen opens seed 196. All twelve restored models see the same 16,384
natural A1 far/32 histories and 131,072 queries. PCG64(3666) permutes
2,048 tiles of eight slots. Edit the assigned byte by XOR with one plus
the zero-based history index modulo 255. Require the oracle to change
only the intended answer and memory-off logit changes at most 1e-5.
A strict switch wins outright on both original and replacement.
The parent reconstructs all summaries and the decision from `natural.jsonl`.

For both studies, baseline and candidate denote b10 minus M0 at full and
reduced load for the control, or at 32 and 64 keys for confirmation.
The interaction is candidate minus baseline. Within-model changes use
the same ordering. Use chronological write ranks 1–8 for the primary
outcomes. PCG64(3726) draws 10,000 shared whole-history resamples.
Sum numerators and eligible counts separately, average pairs equally
inside each draw and take linear 2.5th and 97.5th percentiles. Intervals
condition on these three fitted pairs. Report the individual pairs too.

- Require baseline accuracy upper bound below zero and NLL lower bound
  above zero to reproduce the deficit.
- Require positive accuracy lower bounds and negative NLL upper bounds
  for both the interaction and the b10 change. Both interaction estimates
  must favor widening in the same two or more pairs.
- Require residual accuracy lower bound above −0.5 pp and NLL upper bound
  below +0.02 nats. Against each of archived b10 and larger M0 require
  all-query accuracy lower bound above −0.5 pp and strict switch lower
  bound above −1 pp.

All pass gives `stop`. After reproduction, a residual or aggregate interval
wholly on the unacceptable side, including equality at the boundary, gives
`hybrid_trigger`. All other valid outcomes give `hold`. Control results
never select the rule. A passing stage certifies evidence integrity.
A trigger is a recommendation only.
