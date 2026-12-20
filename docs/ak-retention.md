# A-K retention confirmation

The [frozen diagnostic](ak-frozen.md) motivated one training intervention.
Can the model keep the gain on old writes after adapting to weaker subtraction
without losing too much all-query accuracy or strict switching?

The new arm uses `S' = S + β k (vᵀ − 0.5 kᵀ S)` in both blocks. The
coefficient is fixed and is part of the checkpoint binding. Calibration,
the learned beta gate, projections, state size, optimizer and update count
follow the archived wide b10 protocol. Checkpoints for the six original
models remain frozen. No second coefficient or selection on confirmation
data is included.

## Execution

Run [retention_run](../slrn/retention_run.py) at the same clean commit
for each invocation, with the original single GB10 environment. The
protocol SHA256 is
`bc028fc6f6998d4a06196219f720b6af200d201598a3e9448855e7172084d9d1`.
Use the complete wide root from
`48b282306d2b3aaa0bcee8ca94472512d9900136` and a fresh private output
root outside both that source root and the checkout.

| Stage | Cap in seconds | Minimum estimate in seconds | Training positions reserved |
| --- | ---: | ---: | ---: |
| preflight | 900 | 300 | 61,440 |
| fit | 2,400 | 900 | 12,005,376 |
| screen | 3,600 | 1,200 | 0 |

Use separate dispatcher allocations with a fresh ticket and remaining time
for each. Each cap includes 30 seconds for cleanup. Admission also checks
the device forecast and time spent verifying the prior evidence.

```sh
python -m slrn.retention_run --wide-root "$WIDE" --root "$OUT" \
  --stage preflight --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Only after a pass, take the printed preflight report digest to the fit allocation.

```sh
python -m slrn.retention_run --wide-root "$WIDE" --root "$OUT" \
  --stage fit --prior-sha256 "$PREFLIGHT_SHA256" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Only after all three fits pass, use the fit digest for the screen allocation.

```sh
python -m slrn.retention_run --wide-root "$WIDE" --root "$OUT" \
  --stage screen --prior-sha256 "$FIT_SHA256" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Count the reservation even on an interrupted attempt. Keep the attempt,
logs, exits, reports, per-fit files, natural.jsonl and any partials. Do not
reuse an output directory for another attempt. The three reservations total
12,066,816 positions. With 301,184 carried forward and 12,000,000 added,
234,368 remain after the three stages.

## What must match

- The worker authenticates the original wide reports and file inventories
  before and after each stage. The parent checks the prior report chain.
- At a first write the incoming memory is zero, so the subtracted component
  vanishes. Before reusing the two read gains, preflight checks the pilot
  digests and runs a seed-11 ungained single-write comparison for both blocks.
  This costs 320 positions per probe, included in the 20,480 allowance.
  Missing or mismatched gains stop the run. There is no calibration fallback.
- Each candidate must start from its paired b10 initialization. The preflight
  checks the initial state, serial recurrence, gradients, cache, masks and
  exact restart. The three fits regenerate streams 125, 126 and 127 for
  initializations 25, 26 and 27 respectively. Each stream must match the
  archived fingerprint digest, ordered IDs and query count before fitting.
  Each fit runs 977 updates of 4,096 positions with one verified checkpoint.
- Screen restores all nine models. It scores 4,096 shared natural A1 far/32
  histories from seed 195. PCG64(3665) permutes 512 tiles of eight slots.
  The selected payload is XORed with one plus the history index modulo 255.
  Strict switching requires rank one without ties on both original and
  replacement. Memory-off leakage checks apply to every fit.

## Decision

Use chronological writes 1–8. Count every eligible query, resampling whole
histories with shared indices across fits and endpoints. Compute ratios of
sums and average the three paired effects equally in each draw. The
10,000 PCG64(3663) draws give linear percentile 95% intervals conditional
on the fixed fits. All effects are candidate minus reference.

| Reference | Endpoint | Required bound |
| --- | --- | --- |
| b10 | Oldest accuracy | Lower above 0 pp |
| b10 | Oldest NLL | Upper below 0 nats |
| M0 | Oldest accuracy | Lower above −0.5 pp |
| M0 | Oldest NLL | Upper below +0.02 nats |
| b10 | All-query accuracy | Lower above −0.5 pp |
| b10 | Strict switches | Lower above −1.0 pp |

At least two of the same three pairs must also have positive oldest
accuracy and negative oldest NLL point differences against b10. Require
all seven gates. Equality at a bound fails. A valid screen can return
`hold`. Report all estimates and failed gates in either case. The runner
records the decision and does not change deployed models.
