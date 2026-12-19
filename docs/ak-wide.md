# A-K wide pairs with randomized payload edits

This follow-up tests whether the [single wide comparison](results/ak-replication-2026-12-19/README.md)
holds on fresh data. The frozen [plan](../slrn/wide_run.py) has digest
`274c50a1ee3f689b31fab01bd6282a0f2baefea46219458c8a4d79a3fc3f8c47`.
There is no model quality threshold. Report all pairs, including adverse
or unresolved results, and any interruption.

## Matched fits

| Initialization | Training stream | Reference | Test |
| --- | --- | --- | --- |
| 25 | 125 | M0-wide25 | Delta-b10-wide25 |
| 26 | 126 | M0-wide26 | Delta-b10-wide26 |
| 27 | 127 | M0-wide27 | Delta-b10-wide27 |

Each pair shares the backbone, initial matrix projections and ordered
training examples. All six fits start fresh and stop at update 977 with
the original optimizer and schedule. Both models have 32 key and 16 value
dimensions and 2,048 state bytes per block. Delta has 514 additional
parameters, an initial write gate of 0.1 and the archived wide seed-11
read gains. The comparison measures this combination of differences.
The disposable probe retains its historical fixture settings. The old
training stream and the archive models supply no fitted weights or scores.

## Primary outcomes

Use one fresh A1 far/32 set with seed 192 across all six fits, 1,000
histories and eight chronologically ordered queries per history. Freeze
the slot assignment before scoring by permuting 125 repetitions of slots
1–8 with NumPy PCG64 seed 3644. For zero-based history i, XOR the payload
of the assigned query's target write with 1 + (i modulo 255). Every arm
sees exactly the same edit. Check that the dictionary oracle changes
exactly that answer and that switching memory off leaves the assigned
query logits invariant to the edit within 1e-5.

- Accuracy on all 8,000 original queries.
- Accuracy on queries targeting writes 1–16, with at least 16 intervening
  writes. Report the observed denominator.
- Strict joint switch rate across the 1,000 assigned queries. The original
  and replacement targets must each rank strictly first on their respective
  inputs. A tied maximum fails.
- Mean original query NLL in nats, overall and separately for each of the
  eight query positions. Each position contributes 1,000 observations.

Report b10 minus M0 for each pair and the equal-weight mean. Positive
percentage points favor b10 on rates. Negative nats favor b10 on loss.
Use 10,000 shared whole-history draws with replacement, NumPy PCG64
seed 3645. Recompute ratios of summed counts and then the three-pair mean
in every draw. Report nominal 2.5th and 97.5th percentiles. The effective
history count stays 1,000 across pairs. These intervals condition on the
fits and omit multiplicity corrections. Across-pair variation combines
initialization and training stream. Randomizing the edited slot broadens
switch coverage. Query order and write age can still covary.

## Guarded execution

Keep the original functional CPU receipt and archive, replication run
directory and fresh private output directory separate. Use the same clean
revision, original environment and one visible GB10 throughout. Each stage
gets its own dispatcher allocation. Run from the repository root.

```sh
python -m slrn.wide_run --stage "$STAGE" --root "$WIDE" \
    --archive "$ARCHIVE" --cpu-root "$CPU" --cpu-sha256 "$CPU_SHA" \
    --replication-root "$REPLICATION" --dispatcher-id "$TICKET" \
    --remaining-seconds "$REMAINING" \
    "${PRIOR_ARGS[@]}"
```

In Bash, set `PRIOR_ARGS=()` for preflight. For fit and screen use
`PRIOR_ARGS=(--prior-sha256 "$PREVIOUS_SHA")` with the immediately
preceding passing report's SHA-256. The replication dependency is the
original preflight and screen reports. No historical paired files are
needed. The guard checks the remaining allocation and forecast at entry.

| Stage | Cap in seconds | Reserved training positions |
| --- | ---: | ---: |
| preflight | 1,080 | 122,880 |
| fit | 3,600 | 24,010,752 |
| screen | 3,600 | 0 |

The prior balance of 2,434,816 plus 22,000,000 new positions gives
24,434,816 available. These stages reserve 24,133,632, leaving 301,184. Each arm gets one disposable probe. Reusing the pilot incurs no
calibration charge. Keep failed attempts and partial files. Each stage
directory is single-use. The screen writes one joint `screen/paired.jsonl`
for all models. Retain all three stage reports, their digests, the paired
file and all fit evidence. The parent rebuilds the screen statistics from
those rows before accepting the report.
