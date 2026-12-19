# Frozen crossed A-T evaluation

[Protocol and decision rules](at-h2t-crossed.md). Use one clean reviewed
commit and one exclusive GB10. Keep the original seed-13 matrix directory
and original H2-T GB10 preflight receipt read-only. The runner verifies
both against their original commitments. No fit or checkpoint changes.

Run once under the dispatcher cgroup guard. Request 1,320 seconds for
the whole attempt including 30 seconds for cleanup. Set REMAINING to
the smaller of the remaining allocation and remaining whole-job time in
seconds, rounded down after setup. JOB_ID is the dispatcher ticket.
The guard owns the external deadline and descendant cleanup. Use a
fresh private output path outside the matrix and checkout.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m slrn.at_h2t_crossed --matrix-root "$MATRIX" \
  --preflight "$PREFLIGHT" --root "$WORK/h2t-crossed" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING"
```

The runner recomputes a B32-equivalent forecast with fourfold cost
for each B8 sequence using the pinned device preflight. It retains
the 1,050-second admission estimate. A timeout, mismatch, missing
receipt or failed cleanup invalidates the run. Preserve partial output
and logs. No retry. Require exit zero, report.json with passed true,
all five model records, 124,128 sequence forwards, unchanged states,
matching private row hashes and a clean external receipt.

Keep the output directory including ten JSONL files private. Each
crossed row stores the four label margins and tie bands in protocol
order. Equal-byte rows carry null scores. T0 runs once at native
scale. The shared near scorer fills both paired slots with this same
native result for T0. Only the four memory arms have gain comparisons.
Audit the raw and robust counts independently before reporting. A
successful receipt means the measurement completed, regardless of
the scientific outcome.

For CPU fixtures run `python -m pytest -q tests/test_at_h2t_crossed.py`.
