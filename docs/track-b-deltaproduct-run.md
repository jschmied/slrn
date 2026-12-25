# Track B · Running and verifying DeltaProduct

[Draft B](track-b-deltaproduct.md) is frozen at SHA-256
`a26ae6560ad27a9db683a7a28e44ac513ff1285b173e20aae6a54706f03d40b0`
on base `eed43bb`. Use the lanes Python 3.12 environment. Check the
printed pin against the reviewed bundle and set PIN to that value.
Use fresh directories under OUT outside the checkout. Preserve every
attempt, stdout, stderr, exit status, dispatch time and printed SHA-256.
Keep logs outside the sealed directories. Use TASK=D4 and TASK=S3 in
separate invocations. Each task has a distinct probe.

## CPU checks

```sh
python -B -m pytest -q tests/test_deltaproduct.py tests/test_lanes.py tests/test_dihedral.py tests/test_c3.py
python -B -m slrn.deltaproduct_run pin
python -B -m slrn.deltaproduct_run smoke --task "$TASK" --source-sha256 "$PIN" --out "$OUT/smoke-$TASK"
python -B -m slrn.deltaproduct_run verify --out "$OUT/smoke-$TASK" --report-sha256 "$SMOKE_SHA"
python -B -m slrn.deltaproduct_run replay --out "$OUT/smoke-$TASK" --report-sha256 "$SMOKE_SHA"
```

Smoke uses fixture seeds, one warm and two main cycles, 288 test
pairs per length, 100 bootstrap draws and one timing repeat. It logs
the diagnostic gate and forces expansion to exercise all paths.
Only `smoke_only` is a successful smoke result. Exact verification
regenerates initial weights on a compatible CPU platform, checks the
file set and recounts. CPU replay uses saved weights, reports initial
differences, argmax and tie changes and maximum logit errors. It cannot
qualify results or replace the GB10 byte comparison.

## Disposable timing after implementation review and authorization

```sh
python -B -m slrn.deltaproduct_run probe --task "$TASK" --source-sha256 "$PIN" --out "$OUT/probe-$TASK"
python -B -m slrn.deltaproduct_run verify --out "$OUT/probe-$TASK" --report-sha256 "$PROBE_SHA"
```

Review both `timing_only` receipts before any scored use. Each arm uses
nine cyclic update lengths. Component times split the first disposable
update at synchronization barriers and include first-use costs. The
next update counts supported FLOPs. Full-step medians use a warm call
then five synchronized repeats. Counters can omit elementwise work,
normalization, exponentials, indexing and optimizer operations. Consult
the registration for arithmetic and the plan for storage and projection
counts. Gather bytes describe logical selected values per word. Physical
traffic depends on caching and packing.

Measurements include parameter, gradient and optimizer tensor bytes,
training allocation peak on CUDA and incremental peak allocation for
each evaluation path. Serial, tree and inclusive prefix use prebuilt
tables and include the final read and head. Table construction, head
alone and DP terminal query plus head are also timed separately.
Dense affine composition totals count head operations per word,
excluding the shared six-ID table. Compare alternative logits against
serial at absolute and relative tolerances 1e−3 on the first 192 words
per length. Only serial scores count. Multiply the full-cell estimate
by two for each task. Add staging, diagnostics, dispatch, evidence checks,
CPU work and verification time separately. Log each duration.

## Scored use after cost review and separate authorization

Set LANES to a read-only parent with the four original lanes directories
`D4-1`, `D4-2`, `S3-1`, `S3-2`. Each needs its pinned original report,
plan and six unmodified SO4x3, Q and C test archives. Preserve these
alongside the new outputs for later verification. For each task use REP
1 and 2, the corresponding probe directory and its original PROBE_SHA.

```sh
python -B -m slrn.deltaproduct_run screen --task "$TASK" --rep "$REP" --source-sha256 "$PIN" \
  --probe "$OUT/probe-$TASK" --probe-sha256 "$PROBE_SHA" --lanes-root "$LANES" --out "$OUT/$TASK-$REP"
python -B -m slrn.deltaproduct_run verify --out "$OUT/$TASK-$REP" --report-sha256 "$SCREEN_SHA" \
  --probe-sha256 "$PROBE_SHA" --lanes-root "$LANES"
python -B -m slrn.deltaproduct_run replay --out "$OUT/$TASK-$REP" --report-sha256 "$SCREEN_SHA"
python -B -m slrn.deltaproduct_run compare --lanes-root "$LANES" \
  --cell "$OUT/D4-1" "$D4_FIRST" "$D4_PROBE" --cell "$OUT/D4-2" "$D4_SECOND" "$D4_PROBE" \
  --cell "$OUT/S3-1" "$S3_FIRST" "$S3_PROBE" --cell "$OUT/S3-2" "$S3_SECOND" "$S3_PROBE"
```

The runner validates the lanes plan and manifest before fitting.
A closed diagnostic gate keeps final panels unopened. Each expanded
screen requires 54 byte matches against those archives before final
metrics, repeated during verification and comparison. Preserve
`interrupted.json` and report any failure before interpretation.
Keep the DP gate trajectories in step, factor, head, singleton, token
order, including initialization. Operator diagnostics use decoded token
order and FP64. For each arm inspect group and cyclic passes separately.
Only DP2 versus SO4x3 at 256 enters retention, with four qualified
successes required. The 512 results remain stress diagnostics.
