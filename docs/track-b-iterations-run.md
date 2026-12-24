# Track B · Supplied-routing iteration runbook

This implements the [approved v2 registration](track-b-iterations.md)
on `98e40890bdb3795deb2b3cb1a18af12d0c8b218c`. Keep the reviewed
draft byte-for-byte, SHA-256
`075650244281a6a2d4f35ea56662060179c0de80075bd2d7bf2cb6ea06ed8eb2`.
The source pin covers the registration, implementation, tests, this
runbook and the C4 source set. Compare the printed pin to the reviewed
digest before setting PIN. Keep outputs in fresh directories under an
external OUT. Preserve stdout, stderr, return code, dispatcher times
and any interrupted attempts separately.

## CPU checks

Use the Python 3.12 transfer environment. Set SMOKE_SHA to the original
printed report digest. The CPU fixture uses 834100, five updates of 192
examples per fit, all six models, 16 independent banks or pairs per panel
and 100 bootstrap draws. Its projection exercises arithmetic only. Its
only successful verdict is `smoke_only`.

```sh
python -B -m pytest -q tests/test_iterations.py tests/test_c4.py tests/test_dihedral_replication.py tests/test_dihedral.py tests/test_c3.py tests/test_clifford_ref.py tests/test_track_b.py
python -B -m slrn.iterations_run pin
python -B -m slrn.iterations_run smoke --out "$OUT/smoke" --source-sha256 "$PIN"
python -B -m slrn.iterations_run verify --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
python -B -m slrn.iterations_run replay --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
```

## After implementation review and permission for a disposable GB10 probe

```sh
python -B -m slrn.iterations_run probe --out "$OUT/probe" --source-sha256 "$PIN"
python -B -m slrn.iterations_run verify --out "$OUT/probe" --report-sha256 "$PROBE_SHA"
```

Use the printed probe digest for PROBE_SHA. Seed 834200 uses complete
disposable streams and final panel shapes. Each fit executes two warm-up
and ten measured updates. All first twelve updates use the registered
1,250-step schedule. All six fits precede evaluation. The probe includes
a second stream regeneration and recount as a proxy for post-seal checks.
Its sole verdict is `timing_only`. Ignore fixture and probe accuracies.

For the F decision use `projection.json`. Add 1,238 times each arm's
median synchronized update time to measured wall time through the second
recount. This includes the first twelve updates, preparation, full
evaluation, transfers, array writes and scoring. It estimates in-process
screen cost. Exclude external dispatch, interpreter startup, prior-probe
validation, final receipt writing and separate operator verification.
Report actual elapsed time separately. An update sample at early weights
may underpredict later exponential costs. The estimate without F retains
shared overhead. Include F exactly when full_with_f_s ≤ 120 without
rounding. The smoke projection cannot authorize a screen.

## Only after separate cost review and screen approval

```sh
python -B -m slrn.iterations_run screen --out "$OUT/screen" --source-sha256 "$PIN" \
  --probe "$OUT/probe" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.iterations_run verify --out "$OUT/screen" \
  --report-sha256 "$SCREEN_SHA" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.iterations_run replay --out "$OUT/screen" --report-sha256 "$SCREEN_SHA"
```

Use the printed screen digest for SCREEN_SHA. The runner verifies the
complete probe, embeds its report, plan, measurements and projection,
and decides F before generating 834300 streams. Verification rechecks
that decision against the externally supplied digest. Keep the original
probe. No automatic follow-on execution.

## Evidence and interpretation

* The first of two randomly permuted chains is uniformly distributed as
  the queried chain. Shuffle public rows independently. Fingerprint each
  ordered batch and panel, with paired panels in aligned halves. Duplicate
  checking ignores row order, start and query. The full planned U4 token
  counts in the manifest show the two late cores' training coverage.
* Each model saves initial and final weights, a loss and pre-clip norm
  trace and panel arrays named D-kind.K. The S-learned forcedK arrays
  follow exact links. F forced2 suppresses global context at D=4.
  S-learned cursor arrays contain 16 address similarities, the raw
  next-cursor norm and maximum absolute orthogonality residual per hop.
  K=8 timing includes these diagnostics. All sweeps restart from the
  same immutable batch snapshot. No state persists across queries.
* Only S determines the functional verdict. Require its registered
  individual cells and ≤10 regressions among 1,024 primary pairs. Check
  G qualification before interpreting the paired interval. The fixed
  four-hop G benchmark shares pair filters. F results, U4, U2 replays,
  learned addressing and D=7 stress are descriptive. A tie is a miss.
* Work counters run on the isolated 834100 CPU fixture, including one
  example batch for backward contractions. Compare eight-query measured
  dense counts against 58,368 FLOPs for matched reads. The learned path's
  explicit norm dot is charged in the analytical count. Torch counters
  miss some internals, including matrix exponentials. The measured learned
  call times include exponentials. exp_sample_s additionally isolates
  a synchronized batch of four-lane exponentials on the first D=4 last-hop
  mixed tangents (up to 192 rows). Do not add it again. Report table and
  preparation times, arm totals, allocator peaks and dispatch times
  separately. correct_per_s divides aggregate correct items by synchronized
  read time for each setting, excluding preparation and host copies.
  Dense matches exclude gather, scatter, ReLU and traffic. Index storage
  and scratch are additional to listed bank sizes. Packing hard one-hot
  reads or folding graph filters into a table would change the comparison.
* Verification checks exact seals, source, protocol, regenerated streams,
  starts and saved-prediction recount. The independent CPU replay command
  reports checkpoint logit, cursor, argmax and tie differences. It grants
  no verdict. In case of platform differences in Gaussian draws, QR or
  matrix exponentials, use `init-diagnostic` with the replay arguments to
  list tensor differences, then verify on a matching CPU platform. No
  tolerance applies to starts. Neither command proves training provenance
  or reproduces elapsed time.
