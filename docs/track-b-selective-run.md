# Track B · Selective memory verification

The [approved registration](track-b-selective.md) on SLRN
`7714bf7a14c81a77fe828c9388a81cf45a3403f2` has SHA-256
`7c4d758a0fd45682e94f685525d54de419df2bb8394a66b3ce96564f11148885`.
Use the C4 Python 3.12 environment. Set OUT outside the checkout.
Keep every invocation's stdout, stderr, status and dispatcher wall time
alongside its new output directory. Preserve failed attempts. Compare
the source pin with the reviewed digest before setting PIN. Supply
report hashes from the original output logs to the offline commands.

## CPU checks

```sh
python -B -m pytest -q tests/test_selective.py tests/test_c4.py tests/test_lanes.py tests/test_iterations.py
python -B -m slrn.selective_run pin
python -B -m slrn.selective_run smoke --out "$OUT/smoke" --source-sha256 "$PIN"
python -B -m slrn.selective_run verify --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
python -B -m slrn.selective_run replay --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
```

The smoke fixture uses seed 839100, one warm and one main cycle, batch
12, 12 banks or pairs per panel plus all 192 singleton bindings, one
timed repeat and 100 bootstrap draws. It forces final evaluation even
on a missed diagnostic and always returns `smoke_only`. Its timing rows
exercise the projection with small batches. They have no GB10 meaning.
The tests also exercise a closed gate using CPU stand-ins for the timing
probe and screen. The constructed D4 orbit uses orthogonal addresses and
a generic planar point, independently of optimization.

## Execution boundaries

After implementation review, the disposable timing stage uses 839200.
Review its costs before any scored fit. The following commands document
separate stages. The CPU fixture never advances to them automatically.

```sh
python -B -m slrn.selective_run probe --out "$OUT/probe" --source-sha256 "$PIN"
python -B -m slrn.selective_run verify --out "$OUT/probe" --report-sha256 "$PROBE_SHA"
```

For a scored seed choose REP=1 or REP=2 (839300 or 839400) and a fresh
directory. Bind both to the same reviewed probe.

```sh
python -B -m slrn.selective_run screen --rep "$REP" --out "$OUT/s$REP" --source-sha256 "$PIN" \
  --probe "$OUT/probe" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.selective_run verify --out "$OUT/s$REP" --report-sha256 "$REPORT_SHA" \
  --probe-sha256 "$PROBE_SHA"
python -B -m slrn.selective_run replay --out "$OUT/s$REP" --report-sha256 "$REPORT_SHA"
python -B -m slrn.selective_run compare --cell "$OUT/s1" "$SHA1" "$PROBE_SHA" \
  --cell "$OUT/s2" "$SHA2" "$PROBE_SHA"
```

## Audit trail

* `plan.json` pins the protocol, environment, codebook, public and
  private panel arrays by digest, training schedule, triple coverage
  and embedded probe. The public fields are ordered keys and values,
  addressed OP keys and tokens, and shuffled query keys. The target
  key of an OP is its public argument. Roles and block sites stay
  outside the scored call. Twins share batch shapes and have no
  cross-row operations. Saved logits restore aligned halves.
* Each seed fits SO4x3 and C (Complex) on group and cyclic streams.
  Only C cyclic enters the diagnostic gate. A closed gate leaves no
  final logits. Otherwise `summary.md` compares L=8,32,256 on the same
  page and `scores.json` contains every length, eligibility check,
  paired interval and exact-address diagnostic. Joint identifiers
  use learned correctness first. C in a role field denotes record C.
  The lag histogram records OPs strictly after the planted block.
  Stratified counts are indexed from zero. The first 24 standard
  vectors replace all addresses in forced replay. A separate observer
  snapshots reads after the planted block and checks an independently
  maintained indexed state. Diagnostic state never feeds the learner.
* The runner preserves initial and final weights, traces, full
  predictions, progress and measurements. Verification regenerates
  arrays, checks the starts, gates, file set, probe linkage and scores,
  and checks the rendered summary. Use verification on the producing
  platform. CPU replay reports start differences, maximum logit drift,
  argmax and tie changes by path without issuing a verdict.
* A changed-key Complex D4 order double hit on learned or forced
  addressing puts the cell in review. Recount includes double precision
  margins and canonical replay from counts for exact routing and
  singletons, or from the common adjacent order for learned triples.
  Broadcast and static checks reject broken pair invariances. Only two
  independently verified functional passes yield `both_pass`.

## Cost projection

Probe each distinct training and forward shape with one warm-up and
five synchronized measurements. Samples in seconds give elapsed time
including dispatch, separate table preparation, then backward and
optimizer times for updates. Backward and optimizer are within elapsed.
The projection uses elapsed alone. Record median, median absolute
deviation and peak allocation. Byte counts describe logical tensors
and bank accesses. They cannot measure cache hits or physical traffic.

Per fit the five warm shapes occur 100 times each. At each main length
there are 50 singleton and 100 three-key updates, giving 1,250 total.
At batch 192, each ordinary 1,024-bank panel uses five full batches and
64 more rows. Each 2,048-history paired panel uses ten full batches and
128 more rows. Lookup uses one singleton batch and six three-key batches.
The 44 final panels take 409 batches per fit including partial shapes.
Final calls include scoring and all five prediction paths with checks.
Each of five diagnostic panels takes two batches per seed on C cyclic
alone. The projection covers 10,000 updates, 3,272 final batches and
20 diagnostic batches across two expanded seeds. Budget separately for
generation, panel packing, startup, sealing, offline recount and optional
cross-platform replay. Report actual dispatcher overhead separately.
