# Track B · STOP registration and verification

[Draft A](track-b-stop.md) is frozen byte for byte on bc20efd. Its
SHA-256 starts with 573b0f2e. The new pin includes the entire original
iteration pin, the draft, this runbook, tests and new source. Use Python
3.12 in the iteration environment. Set PIN from the reviewed digest.
Use fresh directories outside the checkout under OUT. Retain the printed
digests, stdout, stderr, status, dispatch times and any interrupted
attempts separately. No rerolls or automatic dispatch.

## CPU fixtures

Use each producing command's report digest in subsequent checks. The
835100 smoke uses five updates per arm, 16 examples or pairs per panel
and 100 bootstrap draws. Ignore fixture scores and projected time.

```sh
python -B -m pytest -q tests/test_stop.py tests/test_iterations.py
python -B -m slrn.stop_run pin
python -B -m slrn.stop_run smoke --out "$OUT/smoke" --source-sha256 "$PIN"
python -B -m slrn.stop_run verify --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
python -B -m slrn.stop_run replay --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
```

## After implementation review and separate GB10 probe approval

```sh
python -B -m slrn.stop_run probe --out "$OUT/probe" --source-sha256 "$PIN"
python -B -m slrn.stop_run verify --out "$OUT/probe" --report-sha256 "$PROBE_SHA"
```

835200 uses the full disposable streams and panels with twelve updates
per fit. Review projection.json. Add 1,238 times each arm's median
synchronized update time after the first two updates to elapsed time
through stream regeneration and recount. Double for two seeds. Early
weights may understate later costs. Report actual elapsed time, peaks,
verification, replay and dispatch separately. Ignore probe accuracies.

## After cost review and separate screen approval

```sh
python -B -m slrn.stop_run screen --out "$OUT/screen" --source-sha256 "$PIN" \
  --probe "$OUT/probe" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.stop_run verify --out "$OUT/screen" --report-sha256 "$SCREEN_SHA" \
  --probe-sha256 "$PROBE_SHA"
python -B -m slrn.stop_run replay --out "$OUT/screen" --report-sha256 "$SCREEN_SHA"
```

One screen verifies the disposable probe and embeds its sealed plan,
measurements, projection and report. It fingerprints both data streams,
fits S then S+ for 835300 and again for 835400, then evaluates all four.
Each seed-arm-training archive stores mean CE, R, optimized total and
pre-clip norm in that order. The shared work entry counts dense S read
and bank operations. R adds training arithmetic only. The inherited
manifest field u4_full_stream_tokens describes four-hop token exposure
in the generated banks. Both fits train only at K≤2.

Read scores.json per seed. The gate counts use K4 then K8, so 10 is a
loss and 01 a recovery. Report loss reduction as S losses minus S+
losses. The comparison gap is S+ minus S at K8 in percentage points on
common K4 hits. A zero denominator in the original sample or any
resample leaves the interval unresolved. The two-seed functional and
comparative conclusions are separate. See the draft for all thresholds.

Verification requires exact starts on a compatible CPU platform, complete
files, regenerated data, valid traces and an offline recount. A failed
verification leaves claims unresolved. CPU replay is diagnostic only.
It compares saved and recomputed FP32 predictions and independently
follows integer links in FP64 on D4 last-hop pairs through K=8, recording
both STOP residuals, lost-pair logit changes and signed target margins
(target minus best competitor). Check both arms and both seeds. Preserve
platform discrepancies. These checks cannot authenticate elapsed time
or reconstruct the training trajectory.
