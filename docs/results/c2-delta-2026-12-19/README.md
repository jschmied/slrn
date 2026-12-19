# A-K exploration · Calibrated C2 and delta writes

**Calibration reproduced. Device results pending.** Compare C2-0 with
archived gained D0 and native M0, and Delta with that same M0. Use
initialization 21, training stream 22, update 977 and all seed-92
functional histories. Each comparison has one fit pair. Reusing the
screen makes these exploratory observations. No performance threshold
or proxy determines whether training continues.

- **C2-0.** The [calibration](../../../slrn/ak-c2-gain-21-22-v1.json)
  reproduced the original D0 gain bits on the 64 seed-11 one-write
  calibration examples. Sequential C2 gains 86.49549 and 82.39767
  matched M0 read/local RMS ratios 0.15336 and 0.14295. This matches
  initial average strength on that fixture only.
- **Delta.** Keep M0’s two independent 16×16 FP32 matrices, projections
  and reads. Each write adds β k (v − kᵀS)ᵀ to S with a unit key and
  no global decay, following the [delta rule](https://arxiv.org/abs/2406.06484).
  Each block learns a zero-initialized, bias-free scalar projection of
  the RMS-normalized public write key embedding followed by a sigmoid.
  β starts at 0.5. This adds 512 parameters and dependent work per
  write, with no extra persistent state. Check initial read strength
  against seed-21 M0 on eight short one-write fixtures.

Read far A1 at 1, 4, 16 and 32 writes alongside the full capacity
curve and near costs. Report intact hits, NLL, strict first-query
switches on payload substitution, paired gains and losses, read/local
RMS and Delta β. Split recall at 16 and 32 by target write order to
detect losses on older writes. These comparisons cannot isolate the
effects of read scale, binding or recency.

## Private runner

Use the original GB10 environment, original gain-v1-r21 archive
containing D0 and M0, and the [functional CPU receipt](../functional-isolation-2026-12-19/README.md)
with its audit. Set a fresh private output root and keep the same
clean source revision. Invoke each stage under its allocation.

```sh
python -m slrn.c2_run --stage "$STAGE" --root "$ROOT" \
  --archive "$ARCHIVE" --cpu-root "$CPU" --cpu-sha256 "$CPU_SHA" \
  --dispatcher-id "$TICKET" --remaining-seconds "$SECONDS_LEFT" \
  ${PREVIOUS_SHA:+--prior-sha256 "$PREVIOUS_SHA"}
```

Run `preflight`, `fit`, then `screen` (caps 900, 2,400 and 3,600 s).
Unset `PREVIOUS_SHA` for preflight, then supply the previous successful
`report.json` digest. The runner checks parity, exact restart, input
and checkpoint hashes and leakage. `screen/screen/decision.json`
contains the descriptive comparisons. A full allocation charges
40,960 disposable and 8,003,584 training positions, leaving 3,492,352.
