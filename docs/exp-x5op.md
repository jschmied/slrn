# I-035i · Does adapting action features improve faithful T2 replacement?

**Proposed screen.** The [reviewed design](plan/x5-operator-replacement.md)
defines the prior art, comparison, ceilings, gates and accounting. See
[R-014](research/ideas/r-014.md), [I-035h](results/x5g1-2026-12-31/README.md)
and [I-035e](results/i035e-2026-12-31/README.md). Classical controls matched
the previous compiler. The question here is whether learning the action features
adds anything for the eight frozen T2 L-orth fits under the same observation
budget. Both arms receive privileged latent access and an orthogonal update
prior. Even a separation could reflect the teacher's GELU architecture.

## Invocation and exposure

Run on CPU from the repository root with a fresh file.

```sh
python -m slrn.x5op --smoke --out NEW_SMOKE.json
```

Smoke uses 891823, full calibration, 16 validation paths through d64 and
the first pinned fit. If the Stage 1 ledger directory is absent, only smoke
may use the explicitly marked `planted_exact_t2` fixture. A present ledger
must verify. A planted smoke does not verify GB10 artifacts.

Formal operator only after smoke and reservation of 891842.

```sh
python -m slrn.x5op --exposure-log LEDGER --out NEW_FORMAL.json
```

Verify the Stage 1 pins through `orth_validation.pinned` before consuming
the reservation. No alternative checkpoints or seed overrides. Keep the
partial report on any abort. Do not retry a draw. No sealed panels.

## Locked choices

- Independent tagged substreams separate fit, check, held paths, starts,
  frames, probes, random features and opaque IDs. A fixed synthetic
  preflight on 891823 precedes model queries. Source and split hashes
  precede observations. All submissions freeze before scoring. Separation
  is in process. Only the masked triples and random-feature initialization
  reach the fit module.
- Each fit shares 320 actions × four probes across procedures. Replay the
  native action on those same columns as a verification expense. Recover
  proper rotations by SVD. Use complex Schur decomposition for the principal
  logarithm of normal matrices and verify the skew exponential round trip.
  Withhold log fits on chart failure. Retain the matrix diagnostic.
- Use augmented float64 least squares with an unpenalized last column.
  Differentiate the minimized ridge loss through the feature map using
  stationarity of the readout. Use unbounded L-BFGS-B, up to 200 iterations,
  `ftol=1e-15` and `gtol=1e-12`. Keep finite iteration-limit solutions.
  A failed optimization makes the comparison unresolved.
- Select on 256 check transitions using deployed fp32 operators. Keep all
  trials. Rank by p95, bytes, then larger λ, then fixed enumeration order.
  The selected regression pays for all four searches. Adaptation pays for
  frozen selection. Each program stores a version, basis ID and array count
  (one byte each), then two one-byte dimensions per array and little-endian
  fp32 entries. Count all first-layer weights even when fixed. The evaluator
  owns the gauges and the unchanged encoder and decoder.
- Score the two views separately at d1, d16, d64 and the two orders of the
  first pair on 512 paths. Reuse the forward d2 prefix. Signed SU(2) d64
  discrepancy drives the separation count. Missing coverage cannot count as
  a deep miss. Any single competent classical procedure passing all eight
  vetoes a learned-feature necessity claim. Never pool across methods.
- One call includes initial encoding, action and state frame transforms,
  64 steps and endpoint decoding. Intermediate scoring and reversed pairs
  are verification costs. Count scalar adds and multiplies including ones,
  and list GELU, matrix exponential or proper SVD projection separately.
  Record acquisition and replay separately from recurring execution.
  Timings and projections are descriptive. No speed or superiority verdict.
