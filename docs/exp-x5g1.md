# X5-G1 · Can a low-rank polynomial copy two learned transition laws?

**Proposed protocol I-035h.** The [frozen design](plan/x5-g1-affine.md) defines
the generators, comparisons, thresholds and stop rules. See [R-014](research/ideas/r-014.md)
and [R-005](research/ideas/r-005.md). [I-035g](results/x5g0-2026-12-31/README.md)
measured a synthetic harness. Here the teacher is learned, the action is continuous
and the affine state dependence is supplied. This is a compilation screen only.

## Invocation

Run from the repository root with a new output file. Use one thread.

```sh
python -m slrn.x5g1 --smoke --out /tmp/x5g1-smoke.json
```

Smoke uses 891823, one rotation teacher, both gauges, full training and calibration,
and eight paths per panel through depth 256. No learned challenger in smoke.
The formal operator alone runs `python -m slrn.x5g1 --exposure-log LEDGER --out NEW_FILE`.
The ledger must have both 891839 and 891841 RESERVED and neither DRAWN.
Check both before creating the report and append both draw records under one lock
before generation. Keep partial reports on failure. No retries or seed overrides.

## Choices frozen before exposure

- Verify the I-035g record by SHA-256. Exercise its refusal and independent truth
  rules with fixed continuous fixtures on 891823. Require C coverage on a linear
  shear with variable action, abstention on collinear states, constant actions and
  random norm-matched replies, and a faithful but truth-failing copy with a fixed
  0.02 bias. A fixture failure invalidates the run.
- Use independent tagged random streams per world. Share canonical actions and
  starts between tasks and gauges. Seen short sequences sample training actions
  with replacement. Inverse pairs use the full square. Score order twins on the
  same starts. Check uniqueness of all independent starts and actions within each
  world, hash all splits before learning, and verify both scalar recurrences.
- Fit one teacher per world and task with augmented ridge least squares. Test
  eligibility in the orthogonal gauge. The second gauge conjugates the fitted
  operator, including the bias. Require all four teachers before collecting
  any packets. Each packet supplies identical rows to all fits. The blind module
  receives observed arrays and scratch randomness only. Freeze all submissions
  before joining opaque IDs to provenance and scoring. Separation is in-process.
- Use monomials 1, x, y, x², xy, y², x³, x²y, xy², y³ of observed action.
  Each multiplies h₁, h₂, 1 in that order. OMP greedily uses absolute residual
  correlation divided by column norm, first index on ties. Scratch uses sum
  loss and SciPy L-BFGS-B without bounds, 200 iterations maximum. Record
  termination status and retain the final iterate. Record both best internal
  rank and the same-rank scratch comparison. Count a (3,3) nested direct
  rule and full joint affine as one outcome.
- Program bytes include kind and array count (one byte each), then type, ndim
  and shape (one byte per field or dimension), then C-order little-endian
  float64 values or uint8 indices. Store as base64 with hashes. Common evaluator
  frames and scoring code are outside the learned program. Every arm consumes
  observed states and actions directly. FLOPs count scalar multiplies and adds
  per path step, including residual addition. List tanh calls separately.
  The supplied oracle and native teacher are evaluator references outside fit caps.
- A call is a full 128-path d256 batch, timed once per support panel and
  averaged, including encoding and decoding. Report measured build plus projected
  calls, per packet. Count the common calibration once per standalone fitted arm,
  the full search for scratch at either rank, and zero incremental build for
  native. Report shared teacher acquisition and eligibility separately. Timings
  are descriptive. A cap violation makes the comparison unfinished. No pooled
  rescue, superiority inference or automatic release, even on all passes.

For an identical scratch rank reuse the same timed result. Treat a full cubic
direct rule as the joint affine outcome for comparisons and retain both fit logs.
Report faster controls separately. A cheaper control must clear every quality gate,
take less total time at all three horizons on every packet and use no more bytes
or arithmetic. Leave trade-offs open.
