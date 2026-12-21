# Stage 1 · frozen write order and edit drift

The [interference panel](adapter-interference.md) found an accuracy gap
of 51–52 points for chronological delta when the same-relation competitor
came before the queried write versus after it. Fixed and quadratic gaps
were within 1.2 points of zero. These development observations motivated
the following predeclared comparison. All heads and fits remain frozen.
Keep test and confirmation sealed.

## Run

Use the original screen environment and local 1.5B snapshot. Keep all
three existing input directories intact. Choose a fresh output directory.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.write_order --snapshot "$LARGE" --screen "$RUN2/screen" --selection "$RUN2/selection" --interference "$RUN2/interference" --out "$RUN2/write-order"
```

Allow **1.5–3 minutes on an idle GB10**, 100 MB compact outputs and a
480 s deadline including planning and worker startup after parent imports.
The prior worker took 54.03 s including a 28.31 s dev plan and 16.35 s
feature cache. The new solves, control, checks and statistics are estimates.
Reuse the 163,577,856-byte BF16 dev cache across all routes and heads.
Compute 501,276 useful lower positions (511,680 padded) and 7,298 additional
useful positions for the first-batch check. No updates, upper layers,
vocabulary logits or teachers.

## Frozen panel

Pin the completed screen, selection and interference artifacts, environment
and prior source trees. Reproduce the prior 372 selection and 560 interference
fields before evaluating new reads. Require exact integer metadata and top
predictions, identical shapes and dtypes, and absolute drift ≤1e−5 per
floating value. Check isolated suffixes, label alignment, causal pre-value
features, reset and predecessor independence. Use all 512 development
histories in the registered donor order and all three heads in GADD,
GDELTA, COMMON order.

Keep unit pre-value keys K and isolated queries q. U contains projected
writes with the frozen training mean μ subtracted. Only the completed
matrix crosses the boundary to the eight questions. All writes and matrix
products use FP32. Add μ in FP64 for the audit to preserve tiny products
through the offset round trip. Round the sum to FP32 before the same
direct V decoder as in the original fixed route.

1. **Reverse scan control.** Run the same unit delta recurrence on the
   extracted K and U rows in reverse. Preserve the causal model inputs
   and chronological indices. Read qS. Check the effective coefficients
   qKᵀ(I + strictly_upper(KKᵀ))⁻¹ by right triangular solve.
2. **Ridge, primary.** Fix λ = 1/16. Factor KKᵀ + λI by Cholesky once
   per prefix for the three head writes. Solve for B with right hand
   side U. Store S = (1 + λ)KᵀB and read qS. This preserves single-key
   gain for unit keys. Check against the independent primal expansion
   (1 + λ)q(KᵀK + λI)⁻¹Kᵀ and rebuild with reversed rows to check order
   invariance. The retained matrix is 64 KiB, as for reverse delta.
   This batch write additionally needs all 16 rows and temporary solve
   workspace on the write side.
3. **Centered cross-product control.** For key k use h = k − mean(K)
   over the same history, subtracting a common reference before averaging
   to reduce cancellation. Write the outer product of features and the
   centered value. The features are kᵢhᵢ and (kᵢhⱼ + kⱼhᵢ)/√2 for i < j.
   Use the previous symmetric square query features. Verify coefficients
   aᵢ(aᵢ − mean(a)) for a = qKᵀ. This retains 8,256 × 128 FP32 entries
   or 4,227,072 bytes, 64.5 times the primary state. Stream batches of 16
   for one head and side at a time.

Rebuild original, edited and deranged prefixes independently. Swap whole
original states across adjacent donor pairs, retain the recipient question
and require constant zero-state outputs. Check FP64 expansions per history
against the centered predicted signal. Require relative Frobenius errors
≤1e−5 with denominator floor 1e−8, including the ridge state permutation check.

## Readout fixed before the GB10 run

Use seed 65 and 10,000 resamples of the 256 donor pairs for two-sided
95% percentile limits. Recompute masked denominators within each resample.
Keep all heads and descriptive slices visible. Intervals are exploratory,
without multiplicity adjustment.

- For each head compare original accuracy when the same-relation
  competitor is **earlier minus later** than the target in the original
  chronology. Require positive forward lower limits and negative reverse
  upper limits on every head to support scan overwrite. Positive lower
  limits both ways across heads indicate a persistent order effect.
  Otherwise record inconclusive. The split is observational. Changing
  scan order preserves position-dependent causal features.
- Score each new route using the [same gates](adapter-interference.md).
  Require original suffix and relevant donor and zero upper limits ≤1%.
  Stop for control review on failure. For each head require lower limits
  ≥0.20 for original gains over donor, zero and wrong-original, reassigned
  accuracy ≥0.20 lower, strict ≥0.30 lower, collateral ≤0.05 upper and
  paired original gain over fixed ≥0.20 lower. Use 4,096 original and
  reassigned questions, 4,088 changed labels for wrong-original, 512
  strict switches requiring both answers correct and 3,584 other queries
  for collateral.
- Reverse only diagnoses order. If ridge passes all heads prioritize a
  separate same-size proposal. Otherwise if centered passes all heads
  investigate compression. Record partial passes as mixed, or neither.
  Every outcome stops for review. Only the original model gate can
  advance a candidate.

After prediction, use each route's explicit coefficients to compute the
per-row change bᵢU′ᵢ − aᵢUᵢ between edited and original reads. Save each
row norm, the edited contribution norm, the norm of the sum of all other
contributions, their inner product and total norm. Check the squared-norm
identity including twice the inner product. This measures cancellation
and downstream effects together. The changed record's value and addressing
can both change. These audit quantities never enter a prediction.

## Receipts

Expect rc 0, printed `stop_for_review` and SHA-256 of `report.json`,
and no `interrupted.json`. Preserve stdout, stderr, `progress.jsonl`,
`worker-stack.log` and any failures.

- Check `plan.json` for prior report pins `9bb58d7b…`, `6268ade4…`,
  `7b758894…`, prior scores `712c51c7…`, source, environment, manifests,
  λ, heads and state sizes. Verify plan, completed and scores digests,
  staging, peak memory and elapsed time.
- Require true `frozen`, `controls_checked`, `label_invariant`,
  `anchor_reproduced` and `interference_reproduced`. Inspect
  `anchor_drift` and `interference_drift`. Expect `updates=0`,
  `questions=4096`, `changed=4088`, `audit_positions=7298` and
  `cache_bytes=163577856`.
- Load `scores.npz` with `allow_pickle=False` and pass its dictionary to
  `slrn.adapter.write_order.metrics.summarize`. Compare every returned
  field against the report. Inspect `interference`, new `routes` with
  slots, errors, probes and paired gaps, `passes`, `clean`, `order_result`,
  `interpretation` and `decision`.
- For fixed, delta, quadratic, reverse, ridge and centered, `slices`
  gives per-head order contrasts, quarter counts and edit groups.
  Quarter flips count all prediction changes. For collateral use the
  disjoint unedited groups name, relation and other. Before/after refers
  to target position relative to the changed row. The flipped and stable
  groups exclude the changed question. Each NPZ `<head>/<route>/drift/rows`
  array has shape 512 × 8 × 16 in original write order.
