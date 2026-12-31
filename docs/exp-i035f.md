# I-035f · Conditioning and transport on T1

Follow [design 2](plan/x4r-layout-t1-drift.md) and [I-035c](exp-i035c.md) sampling,
split checks and pins. Use `python -m slrn.i035f --smoke --out NEW_FILE` with the
original Stage 1 artifacts. Smoke uses 891823, 16 paths, 16 plane turns and 32
paired resamples. For reserved 891837 use `--exposure-log LEDGER` in place of
`--smoke`, 512 paths, 512 separate turns and 2,000 paired resamples. Preserve
failures. Only complete formal results count. One CPU thread, no training or adoption.

Use all 64 prefixes. The native and shadow decompositions each start from their own
encoded truth, with native rounded and shadow fp32. Check both against actual model
steps. Use float64 for accounting and the analytical readout of defect vectors.
Exclude local sensitivities if either vector has norm below 1e−6 and count them.
Score absolute error at 180° for near-zero predictions. Omit gain only for a zero
initial defect. Report null summaries for empty subsets.

The four float64 arms share the same unprojected shadow start. Interpret plane
results only where both I-035c and the new reliability gate pass and every compressed
step on the paths has positive determinant and minimum singular value ≥1e−6.
Retain all other rows as diagnostics. Contrast names give the left p95 minus the
right p95 at d64. Only the successive ladder contrasts test the proposed coupling,
contraction and phase screen. Use no held-out operations or new fitting of weights.
