# Stage 2 · Separate projection direction, relative strength and site

One frozen offline diagnostic on the 256 original development histories.
No fitting, additional data, selection, scale search or held-out use.
Estimate 1–2 GB10 minutes. Keep batch 0 (16 histories) and require
1.25 × its time × 15 plus 30 seconds to fit in the remaining time.
Use a 600 second parent deadline including setup. Stop for review.

## Fixed inputs and controls

Pin the [screen](adapter-stage2.md) at b7d1c94, report SHA256
`2f4cdebe831da0fb575ca8bce1e4c9f85d578e140816cdcc3bccfbe4a744968f`,
and the [trace](adapter-stage2-trace.md) at a0ffafb, report SHA256
`3deb2930feaba784396b6b370953260fd146a117987463ed4134fca9dd3dcc2f`.
Use the same COMMON head, explicit 16-row BF16 KV, clean questions,
original 128-vectors and four projections. Verify receipts and slot
identity. Replay native KV, A, B and C on original and shuffled inputs,
and bypass on both sites. Require exact full-vocabulary top IDs and
per-question cross-entropy against the screen and exact native clean
probes against the trace. Reject drift, incomplete batches or nonfinite
values. Use C only as a native control.

## Twelve cells

For each question and retrieved vector v, obtain FP32 deltas d from
the frozen projections including their native positive scales. Let hH
be the clean answer delimiter after final RMSNorm and hL the clean
delimiter after block 26. Cross direction D in {KV, A, B}, magnitude
source M in {KV, A} and site S in {H, L}. H denotes H2.

    ratio(M) = norm(dM(v)) / norm(hH)
    delta(D,M,S) = dD(v) / norm(dD(v)) × ratio(M) × norm(hS)

Reject zero norms. Use dM directly on both native H diagonals and
require identical results to the independent native path. Check ratios
before rounding (relative error at most 1e-5). Cast the delta to BF16,
add once at the delimiter, finish the frozen suffix and vocabulary head.
Record requested and realized ratios using the actual change after
addition. Do not normalize the H output again. For every cell and
native path rotate the stored bank by +1 as a separate wrong-slot
control, keeping the key lookup fixed. Recompute **both** direction
and magnitude on that substituted vector. No labels enter the swap.

## Read the result before proposing any training

Report **all 2048 first**, then the original 1018 recoverable, 793 shared
misses, 57 all-correct and 180 mixed. Keep every cell. Compare paired
full-vocabulary hits, rescues, losses, CE and gold margins against space
and the strongest other listed value. Show native controls, bypass and
wrong-slot outcomes. The strata condition on native outcomes. Only
the overall counts guide these descriptive decisions.

- The original KV−A gap is 1024 hits. At H, compare KV direction minus
  A at each common magnitude. If both exceed 512 hits, prioritize learned
  **direction**. Next training question would be whether a longer H2 fit
  closes the gap under matched data and an explicit schedule control.
- At H compare KV magnitude minus A magnitude for each of the same
  two directions. If both exceed 512 hits, prioritize **strength**.
  Next compare a fixed relative-norm bridge with the native parameterization
  under identical H2 training steps, seeds and histories. This is a
  per-question intervention. It does not identify a global scalar.
- Compare H minus L at each of six fixed direction/magnitude pairs.
  Require the same sign and more than 1 percentage point at every pair
  for a consistent **site** preference. Prioritize a matched training
  comparison at that site. If A favors H and B favors L at both magnitudes
  by over 1 point, flag **site specialization** and retain both sites in
  a matched fit. Show A minus B at each site and magnitude. A and B have
  matched training budgets. KV has a different training history.
- Report all triggered patterns, sign reversals and exact ties. Otherwise
  call the corresponding question mixed. Never choose a best cell.
  Flag any cell or native reader whose wrong-slot hit rate exceeds bypass
  by over 1 point, or whose clean hits fail to beat both controls. Flag
  any requested ratio missed by over 1% after BF16 addition. Review flags
  before using any pattern for training. A collapsed transfer cell alone
  cannot establish a worse trainable site. These cutoffs guide follow-up,
  without significance claims. This run authorizes no training.
