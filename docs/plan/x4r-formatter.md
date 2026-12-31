# I-034j · Does fixed spacing preserve binding and relevant evidence?

Design for [R-030](../research/ideas/r-030.md). One CPU thread, estimated
1–3 minutes and 2 GB host, no GPU, training or test exposure. One formal draw.

## Rationale

Reported externally, [Liu et al.](https://arxiv.org/abs/2307.03172) observe
position sensitivity on key-value retrieval, and [Zhang and Nanda](https://arxiv.org/abs/2309.16042)
show how corruption and scoring affect activation patching conclusions.
Measured in SLRN, [I-034i](../results/i034i-2026-12-31/README.md) failed the
cross-fit query-transfer screen. [I-034h](../results/i034h-2026-12-31/README.md)
scored 30.75 and 31.75 of 32 on spaced W3, but each of its 23 masks lost a
success on relevant evidence. The open question is whether the same fixed
formatter works across both offq fits and preserves those guard successes.

## Locked comparison

Use all four [I-034d](../results/i034d-2026-12-31/) 100k fits, base and offq
for 891815 and 891816. Require pinned manifest, hashes and strict CPU loading.
Use the [I-034h panel](../exp-i034h.md) with the historical checks through
[I-034i](../exp-i034i.md), including its 2,016 fingerprints. Exclude only
unused optional variants under the inherited paired exclusion rule and log them.
Abort on any remaining historical, cross-pair or guard collision. Require the
solver certificate, no query disclosure and train families only.

For each compact sequence of n records, place them in order at zero-based
`rint(linspace(0,19,n))` after the query. Only padding moves relative to the
records. Keep all other slots masked. Require identical unpacked records and
query. No donor, learned mask, role, content or fit selection.

- All 32 binding pairs, both sides and four common orders. Compare compact
  M0 (W3) and M7 (W0 direct rewrite) to their spaced versions. Verify both
  against [I-034e](../exp-i034e.md) F3gap at n=13.
- Also format every guard in its original order, 128 d2_hop1 (14 records)
  and 128 changed queries (13 records, first two queries on each side).
- Check native, replay and decomposed logits for compact and spaced. Require
  float64 maximum disagreement below 1e-6 and matching FP32 exact and forced
  decisions. Score FP32. Count exact, forced, wrong commits and abstentions.

## Decision fixed before exposure

Count a binding success only when both sides are exact, with abstentions failing.
Average four orders per pair and sum over 32. For spaced minus compact use
2,000 shared whole-pair resamples from `default_rng([seed,911])`.
Require **each offq fit** to score at least 28/32 on spaced W3, gain at least
4/32 on W3 with strictly positive 2.5th percentile, and have nonnegative W0 gain.

Veto **any** loss of an individual compact exact or forced-choice success on
either guard set for **any of the four fits**, even if another row improves.
Record the lost row indices. Each fit and guard set must have actual movement
on every row and at least one baseline success to preserve (exact or forced).
Report zero baselines separately. Failure or vacuity holds X4-R until a new
capability question arises. A pass supports only this train-family formatter.
No shared mechanism claim, B2 nomination or release of the I-034b hold.

## Run

```sh
python -m slrn.i034j --smoke --out NEW_SMOKE
python -m slrn.i034j --exposure-log LEDGER --out NEW_FORMAL
```

Smoke uses 891823, four pairs, 16 rows per guard and 100 resamples with the
screen disabled. After successful smoke and review, formal uses reserved 891843.
Require a fresh path and the locked ledger entry before sampling. Preserve failed
and partial reports. Only a complete formal report can decide. No redraw.
