# Frozen A-K test at 64 writes

At 32 writes the wider b10 met the oldest-quarter margins against M0,
with an [excess age penalty](results/ak-capacity-2026-12-20/README.md)
still visible. Does a deficit return when 64 writes compete for 64 key
dimensions? Keep all twelve fits frozen. Both stages reserve zero training
positions. The remaining 2,432 positions stay unspent.

## Dispatch

Use one clean revision on the original single GB10 environment. Keep
single-thread BLAS for parent and worker. Supply the complete wide archive
from `48b282306d2b3aaa0bcee8ca94472512d9900136` and capacity archive from
`fa6ec6f72f21048fed16e2f2f6de3d51f0793110`, including all checkpoints.
Choose a fresh private destination outside the checkout and both archives.
Plan SHA256 is `9534d70f1382fa9d24e93cef624b2f3317e4f15c49758c70e6ef05ca60733d35`.

Use separate dispatcher tickets and current remaining times. Allow the full
900 seconds for preflight and 5,400 for screen when possible. Each cap
includes archive checks and 30 seconds for cleanup. Admission uses at least
240 and 1,800 seconds respectively, plus cleanup and guard overhead. For the
screen it also requires 1.35 times the forecast plus 300 seconds. The forecast
doubles the archived four-pass cost to allow for twice as many writes.

```sh
python -m slrn.load64_run --wide-root "$WIDE" --capacity-root "$CAPACITY" \
  --root "$OUT" --stage preflight --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Preflight authenticates both report chains, file inventories and all twelve
restores. The first 32 seed-196 histories must reproduce the archived joint
rows byte for byte, including edits and leakage checks. Their SHA256 is
`81d1eae5134525992a643f88f016964b130b0fce0e2f8c640a0c26bd7bd72265`.
Only after success use the printed **report** digest for the screen.

```sh
python -m slrn.load64_run --wide-root "$WIDE" --capacity-root "$CAPACITY" \
  --root "$OUT" --stage screen --prior-sha256 "$PREFLIGHT_SHA256" \
  --dispatcher-id "$TICKET" --remaining-seconds "$REMAINING"
```

Preserve both stage directories, logs and any partial evidence. Stop on
failure or interruption. A passing report certifies execution and replay.
Read the scientific outcome separately under `screen.decision`.

## Primary question

Use seed 198 once for 16,384 full-load A1 histories with 64 distinct writes
and eight far queries each. Score the same histories on M0 and b10 at both
widths in batches of 32. For each history edit one queried payload with
XOR mask `1 + index % 255`. PCG64(3744) shuffles 2,048 edits per query slot.
Require both targets to rank strictly first for joint switch credit. Reject
memory-off changes above 1e-5 at the selected query.

Compare b10 minus M0 at K=64 on chronological writes 1–16. Compute accuracy
in percentage points and NLL in nats per eligible query. Give each of the
three fitted pairs equal weight. Detect a deficit if the accuracy interval
lies below zero, the NLL interval lies above zero and at least two of the
same pairs have both adverse point signs.

Separately, the gap is within margin if the accuracy lower bound exceeds
−0.5 points and the NLL upper bound is below +0.02 nats. It is clearly
outside if the accuracy upper bound is at most −0.5 or the NLL lower
bound is at least +0.02. Otherwise the margin is unresolved. A detectable
deficit can still be within margin. No outcome authorizes a fit.

## Secondary comparisons and balance

Retain absolute ranks 1–8, all quartiles, overall accuracy and NLL, slot NLL,
strict switches, paired gains and losses and the interaction across widths.
Compare the fresh quarter and absolute cut separately to seed 196 ranks 1–8
at 32 writes. Each cross-load change subtracts the archived b10 minus M0 gap
from the fresh gap. Report matched write-to-width ratio (32/32 to 64/64)
and both fixed widths. Arrays list accuracy then NLL.

Use 10,000 whole-history draws with query counts recomputed on each draw.
Share PCG64(3726) draws across fresh within-load effects. Cross-load changes
use two independent PCG64 streams spawned from SeedSequence(3745), sharing
draws across pairs, widths and cuts within each load. Linear percentile
intervals are nominal 95%, conditional on these fits. Secondary comparisons
are exploratory.

For each cut report lag bands 128–159, 160–191, 192–223 and 224–255 crossed
with all eight query slots, mean lag shift and total variation. For a
descriptive sensitivity check on the matched ratio, retain cells with at
least 20 queries in each sample and normalize the smaller of the two cell
fractions across retained cells. Report coverage and common mass. Leave
standardized estimates empty if there is no support. This adjustment cannot
remove differences within bands or isolate bytes from changes in projections,
calibration or history layout.
