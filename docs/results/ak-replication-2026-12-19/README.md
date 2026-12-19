# A-K replication plan

## Why three endpoints

The [first sweep](../ak-sweep-2026-12-19/README.md) at commit
`17c7341` selected calibrated Delta-b10 on initialization 21, training
stream 22 and screening histories 92. At 32 far writes it scored
5,866/8,000 versus M0's 5,419. That gain splits into **152 fewer hits**
on queries targeting writes 1–16 (2,992 queries) and **599 more hits**
on writes 17–32 (5,008 queries). Strict first-query joint switches
fell from 482 to 453 per 1,000 histories. Across the two blocks b10
uses 514 more parameters, with the same 1,024 matrix bytes per block.

For the [frozen follow-up](../../../configs/replication.json), report
each new initialization (23 and 24) against its own M0 at 977 updates.
Keep all three A1 far/32 outcomes visible for each pair.

1. Accuracy over the eight queries per history.
2. Accuracy on queries targeting the first 16 writes in original order.
3. Fraction of histories with strictly top-ranked correct first answers
   both before and after the payload edit, using the full model.

Each contrast is test minus reference in percentage points. Sample
1,000 whole histories with replacement per draw. Reuse the same 10,000
draws across models and endpoints (NumPy PCG64 seed 3628). For the
first half, divide total hit differences by total eligible queries in
each draw. Report nominal two-sided 95% percentile intervals. These
intervals describe history variation conditional on fitted models.
Initialization 21 is the selection run. Training and evaluation data
are shared, and there is no adjustment for selection or multiple tests.
Report each initialization separately. There is no pass threshold on
model quality.

## Other contrasts

- Compare Delta-b10 at 32×16 with archived M0-32×16. Both use 2,048
  matrix bytes per block. The wide Delta pilot still targets the common
  A-K M0 read/local ratio. Gain is active throughout training and evaluation.
- Compare Delta-b10-long at 1,954 updates with archived M0-long at 1,954
  and with its own 977 snapshot. Compare that midpoint with archived
  Delta-b10 to detect drift. Only this trajectory needs a fresh prefix.
- Compare M0-16×32 with archived M0-32×16 at 512 matrix elements.
  Their extra trainable parameters relative to M0 are 16,384 and 8,192
  respectively. A shape effect can include a change in projection cost.

## Running on the archive host

Use `python -m slrn.sweep_run` with the original archive, CPU evidence,
C2 and aspect roots. Add `--sweep-root` pointing to the complete first
sweep directory and `--config configs/replication.json` on all stages.
Use one fresh private output root. Pass the immediately preceding new
report digest via `--prior-sha256` for fit and screen. The stage caps are
1,080, 3,600 and 3,600 seconds, subject to remaining allocation.

The previous screen SHA-256 is
`bfee011ffc10daf1e23b7d344ea24d0a5f88689d7d6548a0fc7fc0b44280253b`.
Keep its original tensors and paired files in place. The reader checks
the linked reports, inventories and configuration, then joins predictions
by history and query. It reuses 18 existing scores, computes seven new
snapshots and repeats the M0 reversal control. The analysis is in
`screen/report.json` under `bootstrap.contrasts`.

| Reservation | Positions |
| --- | ---: |
| Six disposable probes | 122,880 |
| One new three-pass wide Delta calibration | 98,304 |
| Seven 977-update intervals at 4,096 positions per update | 28,012,544 |
| **Total** | **28,233,728** |

The three 16×16 b10 fits reuse the verified seed-11 pilot. Their
calibration records retain its original position count as provenance.
Only the wide arm incurs fresh calibration work. Screening uses the
existing evaluation accounting. There are no replication results yet.
