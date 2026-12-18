# A-K D0 follow-up · 18 December 2026

**Retain native D0 and its learned gate.** None of the three changes
passed on both checkpoints. Giving each mode equal weight at the native
read length (B) reduced intact loss by 0.3270 nats on 21/22 and 0.3330
on 31/32. The [frozen protocol](../../ak-d0-followup-proposal.md)
also required a gain above 0.10 nat in isolated retrieval. On 31/32 the
estimate was +0.1029, but the adjusted interval [+0.0857, +0.1202]
spans that threshold. The size of the gain remains **unresolved**.
The lower bound falls short by 0.0143 nat.

This closes all three rules. Keep the decoder fixed. The protocol
provides no extension to more histories, another seed, an alternative
arm, combined rules or tuning. A-T stays closed, the 41/42 repeat
remains ineligible and G2b stays unchanged. Any new training would
require a separate decision.

## What changed in each replay

We used the original A-K P1 D0 weights at update 977. Each initialization
and data seed pair contributed its own 1,000 full-load far A1 histories.
We scored only the first of eight queries in each 512-token history.
All 16 writes preceded that query. The intact pass (I) kept them all.
The target-only pass (T) kept the same tokens but allowed only the
addressed write into both memories. The signed penalty P = I − T measures
the cost of the other writes. Loss is mean correct-token negative log
likelihood in nats. Lower loss is better.

| Pair | Read | I | T | P | Intact accuracy | Target-only accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 21/22 | Native | 3.6144 | 1.3300 | 2.2844 | 21.1% | 81.2% |
| 21/22 | A | 3.5552 | 0.8757 | 2.6795 | 24.8% | 92.5% |
| 21/22 | B | 3.2874 | 1.2024 | 2.0850 | 27.2% | 83.1% |
| 21/22 | C | 3.6716 | 1.3335 | 2.3382 | 19.8% | 81.0% |
| 31/32 | Native | 3.6211 | 1.2041 | 2.4170 | 20.4% | 84.1% |
| 31/32 | B | 3.2881 | 1.1012 | 2.1869 | 27.0% | 86.6% |

- **A · amplitude.** Keep each block's native direction and use the length
  of the undamped read. Mean changed/native length ratios by block were
  1.8664 and 1.7176 intact, 2.0773 and 1.8828 target-only. The isolated
  gain of 0.4543 nats came with 0.3951 nats of extra competition.
  The competition guard showed material harm and even the upper bound
  on the intact gain fell below 0.10. Stop at stage 1.
- **B · allocation.** Give each of 16 modes weight 1/16 and restore the
  native length separately per block and condition. All reported length
  ratios were within 1.1 × 10⁻⁸ of one across both checkpoints.
  Only B passed stage 1. On 31/32 reduced competition accounted for
  0.2301 of the 0.3330 nat intact improvement. Intact accuracy rose by
  6.6 percentage points. Neither observation resolves the required
  isolated gain. B still needs the learned gate to set its length.
- **C · interference.** Cap only the block 1 read at length 6. The cap
  activated on 915 intact histories and 88 target-only histories, with
  88 in common. Isolated loss stayed within the guard. Both competition
  and intact loss worsened. Stop at stage 1. A and C were skipped on 31/32.

## All decision criteria

Each benefit is the native value minus the changed value on the same
history. The isolated gain g uses T, the competition reduction c uses P
and the intact gain i uses I. Thus i = g + c before rounding.
A and B require isolated and intact gains above 0.10 and guard c
above −0.10. C requires competition and intact gains above 0.10 and
guards g above −0.10.

| Pair | Test | Benefit | Mean | Ordinary 95% | Adjusted interval | Lower bound required | Outcome |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 21/22 | A | g | +0.4543 | [+0.4261, +0.4831] | [+0.4119, +0.4986] | > +0.10 | pass |
| 21/22 | A | c | −0.3951 | [−0.4215, −0.3688] | [−0.4360, −0.3554] | > −0.10 | miss, material harm |
| 21/22 | A | i | +0.0592 | [+0.0378, +0.0806] | [+0.0265, +0.0921] | > +0.10 | miss |
| 21/22 | B | g | +0.1276 | [+0.1154, +0.1400] | [+0.1091, +0.1468] | > +0.10 | pass |
| 21/22 | B | c | +0.1994 | [+0.1576, +0.2412] | [+0.1356, +0.2641] | > −0.10 | pass |
| 21/22 | B | i | +0.3270 | [+0.2858, +0.3684] | [+0.2638, +0.3911] | > +0.10 | pass |
| 21/22 | C | g | −0.0035 | [−0.0063, −0.0015] | [−0.0083, −0.0009] | > −0.10 | pass |
| 21/22 | C | c | −0.0538 | [−0.0713, −0.0365] | [−0.0803, −0.0275] | > +0.10 | miss |
| 21/22 | C | i | −0.0572 | [−0.0752, −0.0397] | [−0.0846, −0.0305] | > +0.10 | miss |
| 31/32 | B | g | +0.1029 | [+0.0916, +0.1143] | [+0.0857, +0.1202] | > +0.10 | unresolved |
| 31/32 | B | c | +0.2301 | [+0.1883, +0.2723] | [+0.1670, +0.2949] | > −0.10 | pass |
| 31/32 | B | i | +0.3330 | [+0.2919, +0.3744] | [+0.2710, +0.3965] | > +0.10 | pass |

The paired bootstrap used 100,000 draws of 1,000 whole histories in
batches of 100, restarting PCG64 at seed 11 per pair. All contrasts
within a pair shared the draws. The family retained 18 slots even
after A and C stopped. Linear percentiles at 2.5/18 and 100 − 2.5/18
give the adjusted intervals. Decisions use strict, unrounded adjusted
lower bounds. An upper bound at or below the threshold is a miss.
An interval crossing the threshold is unresolved. Both stop the rule.
An adjusted upper bound below −0.10 marks material harm.

## Descriptive checks by first-query lag

| Pair | Lag | Histories | B intact gain (nats) |
| --- | ---: | ---: | ---: |
| 21/22 | 128–159 | 447 | +0.3444 |
| 21/22 | 160–191 | 245 | +0.3194 |
| 21/22 | 192–223 | 176 | +0.3269 |
| 21/22 | 224–255 | 132 | +0.2823 |
| 31/32 | 128–159 | 460 | +0.3540 |
| 31/32 | 160–191 | 249 | +0.2762 |
| 31/32 | 192–223 | 145 | +0.3340 |
| 31/32 | 224–255 | 146 | +0.3626 |

Accuracy and lag bins have no role in selection. The reports include
all per-bin losses, accuracies, norms, ratios or clipping counts and
benefit means. The intervals describe variation over histories for
fixed weights. Both baselines were known when the questions were
chosen. We kept the two pairs separate. The study establishes no
result for later queries, other loads or newly trained weights.

## Execution and evidence

The [runner](../../ak-d0-followup.md) at `f3c954c` used deterministic
FP32 on GB10 with autocast and TF32 disabled. The first stage 1 queue
attempt stopped before replay because the CUDA environment lacked
pytest. On retry the CPU environment ran the tests successfully.
The CUDA environment ran `--check` and the replay. The attempt that
stopped contributed no observations. No weights were trained.

Both completed stages report 1,000 exact intact predictions against the
saved outputs and zero maximum absolute loss error in I and T. All four
native means match the published [21/22](../ak-read-gain-replication-2026-12-18/first-query.csv)
and [31/32](../ak-single-write-screen-2026-12-18/first-query.csv) tables.
B's 21/22 isolated mean exactly matches the earlier
[matched uniform result](../ak-d0-diagnostic-2026-12-18/statistics.json)
of 1.2023968942388892.

| Stage | Aggregate files | Wall seconds | Peak GPU allocated / reserved (MiB) | Peak host RSS (MiB) | Private paired bytes | Report bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | [Report](stage1/report.json) · [Status](stage1/status.json) | 14.17 | 639.06 / 778.00 | 3255.02 | 1,429,118 | 50,530 |
| 2 | [Report](stage2/report.json) · [Status](stage2/status.json) | 12.90 | 639.06 / 778.00 | 3244.96 | 753,684 | 31,395 |

The report size also gives the size of its temporary file before atomic
rename. Times cover completed analysis runs, excluding queue delays and
the interrupted attempt. They support no speed comparison.

The stage 2 runner required the frozen stage 1 hash and repeated the
stage 1 decisions from its private paired rows before opening the second
checkpoint. The aggregate review checked both reports against the pinned
inventories, regenerated lag counts, reconciled weighted means and
recomputed all decisions from reported bounds. The private rows and
logs stayed on the execution host, so the review could not independently
resample those rows. The SHA-256 values below identify the files.

| Stage | File | SHA-256 |
| --- | --- | --- |
| 1 | report.json | `bba89f654f5005e6582a06a485177777a85d50898f461bc541bbf6e07a1632c4` |
| 1 | status.json | `2fabce4f1207d27402360aee28335b570be8e92bddbd50cd96f1181e79269acb` |
| 1 | paired.jsonl (private) | `31589206396328624288cdf0f3cd85ae609685e68259d8b00ecc784a27f2563d` |
| 2 | report.json | `2899b67d41c5e83ed2c30ea1b68b7ca2ae019249904efb8807f02b392697eaa0` |
| 2 | status.json | `f369e7f1943c2343d3b8984c352e7173fd1f925f22c9139d0feeff1c3e745d9d` |
| 2 | paired.jsonl (private) | `e917eb9d538e30e61e0d38d1c3976c3c29257f52986a7b76a3bdf0bc402e2a9c` |
