# A-T shifted controls v2 · 19 December 2026

**PASS for the seed-12 control screen.** Global T0 answered all 10,000
distant queries correctly. Local T1 answered 46 correctly and showed no
logit change when the distant target value changed. Both models answered
all 8,000 near queries correctly. All registered checks passed at 977
updates.

This closes the [v2 control test](../../at-redesign-proposal.md#confirmation-amendment-for-at-shift-v2).
The native A-T stop and the [v1 STOP](../at-shift-2026-12-18/README.md)
stand. The data, initialization and negative-control rule changed since
v1. Comparing the two decisions cannot isolate the effect of any one
change. H2-T remains unanswered. Holdout and spacing stay sealed.

## Validation and positive controls

Both controls rotated queries by the public requested offset. Keys and
visibility stayed on the original timeline. T0 could see distant targets
at lags 128, 160, 192 and 224. T1 could reach at most 62 positions through
two local blocks. Near requests used lags 8, 16, 24 and 31.

At four writes both deciding validation cells reached 1,000/1,000
(T0 seen and T1 near). This locked both controls before the screen.
Across the eight loads, T0 was perfect in both bins and T1 was perfect
near. T1 seen validation ranged from 2 to 7 hits per 1,000. Each model
trained on the same 7,816 histories, or 4,001,792 positions. Including
the native and v1 runs, A-T has used **36,012,032 training positions**.

- In the scored sweep, T0 near and seen and T1 near reached 1,000/1,000
  at every load from 1 through 128 writes. T0 also reached 1,000/1,000
  on each separate seen replication at two and four writes. T1 near
  answered 1,000/1,000 correctly on the **edited** labels at four writes.
- On the independent intervention histories, T0 near, T0 seen and T1
  near each answered 2,000/2,000 requests at two writes and 3,000/3,000
  at four. In every such cell all 1,000 histories passed both the
  original/alternative pair and the full set of requests.
- T1 seen interventions scored 6/2,000 and 12/3,000 respectively, with
  zero fully correct pairs. These diagnostics are outside both statistical
  gates. Repeated requests share one history.

## T1 seen negative control

The pooled accuracy was **46/10,000 (0.46%)**. The upper endpoint of
the two-sided 95% bootstrap interval was **0.60%**, below the 1.390625%
ceiling. The 10,000 draws used seed 11 for resampling, with 250 original
histories in each of 40 groups defined by stream, load and requested
offset. The data and initialization seed was 12.

The per-cell veto uses the inclusive upper tail under a binomial model
with 1,000 trials and hit probability 1/256. A tail below 0.005 stops the
screen, beginning at 11 hits. Each row has 1,000 original histories.

| Series | Writes | Hits at 128 / 160 / 192 / 224 | Hits | One-sided tail |
| --- | ---: | --- | ---: | ---: |
| Sweep | 1 | 1 / 0 / 0 / 1 | 2 | 0.901753 |
| Sweep | 2 | 1 / 0 / 2 / 0 | 3 | 0.748408 |
| Sweep | 4 | 1 / 1 / 1 / 2 | 5 | 0.352818 |
| Sweep | 8 | 0 / 3 / 2 / 0 | 5 | 0.352818 |
| Sweep | 16 | 1 / 1 / 1 / 1 | 4 | 0.548358 |
| Sweep | 32 | 0 / 1 / 0 / 2 | 3 | 0.748408 |
| Sweep | 64 | 1 / 1 / 2 / 0 | 4 | 0.548358 |
| Sweep | 128 | 0 / 2 / 3 / 2 | 7 | 0.100729 |
| Replication | 2 | 4 / 1 / 1 / 2 | 8 | 0.045412 |
| Replication | 4 | 4 / 1 / 0 / 0 | 5 | 0.352818 |

Incrementing only the distant target modulo 256 gave a maximum absolute
T1 query-logit change of **zero in every cell**, within the 1e−5 limit.
These checks cannot exclude smaller excesses or every possible shortcut.

## Evidence and limits

One exclusive GB10 run followed the [v2 runbook](../../at-shift-runbook.md)
at `1e17bc601af87181019aa6710d791a0b25dbcbd0`. The reviewed CPU receipt
was `4b046b72f0e3c6b988e86df0fba35578bd6b7fa3bccfdb945dd72da057dc175d`.
Maximum absolute FP32 parity errors were 1.43e−6 for T0 and 1.31e−6 for
T1. The dispatcher reported one attempt from 04:30:24 to 04:32:19 CET
(115 seconds), exit 0. Client elapsed time was 110.4 seconds. The runner
recorded 109.546 seconds against its 349-second limit. All three times
fall within the 360-second allocation.

The [aggregate extract](summary.json) retains all 44 model cells over
22,000 base histories, per-offset counts and intervals, capacity curves,
validation and training records, stream commitments and six report hashes.
The original report SHA-256 is
`4a2a39b7af3d282bee7b477c51a73c8515a9e92cdd7f613db7f935cfc75bbacf`.

We checked the six JSON records against one another, the CPU receipt
and the stream commitments. We reconciled cell totals with offset counts
and reproduced the pooled endpoint and all ten binomial tails. The
review used aggregate reports. It did not replay private checkpoints
or rehash the raw validation and screen rows. External timing, exit
status and attempt count come from the operator's report.
