# Functional isolation on A-K · 19 December 2026

**S32 retrieved isolated bytes perfectly but lost ground as writes accumulated.**
The [study](../../functional-isolation.md) closed at `close_competition`.
Both arms passed isolation, memory-off and leakage checks. Primary recall,
switches and near recall all missed the follow-up thresholds.

One fresh S32 fit and archived M0 shared initialization seed 21, training
stream 22 and 977 updates. Each primary load had 1,000 matched seed-92
histories with eight queries each. Differences are S32 minus M0.

| A1 far | Correct S32 / M0 | Accuracy S32 / M0 | Difference in pp [95% CI] | Histories improved / worsened | NLL in nats S32 / M0 |
| --- | --- | --- | --- | --- | --- |
| 16 | 6,177 / 7,379 | 77.21% / 92.24% | −15.03 [−16.10, −13.95] | 100 / 687 | 1.051 / 0.652 |
| 32 | 3,686 / 5,419 | 46.08% / 67.74% | −21.66 [−23.15, −20.16] | 121 / 731 | 2.153 / 1.552 |

Pooled loss was 2,935 hits out of 16,000 (−18.34 pp [−19.28, −17.42]).
The 10,000 paired bootstrap draws quantify history uncertainty within
this fit pair. Training-seed variability remains unknown. Near differences
at 16 and 32 were −4.675 and −10.275 pp. Both boundary cells at 16
lost about 16.2 pp.

A joint switch requires strict wins on both the original and the
substituted byte at the first query with both read sites enabled.
Each column below counts histories out of 1,000.

| A1 far | Joint S32 / M0 | Direct strict hits S32 / M0 |
| --- | --- | --- |
| 1 | 1,000 / 1,000 | 703 / 989 |
| 16 | 619 / 849 | 399 / 735 |
| 32 | 263 / 482 | 230 / 427 |

At 16, the mean summed interference norm divided by the mean summed
target norm was lower for S32 (0.67 vs 0.94), yet it lost 230 switches.
That ratio alone misses how well the network can distinguish bytes.
Sharing, address width and payload width varied together. The
[245-step comparison](../shared-retrieval-2026-12-19/README.md) used
61/62 and 128 first queries per cell on different data. These studies
cannot establish a reversal during training or validate a stopping proxy.

The GB10 run at `a7cb43a` charged 81,920 preflight and 4,001,792 fit
positions, leaving 11,536,896. The reviewer reconciled the stage receipts
and cell summaries. Raw paired rows and tensors stayed on the host,
so the reviewer did not regenerate intervals or reload weights.

| Stage | Report SHA-256 |
| --- | --- |
| CPU | `6b6b0bc1f58892911db6e582546299cc30795240dc38b7f28897bd84315a5918` |
| Preflight | `d383d64a6461c22a05f5bb3fdb9cdad7691d9ef66a5f1877b9e9c4bc9ee2018d` |
| Reference | `1998016f023c7980bb1a40f9ed1f43397d92c15f97a028d336c00f086f9791c9` |
| Fit | `825b3ad7b0ea006df5ee8b84b9bdc8b134aab4c244a8b68c6a04394c72e944c3` |
| Final | `c71d2a479597e8dbd969c7cfe7b35a452701239c1db14d288361c40cf1aaab74` |
