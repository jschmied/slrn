# I-046 · Classical AS-1 with noisy endpoint sets

**Measured · DIAGNOSTIC · 2027-01-02.** Two-step planning missed the
20% savings gate. On the primary free-C prior at 16 calls it used
889 calls versus 879 for greedy expected information gain (EIG).
Both certified 128/128 sampled worlds. The observed saving was −1.14%.

[Design](../../plan/reset-next.md) · [Runner](../../../slrn/reset_noisy.py)
· [All policies, caps and blocks](policies.csv) · [Matched comparisons](paired.csv)

## What was measured

One reset returns the true endpoint alone or with a random distractor,
each with probability one half. Repeated queries use fresh noise.
A policy may certify only a unique surviving rule. At the cap it must
otherwise submit two witnesses. Four engineering blocks per prior
each contain 32 draws with replacement. All policies share responses
for matching queries and repeat indices within a draw.

Free-C permits all third permutations and contains 864 rules. The
72-rule coupled control constrains the third to either action product.
The table reports 16-call results. Totals and p95 include a charge
of 17 for each refusal. Transition means use actual executed words
in the free-C arm.

| Policy | Free-C certified / 128 | Total | Mean | p95 | Mean transitions | Coupled total |
|---|---:|---:|---:|---:|---:|---:|
| EIG | 128 | 879 | 6.867 | 9 | 12.086 | 595 |
| Worst split | 128 | 882 | 6.891 | 9 | 12.148 | 595 |
| Residual pairs | 128 | 884 | 6.906 | 9 | 12.164 | 597 |
| Two-step | 128 | 889 | 6.945 | 9 | 12.492 | 602 |
| Fixed greedy | 127 | 998 | 7.797 | 11 | 14.031 | 644 |
| Random | 118 | 1,435 | 11.211 | 17 | 19.563 | 851 |
| Coverage | 113 | 1,503 | 11.742 | 17 | 12.492 | 756 |

All coupled policies recovered 128/128. EIG and worst split tied for
lowest cost. In free-C, EIG was the lowest-cost eligible comparator
under the ≥95% recovery and one-point matching requirements.

| Free-C block | Two-step calls | EIG calls | Difference |
|---|---:|---:|---:|
| 0 | 220 | 220 | 0 |
| 1 | 224 | 225 | −1 |
| 2 | 224 | 217 | +7 |
| 3 | 221 | 217 | +4 |

The descriptive paired interval for mean extra calls was
[−.015625, .171875] using all 256 whole-block resamples. Two-step
improved in one block. Under a 16-transition budget, two-step
certified 125 worlds at a penalized total of 1,598 versus EIG's 126
at 1,547. These comparisons truncate the same policies. They leave
transition-optimal planning open. Recorded free-C policy plus verifier
time was 5.38 s for two-step and .041 s for EIG. Shared preparation
took .681 s, including .672 s for fixed design. No speed claim.

## Limits and decision

**Mathematical bound.** Under the specified channel, a zero-error
policy attaining at least 95% population recovery needs at least
.95 log₂(864)/1.5 ≈ 6.178 expected calls. A 20% saving therefore
requires a comparator population mean of at least about 7.723.
The sample EIG mean is below this value. It is an estimate, so this
comparison cannot establish population impossibility or optimality.

**Audit.** Reconstructed the prior constraints and endpoint tables,
checked the query objectives of all four adaptive methods and replayed
1,792 policy transcripts covering 12,084 calls. All submissions,
including 26 refusals, agreed with independent filtering. Repeated
query indices across policies had consistent responses at the same
occurrence. All cap scores and paired two-step intervals recomputed.
The audit used recorded observations without redrawing the noise.

**Recommendation.** Keep greedy EIG as a low-cost comparator. Require
evidence of attainable headroom before deeper search or a learned
policy. The [clean comparison](../i043-2027-01-02/README.md) and
[I-041 cost decision](../i041-2027-01-01/README.md) stand.

## Receipt

Commit `fa44e6e`, engineering seed 891874, one CPU core and 4 GiB.
Wall 8.46 s, CPU 8.45 s, peak 880,640,000 bytes. SHA-256 digests
in order are the receipt and runner.

```text
7e4505030514111cce34e49e057161fd83bbd1f53cd0e1d4eab8f38e0d9df051
45f97c7ba7f7e129369a1927ab49327434723bf88c9cc3b4bc5a3488f45ea2ed
```
