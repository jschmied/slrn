# I-043 · Classical AS-1 observation efficiency

**Measured · DIAGNOSTIC · 2027-01-02.** At nine calls both exact
policies recovered all 72 coupled rules. The optimal adaptive tree
saved 22 of 262 calls across the prior, **8.397%**, below the 20%
[rank 2 threshold](../../plan/reset-ranking.md). This comparison tests
adaptation on an enumerated family. It gives no learned-policy result.

[Design](../../plan/active-structure.md#as-1--observation-efficiency)
· [Runner](../../plan/reset-as1-run.md) · [All caps and costs](policies.csv)

## Controls and objectives

**Mathematical guarantee.** For three independent permutations on four
states, eight one-step calls leave at least two unobserved sources for
one action. Their destinations can be exchanged. Three distinct sources
per action suffice. **Measured.** The direct prefixes certified 0 of
13,824 at eight and all at nine. In the binary control the adaptive tree
solved 4/4 in two calls. The best common pair solved 2/4.

**Measured.** In the coupled arm each reset reveals only the endpoint
after one or two actions. A is a cycle, B a swap and C either product.
Mean calls include early stops and charge cap+1 for unresolved cases.
The prior weights full tables uniformly. Counts below are for cap nine,
with 72/72 recovered by every listed policy.

| Policy | Total calls | Mean calls | p95 | Mean transitions |
|---|---:|---:|---:|---:|
| Adaptive minimum mean | 240 | 3.333 | 4 | 5.708 |
| Greedy expected information gain | 250 | 3.472 | 4 | 5.889 |
| Fixed minimum mean | 262 | 3.639 | 5 | 6.278 |
| EC², worst split, adaptive minimax (each) | 262 | 3.639 | 4 | 6.472 |
| Short distinguishing word | 302 | 4.194 | 6 | 5.111 |
| Stratified | 306 | 4.250 | 6 | 4.250 |
| Random order | 372 | 5.167 | 6 | 9.167 |

Minimax depth was four for both adaptive and fixed designs. The
mean-optimal fixed order [2, 15, 1, 29, 0] in the permuted menu uses
five calls on some rules. At a four-call cap the best full-recovery
fixed order costs 264 calls. At three, adaptive recovery reaches 51/72
versus 30/72 fixed. The early advantage matters under a hard cap, but
those recovery rates cannot support a matched-recovery cost claim.
The table reports actual transitions. Equal-transition optima remain
open. The single random order is descriptive.

An independent check replayed all coupled cap-nine paths against the
rule tables and recovered both optimal totals with unrestricted first
queries. The CSV includes all retained Pareto points, with point zero
minimizing misses first. On the separate 864-rule free-C prior, greedy
information gain recovers all at 4,505 calls. The gap from the
response-alphabet bound is .603 calls per rule. Its optimum is unknown.

**Recommendation.** Keep the exact policy as the ceiling for this
objective. Before training, look for headroom in a noisy or continuous
prior where exhaustive planning is infeasible. Price the strongest
feasible classical identification procedure and preserve refusal checks.
The [I-041](../i041-2027-01-01/README.md) total-cost decision stands.

## Receipt

Commit `030bb75`, seed 891872 for public order, one CPU core and 4 GiB.
Complete in 5.44 s runner wall, 5.45 s process CPU, peak 792,043,520
bytes. The coupled search counted 47,738 adaptive, 10,115 fixed and
9,853 minimax nodes. SHA-256 digests in order are the uncompressed
receipt, transported gzip and runner.

```text
2644d07753fee3d9c2eb298fc387bc5651342082ddd84910e39338b9db24cefb
09d15c059a1713853ac58800385c632acffb8cb9cb114bf0f6dc6e471f8bb816
345521d1b5a364a7d72b0a2301493190324577ccd90db4e38dc91eda21d88867
```
