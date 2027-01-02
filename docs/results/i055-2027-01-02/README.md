# I-055 · AS-2 separating words and policy costs

**Measured · DIAGNOSTIC · 2027-01-02.** With two merged state pairs,
the same sensor as [I-054](../i054-2027-01-02/README.md) certified
**6,888 of 7,980 named rules** after extra action sequences. On
the remaining 1,092 logs, distinct rules agree on every possible
word from every named reset. Optimal adaptive selection used
**2.574% fewer calls than the best fixed order** and **1.083% fewer
than greedy information gain** to resolve all observable differences.

[Protocol](../../plan/as2-suffix.md) · [Runner](../../../slrn/reset_as2_suffix.py)
· [Policy solver](../../../slrn/reset_probe_policy.py) · [Summary](summary.csv)
· [Logs](logs.csv) · [Survivors](sets.csv) · [Transcripts](transcripts.csv)
· [Policy costs](policies.csv)

## How much did adapting save?

**Measured.** The primary comparison offered 96 choices per call.
Each resets to a named state, executes two or three actions and
reads the terminal sensor once. Each of the 7,980 passive logs
contributes all 16 compatible tables with equal weight. A policy
can stop when all remaining tables agree on every observable
answer. A named certificate additionally requires one table.

| Policy | Total extra calls | Mean over 127,680 instances | Adaptive saving |
|---|---:|---:|---:|
| Separating schedule | 462,720 | 3.6241 | 18.824% |
| Best fixed order with early stopping | 385,544 | 3.0196 | 2.574% |
| Greedy information gain | 379,732 | 2.9741 | 1.083% |
| Optimal adaptive | 375,620 | 2.9419 | — |

The separating schedule is fixed once passive evidence is available.
Optimizing that order and the probes themselves saves 77,176
calls before adapting to replies. The adaptive optimum improved
on the best fixed order on 3,391 logs and on greedy on 992 logs.
The rest tied. On identifiable logs alone, the means were 4.0000,
3.3108, 3.2580 and 3.2207 respectively, in table order.

| Two merged pairs | Logs | Certified | Refused | Adaptive saving over fixed | Over greedy |
|---|---:|---:|---:|---:|---:|
| Shared | 2,940 | 2,520 | 420 | 2.734% | 0.986% |
| Extra | 4,830 | 4,158 | 672 | 2.383% | 1.109% |
| Outside | 210 | 210 | 0 | 4.782% | 1.804% |

The shared and extra strata describe the original I-054 family
membership. The policy solver received every compatible permutation
pair and no family label. None of the three strata reached the 20%
saving over fixed. The four-call cap at two merges applies to the
separating schedule. The mean-cost solvers allow longer branches.
These are call totals, with no speed or transition-cost claim.

## What could the sensor identify?

**Measured.** Each standalone problem uses 16 calibration resets
and 14 passive reset/step calls. Each extra call uses one reset
and one terminal reading. The depth columns count cumulative named
certificates by maximum action word length. Depth one includes
passive evidence alone. All 38 injective cases were already unique.

| Merged pairs | Logs | Depth ≤2 | Depth ≤3 | Final certified | Refused | Twins separated |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 38 | 38 | 38 | 0 | — |
| 1 | 1,064 | 978 | 978 | 978 | 86 | 978 |
| 2 | 7,980 | 6,779 | 6,888 | 6,888 | 1,092 | 7,236 |
| 3 | 15,960 | 12,241 | 12,852 | 12,944 | 3,016 | 14,259 |
| 4 | 3,990 | 2,807 | 3,031 | 3,031 | 959 | 3,403 |
| All | 29,032 | 22,843 | 23,787 | 23,879 | 5,153 | 25,876 |

Words of length four added the last 92 certificates. The schedule
used 143,936 extra calls and 290,344 transitions on original truths.
Twin replay used the same totals separately. There were 28,994
twins. Of those, 23,841 received named certificates, 2,035 differed
from their original partner but remained ambiguous, and 3,118
remained indistinguishable from their partner.

Of 21,979 earlier unique two-sided predictions, **19,231 were
confirmed**, 2,746 remained conditional and **two were disproved**.
Both errors were on outside world 37 with four merged pairs
(panels 688 and 712). The new evidence certified the correct
table in both cases. Another 4,646 logs received a certificate
where the prior had given no unique answer. All 5,153 refusals
retained a distinct witness that no word could separate.

## Independent checks and replay

**Verified.** The audit matched all eight source hashes to
`097c5b2b0d54e8be3784c747dbb2a0f28da11e17` and checked the passive
inputs, targets, twins and earlier candidate sets against I-054.
It rebuilt 2,174,854 candidate instances by swapping destinations
inside visible classes. Breadth-first search on pairs of states
reconstructed the shortest separating words. For every candidate,
the audit explored synchronized runs with the true rule from all
named resets. A reachable pair with different readings witnesses
disagreement. Exhausting the reachable pairs establishes agreement
for every word. All surviving sets, serialized tables, refusal
witnesses, paired answers and summaries matched.

A separate C++ implementation generated the 96 outcome columns on
each primary log. It recomputed optimal adaptive and greedy costs
and searched all informative fixed refinements with memoization,
omitting the runner's adaptive lower-bound pruning. It replayed each
reported fixed order with early stopping. All 7,980 comparisons
agreed. This checks the specified menu and uniform weighting only.

Use the I-054 [sensors](../i054-2027-01-02/sensors.csv) and
[worlds](../i054-2027-01-02/worlds.csv) for panel and world IDs.
In `logs.csv`, `survivors_id` indexes the decimal bitsets in
`sets.csv` using I-054 candidate order. Parse them as arbitrary
precision integers. Each `transcript_id` selects queries written
as a reset digit followed by A/B actions. Preserve leading zeros
in the answer strings. Each digit gives the minimum label of the
visible class. Blank fields are inapplicable or empty. Policy costs
are totals per 16 candidates. Fixed order indices follow the
zero-based menu in the solver.

Python 3.12.3, one core, 4 GiB, 720 s limit, no seed. Wall 37.926 s,
CPU 37.864 s, peak 137,842,688 bytes. The 12,731,519-byte `suffix.json`
has SHA-256 `8f2d88adadac1068f7d9a2763aaebce9ce6e2df98faf0ad6164e773587767e3c`.
The 2,114,024-byte gzip copy has SHA-256
`3eeeaf75ad484d8285c89cc217e5ef97e32084c36b5005c0c7b303de9e01eb91`.

**Recommendation.** Keep greedy as the practical baseline on this
menu. Longer action words cannot resolve the remaining named
ambiguities under this sensor. Additional information is necessary
for those cases. The dependent open controls leave learned policy
performance, transfer and native execution untested.
