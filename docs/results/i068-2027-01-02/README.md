# I-068 · Visible depth with frozen shallow checkpoints

**Measured · DIAGNOSTIC · 2027-01-02.** The unpacked indexed executor
solved every visible query. Packing alone cost 127 of 446 later hits.
GRU was the strongest trained recurrence with 122. Its advantage over
frozen hidden state was concentrated at 5–16 and reversed at 17–64.
No consistent benefit from hidden updates or evidence for active error
correction. Keep all earlier joint STOPs. This independent [IG-2V
diagnostic](../../plan/ig-visible.md) tests visible capability only.

## First-hit bins

Frozen [I-065](../i065-2027-01-02/README.md) checkpoints, training
through tick four. Of 8,192 proposals across 32 parents, 4,184 started
outside the goal. Keep all 707 boundary queries. Count joint success
only on acceptance, state within .020 and correct route on every active
tick, and correct first HALT. Censored success requires no HALT and a
correct path through 64. Empty parent bins numbered 0/0/0/3/7 in order.
The final two bins have 0–8 and 0–6 examples per parent.

| Arm | 1–4 /2401 | 5–8 /150 | 9–16 /140 | 17–32 /98 | 33–64 /58 | Censored /1337 | False stops /1337 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Indexed full | 2401 | 150 | 140 | 98 | 58 | 1337 | 0 |
| Indexed packed | 2392 | 137 | 113 | 53 | 16 | 676 | 15 |
| IG | 2301 | 66 | 8 | 0 | 0 | 0 | 1144 |
| GRU | 2291 | 81 | 34 | 6 | 1 | 286 | 86 |
| MLP | 2281 | 73 | 6 | 0 | 0 | 0 | 1337 |
| Loop | 2309 | 70 | 9 | 0 | 0 | 0 | 1337 |
| SSM | 2298 | 74 | 16 | 2 | 0 | 280 | 104 |
| Bilinear | 2306 | 27 | 0 | 0 | 0 | 0 | 1208 |
| Direct | 1273 | 0 | 0 | 0 | 0 | 0 | 54 |

Both indexed arms use degree-six fits from the same 32 pairs per
operation and identical public predicates. Full uses float32 coefficients.
Perfect execution on this sample is empirical. On later hits, full
beat packed on 28 parents and tied four. The previous cap's state
already approximated the eventual answer on three full successes and
one packed success. Useful counts were 443 and 318. Every live learned
later success met this additional test. Reset (same work without
feedback), repeated HALT score and the four-position Direct control
each solved zero later hits. These controls lack trained late positions.

## Hidden updates and the operator

Each score is out of 446 first hits after tick four. Freeze holds the
hidden register fixed while the visible state advances. Off removes the
residual, goal replaces HALT with the public predicate. Gains and losses
are paired live versus freeze on the local replay. Parent signs compare
the formal counts.

| Arm | Live | Freeze | Gains / losses | Parents up / tied / down | Off | Goal | Both | False stops frozen /1337 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| IG | 74 | 146 | 18 / 90 | 2 / 6 / 24 | 134 | 90 | 304 | 19 |
| GRU | 122 | 108 | 65 / 51 | 13 / 6 / 13 | 178 | 174 | 303 | 49 |
| MLP | 79 | 99 | 37 / 57 | 6 / 14 / 12 | 126 | 115 | 289 | 47 |
| Loop | 79 | 134 | 30 / 85 | 3 / 7 / 22 | 121 | 116 | 267 | 24 |
| SSM | 92 | 99 | 40 / 47 | 12 / 8 / 12 | 156 | 146 | 306 | 44 |
| Bilinear | 27 | 114 | 11 / 98 | 2 / 4 / 26 | 132 | 36 | 285 | 40 |

GRU live versus freeze solved 115 versus 97 at ticks 5–16 and 7 versus
11 at 17–64. Both diagnostic changes improve every pooled live score
but still trail packed indexed (319). Individual parents can reverse
that ordering. At 33–64 the combined MLP and Loop each retained only
5/58 valid route prefixes versus 48/58 packed. Invalid outputs also
fail route scoring. These counts cannot isolate a routing defect alone.

## Perturbation after tick four

For each sign, start with clean joint successes whose true depth
exceeds four. At cap 64 require the correct endpoint, routes, acceptance
and first HALT or correct censoring. Separate actual hits from censored
successes by replay. Each pair below gives +.050 then −.050.

| Arm | Recovered actual hits | Recovered censored | Total recovered |
| --- | --- | --- | --- |
| Indexed full | 18 / 16 of 446 | 1014 / 1024 of 1337 | 1032 / 1040 of 1783 |
| Indexed packed | 10 / 5 of 319 | 527 / 537 of 676 | 537 / 542 of 995 |
| GRU | 0 / 0 of 122 | 232 / 247 of 286 | 232 / 247 of 408 |
| SSM | 0 / 0 of 92 | 223 / 227 of 280 | 223 / 227 of 372 |

IG, MLP, Loop and bilinear had zero terminal recoveries of 74, 79, 79
and 27 eligible cases per sign at 64. **No arm recovered the stricter
path from tick eight at cap 64.** At cap eight there were rare strict
recoveries (IG +1 case, GRU −2 cases and Loop +2 cases). A perturbed
joint hit is a different measure. Bilinear had one positive and two
negative shock successes at 5–8 outside the clean-success subset.

On an unchanged exact route the displacement norm is .050 times the
product of scales since tick four. At tick eight even .050 × .93⁴
exceeds .020. At 64 contraction alone can restore endpoint accuracy.
Eligibility differs across arms. Terminal recovery rates therefore
cannot establish learned repair.

## Compute and numerical limits

The next table separates all-state, all-route and HALT successes on the
446 later hits. Stable means the final three movements are each ≤.002.
Wrong stable also misses the endpoint. Live requires acceptance and no
earlier predicted or true stop. Counts use cap 64. Ticks sum through
the prediction latch. CPU seconds measure the full forced run including
bank creation and excluding shared acquisition and scoring.

| Arm | State | Route | HALT | Wrong stable / stable / live | Ticks | CPU s |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Indexed full | 446 | 446 | 446 | 0 / 98 / 1337 | 96254 | .149 |
| Indexed packed | 368 | 417 | 339 | 23 / 94 / 1322 | 95878 | .154 |
| IG | 96 | 345 | 125 | 0 / 0 / 200 | 45661 | .637 |
| GRU | 205 | 392 | 192 | 74 / 88 / 1251 | 93633 | .624 |
| MLP | 126 | 318 | 109 | 0 / 0 / 0 | 38598 | .545 |
| Loop | 134 | 286 | 121 | 0 / 0 / 0 | 32239 | .904 |
| SSM | 167 | 376 | 163 | 79 / 91 / 1234 | 91766 | .568 |
| Bilinear | 39 | 286 | 96 | 0 / 0 / 132 | 42241 | .566 |
| Direct | 0 | 221 | 0 | 0 / 0 / 1283 | 139473 | .636 |

MLP and Loop had nonfinite outputs on 1087 and 1349 reference-active
queries respectively. The local replay saw these only after predicted
HALT. Forced continuation exposes instability and cannot describe a
deployed latched trajectory. See the [cap tables](caps.md) for all
five budgets, error counts, four-step MAC inventory and paired controls.

## Audit

Formal run at `21296a2`, seed 891904, one CPU thread, 27.674 CPU s,
27.700 wall s and peak RSS 851,128,320 bytes. Python 3.12.3, torch
2.15.0+cu132, NumPy 2.5.5 and SciPy 1.18.1. The original
[receipt](visible.json.gz) is primary. Its raw SHA-256 is
`7f733e27357859c0cb5425bf0bf3b83e4eef57571baa2d921bbdea997e834cf0`.

`PYTHONPATH=. python -B docs/results/i068-2027-01-02/verify.py`
checks hashes, pins, count identities and the [paired replay](paired.json.gz).
Add `--replay` to rerun frozen inference and independent prefix scoring
on the same panel without writing the ledger. Local Darwin arm64 torch
2.15.0 agreed on all 32 × 62 × 5 first-hit bin joint counts and every
recovery count. It differed on 1,173 of 283,904 scalar counters, 898
at cap 64. Seven joint discrepancies involved censored ablation outcomes
only. The paired archive lists every discrepancy as parent, arm, cap,
field, local value, formal value. Query-level overlap and the recovery
split are supplementary local results. The formal file contains aggregates
only. Reproduction across machines is approximate.
