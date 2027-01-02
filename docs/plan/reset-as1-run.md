# Classical AS-1 headroom screen

Use [rank 2](reset-ranking.md) and [AS-1](active-structure.md).
Run under one CPU, 4 GiB and 900 s, using fresh output paths.

```sh
python -m slrn.reset_as1 --smoke --out smoke.json
python -m slrn.reset_as1 --exposure-log "$LEDGER" --out as1.json
```

Smoke uses 891823 and three named states on the coupled and free-C
arms. Formal uses 891872 for the public query permutation, including
the random order and tie breaking. All rules are enumerated uniformly.
The direct null covers 24³ independent triples. Any policy at eight
single-successor calls leaves two unobserved rows of some permutation
exchangeable. The receipt includes witnesses on the direct prefix.
The two-call binary control must separate all four adaptively and
leave at least two unresolved under the best fixed pair.

Use only a complete DIAGNOSTIC. Read `coupled.caps.9.full_recovery_saving`
against .20. Both sides must recover every class here. One miss among
72 is already more than one percentage point. At each cap the first
point minimizes misses then total calls, with additional nondominated
points retained. Charge ambiguous worlds cap+1, including for the fixed
order with early singleton stops. Each transcript gives query indices
and the submitted surviving rule index or two witnesses. Query tuples
start with the state, followed by actions in execution order. Count
actual transitions separately. This reset screen does not optimize a
second equal-transition objective, train a policy or compare end-to-end
costs. Exact identification here bounds the matched policy objective.

Adaptive search sums child costs over rules, and minimizes worst depth
separately. Fixed search merges equal unresolved partitions at equal
depth, keeping the cheapest paid prefix, and bounds possible singleton
counts by the number of remaining leaves. At the root simultaneous state
renaming permits testing just state zero. A second construction checks
the prior. Vector filtering replays the emitted paths independently.
EC² minimizes expected uncut pairs under the uniform singleton-class
prior. EIG maximizes response entropy. Worst split, first short
distinguishing word and fixed coverage orders are separate controls.
The free-C stratum uses heuristic upper bounds and a response-alphabet
lower bound on penalized cost. Its gap is an interval width, without a
matched-recovery optimality claim. A time or node cut leaves INCOMPLETE.
