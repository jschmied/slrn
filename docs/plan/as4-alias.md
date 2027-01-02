# AS-4 · Inferring rules from ambiguous sensor readings

**Completed · [I-054 open result](../results/i054-2027-01-02/README.md).**
The original engineering protocol follows.

**Prepared · 2027-01-02.** [Ranking](reset-ranking.md) · [R-030](../research/ideas/r-030.md)
· [R-033](../research/ideas/r-033.md) · [S-030](../research/sources/s-030.md)
· [Sensor](../../slrn/reset_as4_sensor.py) · [Runner](../../slrn/reset_as4_alias.py)

**Question.** When two states give the same sensor reading, can
constraints shared by both actions disambiguate their transitions
beyond simple checks on short words? Separate a reader failing
to learn invariance from a rule remaining ambiguous even with
perfect perception.

**Measured context.** [I-052](../results/i052-2027-01-02/README.md)
showed how a unique answer under a prior can be wrong. In
[I-053](../results/i053-2027-01-02/README.md) a short-cycle test
matched the entire two-sided set on all 2,072 logs with named
successors. The audit supplied a counterexample outside those logs.
Here the reset source stays named while successor labels disappear.
[I-050](../results/i050-2027-01-02/README.md) motivates checking
a fitted coordinate map separately from the dynamics. The square
ladder stays retired.

## Evidence per problem

**Design.** Keep the same 37 representative pairs from the finite
census, in the same order. Score the 14 union classes and 23 other
two-sided classes separately. Add the I-053 counterexample as a
separate outside control. Each sensor merges k disjoint pairs of
named states and leaves the rest distinct. Enumerate all choices.

| Merged pairs k | Sensors | Direct completions | Even completions |
|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 |
| 1 | 28 | 4 | 1 |
| 2 | 210 | 16 | 4 |
| 3 | 420 | 64 | 16 |
| 4 | 105 | 256 | 64 |

Pay for 16 labeled calibration resets, two exposures per state.
Then pay another 14 resets and 14 steps, once per action from each
source 0 through 6. Only the sensor vector of the successor is
returned. Thus a standalone problem uses 30 resets and 14 steps.
Reuse the calibration once per sensor across the 38 worlds and
charge that fit once for the batch. All priors use the same decoded
sets. No answer feedback, seed, held input or active policy.

## Calibration before rule fitting

**Design.** Before mixing, a vector has eight indicator coordinates
for the visible class (the lower label of each merged pair) and two
exposure coordinates. An invertible sequence of integer shears mixes
all ten. The calibration exposures at reset x are ±(x+1, 1−x).
The transition exposure is ((2x−5)(1−2a), 3+x+a) for source x and
action index a. It is independent of the destination. The fitting
code sees the 16 vectors with reset labels. The mixing matrix,
partition, exposures and hidden action pair are unavailable to it.

Fit one exact linear least-squares decoder from the vectors to the
eight reset indicators, without an intercept. Solve the normal
equations using rational arithmetic and set free coefficients to
zero. Retain every maximum score. Compare against raw nearest
centroids and a classical reader projecting out the two directions
spanned by differences at the first two resets. Count raw set errors
on the 14 observations. The raw reader is a sensor control only.

**Mathematical guarantee.** Each pair of opposite exposures cancels
the cross terms between its class indicator and nuisance variables
in the squared loss. Differences span two independent directions.
The optimal scores on the observed span are therefore the mean reset
target within each visible class, independent of exposure. Mixing
preserves the span and leaves rank 10−k. The projected reader must
recover precisely the same sets. Require the exact rank, every score
and agreement with the hidden class for every observation. A failure
invalidates this engineering control. This is a supervised fit under
a realizable linear model. It gives no neural acquisition verdict.

## Inference and falsification

**Mathematical guarantee.** One missing source per action leaves
its visible class determined by elimination. For each merged pair
there are two possible assignments per action. This gives 4ᵏ
ordered pairs. For k positive, interchanging the destinations in
one pair toggles parity, so one quarter of completions are even
for both actions. A single merged pair tests parity alone. Two
is the first setting with room for stronger constraints.

**Design.** Enumerate injective assignments consistent with all
decoded ties and fill the last image. Compare direct, even, union,
individual cycles, joint fingerprint and the exact two-sided prior
implemented by signed pairing as defined in the
[census](as4-census.md). Independently index all 8! permutations
by the hidden visible sequences for verification. Cross-check
two-sided membership against 91,036 explicitly relabeled Hamilton
pairs. The union uses the 28,036 labeled relation or left-only pairs.
Require the nested sets, parity counts and exact injective control.
Check each two-sided singleton by graph isomorphism as well.

For every merged sensor swap the first merged pair's output labels
in B to construct a twin. Require identical raw observations, a
distinct direct candidate and exclusion by the two-sided family.
The twin swaps two destinations of an even permutation. Every
two-sided singleton on the original evidence would therefore be
wrong on that twin. The I-053 outside control is even and passes
both cycle tests. Keep all its outcomes, including wrong predictions.

**Decision.** Primary contrast at k = 2, then report every k
separately. Compare the number of unique correct two-sided answers
with the joint fingerprint on the same in-family logs. Report both
directions, exact set differences, ambiguous, unsupported and wrong
outcomes per stratum. A strict gain isolates extra constraints beyond
that summary. A set difference alone need not solve another problem.
Report the union on shared classes separately from extra coverage.
All uniqueness with merged states is conditional. The twin test
precludes an unrestricted certificate. Neither the fitted reader
nor signed pairing demonstrates a need for quaternion arithmetic.
These dependent open controls test acquisition before export.
Learned execution, the full [AS-4 comparison](active-structure.md#as-4--analytical-model-extraction),
native SLRN and independent transfer remain open. No change to
I-041 or the [closed decisions](../research/CLOSED.md).

## Run and audit

Python 3.12 standard library. One CPU core, 4 GiB, 720 s outer
limits. Reserve ten seconds for finalization and preserve partial
outputs. Use fresh paths.

```sh
python -m slrn.reset_as4_alias --smoke --out alias-smoke.json
python -m slrn.reset_as4_alias --open --out alias.json
```

Smoke uses one partition per k, four positive classes and the
outside control. Require complete `DIAGNOSTIC` in open mode,
764 panels, 29,032 logs and 2,174,854 candidate instances.
A lossless gzip copy may be used for transport. Give the digest
of the original JSON.

Each panel includes the class map, calibration hash and decoder
(pivot columns, common denominator, eight integer weight rows).
Records follow `worlds` order. Sort the two compatible permutation
lists lexicographically. Enumerate their Cartesian product with B
varying fastest. Each `sets` integer uses one bit per candidate from
bit zero. `target` and `twin` are indices used only to score. Preserve
large integers when parsing. `prediction` gives the two-sided singleton.
`wrong_on_twin` counts such errors on paired alternatives. No twins
are generated at k = 0. Fit, decode, search and check timings share
libraries and verification work. Wall and CPU totals include periodic
checkpoints through the last sample before final serialization.
This design supports no efficiency comparison.
