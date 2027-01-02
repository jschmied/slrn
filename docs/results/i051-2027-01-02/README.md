# I-051 · AS-2 intervention twins

**Measured · DIAGNOSTIC · 2027-01-02.** Greedy information gain, EC²
and exact minimax qualified in all four layouts. Each recovered all
four contingent rules in two paid calls per world. The best common
pair identified two rules. The selected fixed order reached full
recovery at three calls, but its first distinguishing response often
left one twin ambiguous. All six policies used the same exact filter.
No false commitment was detected.

[Design and gate](../../plan/as2-twins.md) · [Runner](../../../slrn/reset_as2.py)
· [Per-cap ceilings](envelopes.csv) · [Policy curves](curves.csv)
· [Stops and qualification](policies.csv) · [Checks and inputs](checks.csv)
· [Fixed schedules, audit](fixed-edits.csv)

## What could the observations identify?

**Measured.** Each layout represents 16 input rows in eight pairs.
The four layouts rename coordinates and reverse public IDs. They
are dependent controls. Counts below are per layout. Conflict rows
duplicate a parent history with contradictory visible readings and
have no consistent world.

| Family | Rows | Result with each qualifying policy |
|---|---:|---|
| Direct or exchange | 2 | Both rules certified in one call. |
| Exchange only | 2 | Both certified after U then W in one paid word. W alone at reset gives no information. |
| Hidden forever | 2 | Zero calls. Refuse the hidden answer and rule, certify b after V as 1. |
| Conflict | 2 | Zero calls. Return INCONSISTENT even for the visible query. Removing the duplicate restores the original two candidates. |
| Contingent | 4 | Four rules certified in two calls each. Swapping the second response changes j and preserves i. Deletion restores ambiguity in j. |
| Partial | 4 | One call certifies i in all four worlds. Both j values remain possible for each i. Full rule recovery stays at zero. |

The passive policy certified the visible answer on every consistent
input and no hidden rule. The exact filter supplied permanent witnesses
where applicable. The frozen passive store could not change an answer.
All canonical controls passed, including edits to i at fixed j in the
partial family. The certificates and refusals establish what can be
deduced from these supplied finite candidates.

## Contingent choices and edits

**Measured.** The three revealing words, abbreviated A, B and C below,
return i, (1 − i)j and ij. Each word ends in W and a visible read.
A followed by B if i = 0 or C if i = 1 recovers the rule. A alone
leaves two candidates in each branch. The separate one-call optimum
can isolate a single world by asking B or C.

| Contingent rules identified out of four | Cap 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Adaptive optimum recomputed at each cap | 0 | 1 | 4 | 4 | 4 |
| Best fixed order recomputed at each cap | 0 | 1 | 2 | 4 | 4 |
| Prefixes of each qualifying policy | 0 | 0 | 4 | 4 | 4 |
| Prefixes of the selected cap-four fixed order | 0 | 1 | 2 | 4 | 4 |

| Policy at cap four | Rule recovery | Paired edits | Within one call of minimax and solved | Mean paid calls |
|---|---:|---:|---:|---:|
| Passive | 0 | 0 | 0 | 0 |
| Uniform unused probes | 5/14 | 3/28 | 27/112 | 199/56 |
| Fixed, forward IDs | 1 | 1/2 | 1 | 9/4 |
| Fixed, reversed IDs | 1 | 0 | 1 | 9/4 |
| Information gain, EC², minimax, each | 1 | 1 | 1 | 2 |

The edit test stops at the **first** divergent response under a shared
prefix. Both branches must then identify the rule. Forward IDs select
B,A,C. For i = 0 the first B separates the pair but its zero branch
still admits three candidates. For i = 1 the pair first differs at C
after A has resolved i, so both branches certify. Reversed IDs select
C,B,A. Each pair diverges before both branches can certify. Both
orders spend nine calls across the four worlds. The adaptive tree
spends eight. Every reported edit failure here is an absent or
inconclusive split. The filter still handles the canonical edits.

Reversing IDs also changes the winning tied probe in the direct
family. The fixed, greedy, EC² and minimax policies switch from
one transition and one hidden read to two transitions and an
ordinary read. Both charge one call. Swapping coordinates alone
preserves the results.

**Mathematical check after the run.** The fixed comparator maximizes
recovery, then minimizes calls, then breaks ties by public ID.
Enumerating all 8 × 7 × 6 × 5 = 1,680 ordered schedules per contingent
layout with early stops yields 20 full-recovery schedules at nine
calls. Ten pass neither edit and ten pass one. The cheapest fixed
schedules passing both cost ten calls. For example, A,B,C followed
by any unused probe costs 2,2,3,3 calls across the four worlds.
Both pairs first diverge after learning i. This order also satisfies
the within-one-call gate. The two-call advantage for adaptive choice
therefore coexists with a feasible fixed solution at cap four. This
additional check leaves the registered comparator unchanged.

## Audit and scope

**Measured.** The open receipt from `0138a2dd3d6c9e62ca7cefda27fd98fbc6849c60`
matched all four source hashes and 24 public input hashes. The runner
reported 107 distinct consistency-set and remaining-budget states
summed over the six families in each layout. Corrupt survivor,
separator, conflict subset and action table controls were rejected
where applicable. An independent audit reconstructed the relabeled
tables and outcomes, checked 88 stored submissions, their posterior
masses and Brier scores, and checked 36 canonical records. Walking
all 18,336 policy nodes reproduced the choices, stops, costs, 3,176
paired branch records and all 720 prefix rows with exact arithmetic.
Many verified nodes share histories and worlds.

The CSVs use `bh` or `hb` for coordinate order and forward or reverse
for numbering. In the fixed orders, U denotes the paid hidden read,
UW and AW/BW/CW denote exchanges, and a reset suffix identifies a
nondefault start. Blank fields are inapplicable. Rates are fractions
of the applicable worlds or pairs. Random rates use exact branching.
Matched cost charges an unsolved attempt at cap plus one. The
reported qualification requires ≥95% on each of full recovery,
paired edits and within-one success in every solvable family,
plus full i recovery on partial. No conflict enters a recovery rate.

Python 3.12.3, one CPU core, 4 GiB, 600 s limit. Wall 1.323 s, CPU
1.341 s, peak 28,602,368 bytes. No seed. The 960,827-byte `as2.json`
has SHA-256 `c568ce7e5ad0269833c7a1dd049d20603fc12b6df4f79b102f858462c6a7db8d`.

**Interpretation.** Keep these as engineering checks for intervention
selection, edits and refusal. Exact classical policies already meet
the gates on this prior. There is no learned comparison, independent
held replication, general rule discovery or measured speed advantage.
