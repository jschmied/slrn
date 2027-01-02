# AS-4 · Which finite priors distinguish the same rules?

**Completed · [I-053 open result](../results/i053-2027-01-02/README.md).**
The original engineering protocol follows.

**Prepared · 2027-01-02.** [Ranking](reset-ranking.md) · [R-033](../research/ideas/r-033.md)
· [R-014](../research/ideas/r-014.md) · [S-030](../research/sources/s-030.md)
· [E0](as4-finite.md) · [Runner](../../slrn/reset_as4_census.py)

**Measured · [I-052](../results/i052-2027-01-02/README.md).**
The two-sided quaternion fit matched the union of symbolic relations
and left multiplication on 54 prefixes. At ten calls it gave a unique
wrong answer on the impostor. At twelve calls parity also made that
error. The new comparison fixes ten calls, before parity picks one
completion. The E0 export checks stand.

**Question.** How much of the earlier tie came from the choice of
worlds and source labels? Does checking a common chart add information
beyond checking short cycles? When it does, can the exact same prior
be expressed with a simpler combinatorial operation?

## Population and evidence

**Design.** In [the E0 coordinates](../../slrn/reset_generators.py),
form every ordered pair of the 32 two-sided moves. Keep action order
and collapse only simultaneous state relabelings. For each of the 37
classes take one representative and all 56 subsets of five source
states shared by A and B. One log has ten paid reset/step pairs.
Use all 2,072 class/mask cases. Every ordering of the first five labels
in E0 induces one such subset up to relabeling. The cases weight
classes equally, including identities and disconnected pairs. Masks
can be equivalent by symmetry. These are dependent open controls.
There is no sampling inference, seed, policy search or held block.

For a fixed mask, independently complete both rows in every possible
way using only the ten observed successors. The 36 pairs include
nine even pairs. Record the full set of survivors under each prior.

| Key | Constraint |
|---|---|
| direct, even | All permutations or both even |
| left, relation, union | The E0 component families and their set union |
| cycles | Each of A, B and B after A has cycle lengths 1⁸, 2⁴, 4² or 1⁴2² |
| fingerprint | The ordered triple of cycle types occurs jointly in the two-sided library. This baseline uses family knowledge. |
| both | One common chart makes both actions two-sided quaternion moves |
| blocks | One common pairing works for both even permutations as described below |

**Mathematical guarantee.** Pair each signed unit with its negative.
Modulo sign the four units form the Klein four group, so each move
permutes the four blocks by XOR with a constant. Left and right
translations are even on eight labels (identity, four swaps or two
four-cycles). A block swap is even on eight labels. Thus the number
of sign flips within the four blocks is even. Four translations times
eight even sign patterns give 32 possibilities. Two factor pairs act
identically exactly when they differ by a simultaneous central sign,
so all 32 occur. Arbitrary block numbering preserves the translation
set, which consists of identity and the three double transpositions.
Swapping representatives inside blocks preserves total parity.

Therefore testing all 105 pairings of eight labels for a common
pairing, allowing separate shifts and even sign flips, implements
exactly the same pair prior. Within a translation of order two the
two swapped block pairs have the same flip parity, giving either
four swaps or two four-cycles. A zero translation gives zero, two
or four swaps. Composition stays in the family. This justifies the
cycle filter. The independent graph search and block test must
agree even on rejected completions. Equality here is an implementation
check. It precludes attributing predictive gains to a unique need for
quaternion arithmetic on this domain.

## Readout and checks

**Decision.** Compare full sets and unique correct counts for
`both` versus each of `union`, `cycles` and `fingerprint`. Report
both directions separately inside and outside the union. A gain
outside the union measures coverage. On shared worlds a larger
family can introduce ambiguity. A correct singleton where the
fingerprint remains ambiguous isolates joint constraints beyond
that summary. A tie favors the simpler test on this population.
All singletons are **conditional**. No ten-call answer is certified.

For each log also treat **every** completion outside `both` as an
alternative truth. Count the resulting incorrect two-sided singletons
over all such alternatives and within each nested parity, cycle and
fingerprint pool. This includes even impostors. A pool with zero
alternatives supplies no negative test. Counts are log/alternative
pairs, with multiplicity across logs. No error probability follows.

**Validation.** Canonicalize by rooted traversal with ordered action
edges, minimizing over each component's roots and sorting component
codes. Cross-check all class lists and every completion against the
[Hamilton graph verifier](../../slrn/reset_generator_check.py).
On the first mask of each class also replay the original 7! chart
fit for each structured family and validate each surviving wire
record against its own candidate. An inconsistency invalidates the run.
The smoke subset uses quaternion, dihedral, disconnected and conjugation
controls, all masks. Its cases overlap the open population.

## Run and audit

Python 3.12 standard library, one CPU core, 4 GiB, 720 s outer
limits. Reserve ten seconds for finalization and use new paths.

```sh
python -m slrn.reset_as4_census --smoke --out census-smoke.json
python -m slrn.reset_as4_census --open --out census.json
```

Require zero exit, `complete` and `DIAGNOSTIC` for open, 37 orbits,
37 prefix replays and 74,592 candidate instances. Preserve invalid
and partial receipts. Timing includes shared construction, checks
and periodic checkpoints through the last sample before final write.
The runner shares caches across masks and combines verification with
fitting. It supports no relative speed claim or revision to I-041.

In `orbits[].records` each mask and observed row is in ascending
source order. For each action list the six lexicographic permutations
of unused destinations assigned to ascending missing sources.
Bit 6i+j in each integer in `sets` selects completion i for A and
j for B (zero based). `target` is the truth index used only to score
the returned sets. Each `summary` separates correct and wrong
singletons, ambiguity and unsupported cases. `only_both` and
`only_other` count logs where only the named method uniquely recovered truth.

**Boundary.** This is a finite prior diagnostic within classical
arms 1 and 5. The learned and native comparisons in the
[AS-4 plan](active-structure.md#as-4--analytical-model-extraction)
and transfer to independent families remain open. No change to
I-035e/h/i, the closed recipes or the P1 acquisition prerequisite.
