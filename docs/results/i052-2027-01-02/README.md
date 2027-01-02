# I-052 · AS-4 finite generator extraction

**Measured · DIAGNOSTIC · 2027-01-02.** At ten calls the two-sided
quaternion model uniquely recovered all four representable action pairs
in each layout. Parity still allowed nine completions. The same strong
prior gave a unique **wrong** prediction on an impostor whose observed
transitions matched the quaternion world. At fourteen calls the
unrestricted source was unique. All 60 eligible exports passed exact
checks across 90 attempted fits at this budget.

[Protocol](../../plan/as4-finite.md) · [Runner](../../../slrn/reset_as4.py)
· [Inputs](inputs.csv) · [Fits](fits.csv) · [Serialized records](records.csv)
· [Goal witnesses](goals.csv) · [Workloads](execution.csv)
· [Negative controls](controls.csv)

## How much did the prior buy?

**Measured.** Two actions act on eight named states. Each call observes
one successor from a reset. The three open layouts use different
labelings and are dependent controls. Counts and outcomes below
agree across all three. Each entry gives the number of distinct
complete pairs at **10 / 12 / 14 calls**, five to seven sources per
action. Zero means unsupported. A star marks a unique wrong pair.

| World | Direct | Even | Symbolic relation | Left only | Two-sided |
|---|---|---|---|---|---|
| Quaternion | 36 / 4 / 1 | 9 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |
| Dihedral | 36 / 4 / 1 | 9 / 1 / 1 | 1 / 1 / 1 | 0 / 0 / 0 | 1 / 1 / 1 |
| Commuting | 36 / 4 / 1 | 9 / 1 / 1 | 1 / 1 / 1 | 0 / 0 / 0 | 1 / 1 / 1 |
| Two orbits | 36 / 4 / 1 | 9 / 1 / 1 | 0 / 0 / 0 | 1 / 1 / 1 | 1 / 1 / 1 |
| Outside | 36 / 4 / 1 | 9 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Impostor | 36 / 4 / 1 | 9 / 1★ / 0 | 1★ / 1★ / 0 | 1★ / 1★ / 0 | 1★ / 1★ / 0 |

At ten calls the two-sided prior covered one more true pair than
the relation grammar and two more than left multiplication. On all
54 input prefixes its **entire completion set** equaled the union
of those two baselines' sets. This is a retrospective set comparison
on these fixtures. It gives no general equivalence or measured cost
for a combined solver.

At twelve calls parity picked the correct pair in five worlds,
including the outside pair. It also chose the wrong impostor pair.
Every wrong unique output differed from truth on exactly B(6) and
B(7). The quaternion and impostor inputs, completion hashes and
serialized outputs were identical within each method at both early
budgets. All early singletons were labeled CONDITIONAL. No incorrect
pair received CERTIFIED.

**Mathematical check.** With n known distinct destinations per
action, there are ((8 − n)!)² unrestricted pairs. At n = 6 swapping
two missing destinations changes permutation parity. Requiring even
permutations selects one pair regardless of whether that assumption
is true. At n = 7 the last image follows by elimination. Fourteen
calls is the first certifying budget **on this fixed schedule**.
A targeted observation of B(6) or B(7) would distinguish the planted
twins sooner. This screen did not compare active policies.

## Exact export and coverage

**Measured.** All three layouts passed the sign, inverse, schema,
outside and impostor rejection controls. The outside pair matches
the individual cycle types of the dihedral pair. Its mixed word
has a six-cycle, incompatible with the quaternion action family.

| Prior | Certified at 14 calls | Unsupported | Wire bytes per export | Median fit at 10 calls |
|---|---:|---:|---:|---:|
| Direct | 18/18 | 0 | 20 | 9.57 µs |
| Even | 15/18 | 3 | 20 | 18.62 µs |
| Relation | 9/18 | 9 | 14 | 8.18 ms |
| Left only | 6/18 | 12 | 16 | 12.75 ms |
| Two-sided | 12/18 | 6 | 16 | 39.34 ms |

The 60 certified exports had zero source, truth or reload discrepancies.
All 59,520 composition cases passed. Of 3,840 ordered goals, 384 were
unreachable, all in the disconnected control. All remaining witnesses
were shortest and reached the requested goal. These totals count
repeated operations on shared worlds.

**Cost boundary.** Medians describe 18 fit timings per prior including
unsupported cases. Structured fits enumerate 5,040 charts. Wire lengths
include the header and any chart. A compact direct encoding could rank
both permutations in four payload bytes. No compression or speed
advantage follows from these records. Workloads use a fresh cache at
Q = 1, 16, 64 and 256. The source check is shared per prefix.
In the workload table, composition and goal counts and check time
repeat for each Q. Count them once per export.

## Independent audit and provenance

The audit reconstructed all 738 unrestricted candidate instances
across the 54 prefixes. It used signed two-by-two complex matrices
for the quaternion units and canonical rooted traversals of each
action graph component to check membership under relabeling. All
270 completion hashes matched. The audit decoded 258 records,
including both witnesses for each of 54 ambiguous fits, checked
4,128 forward and inverse pairs, and replayed the composition cases.
Enumerating words through length seven verified the goal witnesses
and unreachable cases. All 15 rejection checks reproduced.

In `records.csv` the separator gives action index, source and the
two predicted destinations. In `goals.csv` each source column lists
paths to targets 0 through 7 in order. E denotes the empty word and
a dash denotes an unreachable target. Blank fields are inapplicable.

Python 3.12.3, one CPU core, 4 GiB, 720 s limit, no seed. Wall
3.414 s, CPU 3.433 s, peak 19,492,864 bytes. All three source
pins matched `2ecf2ae88d47a24cd445701db0abddd49f1b683d`.
The 159,650-byte `as4.json` has SHA-256
`cd573ae1dc51324a154e75cae88b438f37806a90436f9e00f8f5b8b701b43b4f`.

**Interpretation.** These classical arms establish finite export
fidelity after verified acquisition and earlier predictions conditional
on supplied priors. Keep [I-035e](../i035e-2026-12-31/README.md)
and [I-035h](../x5g1-2026-12-31/README.md) scoped to their original
experiments. Learned extraction, native SLRN, transfer and independent
held confirmation remain open.
