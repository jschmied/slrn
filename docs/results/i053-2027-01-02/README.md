# I-053 · AS-4 finite prior census

**Measured · DIAGNOSTIC · 2027-01-02.** The two-sided quaternion
prior uniquely recovered 1,982 of 2,072 pairs given ten observations
per log. The union of the relation and left-only models recovered
760. **All 1,222 additional successes came from broader coverage.**
On all 784 logs whose truth both models supported, their full sets of
possible answers agreed. Checking just the cycle types of three short
words also matched the two-sided sets on every log in this census.

[Protocol](../../plan/as4-census.md) · [Runner](../../../slrn/reset_as4_census.py)
· [Classes](orbits.csv) · [Logs and candidate sets](logs.csv)
· [Outcomes](outcomes.csv) · [Paired comparisons](comparisons.csv)
· [Alternative truths](alternatives.csv)

## Where the earlier tie holds

**Measured.** [I-052](../i052-2027-01-02/README.md) found the same
two-sided and union sets on 54 selected prefixes. Here we fix ten
calls and cover all 37 two-sided action pairs up to simultaneous
state relabeling, with action order preserved. Each representative
contributes all 56 ways to observe five common sources for A and B.
Each log costs ten resets and ten steps. The cases weight classes
equally. They include dependent masks and the smoke controls.

| Truth class | Logs | Two-sided singleton | Two-sided ambiguous | Union singleton | Union ambiguous | Union unsupported |
|---|---:|---:|---:|---:|---:|---:|
| Shared, 14 classes | 784 | 760 | 24 | 760 | 24 | 0 |
| Extra, 23 classes | 1,288 | 1,222 | 66 | 0 | 0 | 1,288 |
| All | 2,072 | 1,982 | 90 | 760 | 24 | 1,288 |

All singletons in the table matched the chosen truth. Of the 90
ambiguous two-sided fits, 60 retained two pairs and 30 retained
three. All 392 logs from the seven connected classes had unique
two-sided fits. Sixteen disconnected classes had at least one
ambiguous fit. Direct retained 36 choices and even parity retained
nine on every log. All singleton predictions remain **conditional**.

## How often could the same evidence mislead?

**Measured.** Treat each completion outside the two-sided family
as an alternative truth with identical observed transitions.
The second column counts log/alternative pairs in each nested pool.
The third counts those for which the two-sided fit gives a unique
wrong answer. The remainder received ambiguous fits.

| Alternative pool | Outside family | Wrong singleton |
|---|---:|---:|
| Unrestricted | 72,400 | 69,370 |
| Even | 16,456 | 15,856 |
| Allowed cycle shapes | 0 | 0 |
| Joint fingerprint | 0 | 0 |

For instance, on each of 1,982 singleton logs all 35 other pairs
would make that answer wrong, including eight even alternatives.
The last two rows contain **no outside examples**. They supply no
estimate of safe rejection. These counts reuse observations and
give no population error probabilities.

## Two different reasons for a tie

**Mathematical guarantee.** The [signed-pairing argument](../../plan/as4-census.md)
characterizes the two-sided family exactly on eight labels. The
audit independently generated the same 91,036 labeled pairs under
both descriptions. This equivalence holds for arbitrary masks.

**Measured.** On these logs the separate cycle filter and the joint
fingerprint filter also retained exactly the two-sided sets. The
fingerprint uses the ordered cycle shapes of A, B and B after A.
It has access to the family catalog. The separate filter checks
each shape against the four allowed shapes individually.

**Mathematical counterexample outside the census.** Write each
permutation as images of 0 through 7. Let A = `23106754` and
B = `13456072`. A, B and B after A each consist of two four-cycles.
This joint fingerprint occurs in the family, for example with
the same A and B replaced by `45761023`. But applying A, A, B
in that order to the original pair gives `31540627`, with cycles
(0 3 4) and (2 5 6) and two fixed points. Every word in the family
has fourth power equal to the identity. Both short-cycle tests
therefore accept a pair excluded by the exact prior. This witness
was constructed during audit and is excluded from all totals.

## Reproduction and audit

**Verified.** The audit used complex two-by-two matrices for the
quaternion units, enumerated labeled images under changes of chart
and explicitly partitioned them by relabeling. It separately enumerated
the 105 pairings and even sign patterns. It reconstructed all 74,592
candidate instances and 18,648 sets from the observed rows, checked
every target, mask and component size and recomputed every summary.
All four source hashes matched `d91fa75791e3fa969ee6abc20b6eb3164985ac22`.
The receipt reports 37 original chart replays.

Read masks, observed rows and permutations as strings preserving
leading zeros. In `logs.csv` each method column is an integer bitset.
Order the six ways to assign missing destinations to ascending missing
sources lexicographically for each action. Bit 6i+j selects completion
i of A and j of B, starting at zero. The target column gives the true
bit index. In `orbits.csv` the one, two and three columns count masks
by two-sided set size.

The 477,202-byte `census.json` has SHA-256
`607bff93514ec1a466c73931243629d14bdd81e1174a110881daf5d8a187de4b`.
Python 3.12.3, one CPU core, 4 GiB, 720 s limit, no seed. Wall
4.191 s, CPU 4.207 s, peak 21,516,288 bytes. Shared caches and
verification preclude per-method timing conclusions.

**Recommendation.** Keep short-cycle and exact pairing baselines
in future finite comparisons. A gain over the union alone establishes
no need for quaternion arithmetic here. Learned extraction, native
SLRN, transfer and independent confirmation remain open.
