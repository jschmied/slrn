# AS-4 E0 · Finite generator extraction

**Completed · [I-052 open result](../results/i052-2027-01-02/README.md).**
The original engineering protocol follows.

**Prepared · 2027-01-02.** [Ranking](reset-ranking.md) · [AS-4](active-structure.md#as-4--analytical-model-extraction)
· [R-033](../research/ideas/r-033.md) · [R-014](../research/ideas/r-014.md)
· [S-030](../research/sources/s-030.md) · [Runner](../../slrn/reset_as4.py)

**Question.** Does a two-sided quaternion action fit identify missing
transitions beyond what simple permutation parity or symbolic relations
supply? After an unrestricted fit is certified, can the representation
reproduce every transition and inverse, composition and shortest goal
witness through a serialized executable?

**Scope.** This is the fixed-log, classical engineering part of arms
1 and 5. [I-035e](../results/i035e-2026-12-31/README.md) preserved
native fidelity with two factors and missed it with a smaller map.
[I-035h](../results/x5g1-2026-12-31/README.md) found classical ties.
Here the finite quaternion subgroup supplies a test of left and right
factors in unknown coordinates. We do not reuse a checkpoint, estimate
a continuous exponential or reopen [I-035i](../results/x5op-2026-12-31/README.md).
[I-050](../results/i050-2027-01-02/README.md) and
[I-051](../results/i051-2027-01-02/README.md) motivate testing prior
dependence and ambiguity. No square replay, privileged table input,
policy training, transfer, native SLRN or held evidence enters this screen.
The six-arm comparison, independent acquisition policies, SINDy-AE,
PySR, EDMD/DMDc and Koopman AE remain open.

## Evidence and comparisons

Pay one reset and one single transition per observation. For each of
two actions A and B observe only the successors of named states 0
through n−1 for n = 5, 6, 7. These nested prefixes cost 10, 12 and 14
calls in total per world. Every [fit](../../slrn/reset_generators.py)
uses only its two rows and declared prior. No layout, family, inverse,
composition or task answer reaches a fit. Compare distinct complete
pairs of permutations on the eight named states. Count equivalent
parameterizations of the same pair once.

| Prior | Allowed pair |
|---|---|
| direct | Any two permutations, with indexed lookup |
| even | Each permutation is even |
| relation | In a common unknown chart AˣBʸ, x modulo four, y modulo two, with BA = AˢB, B² = Aᵗ for s in {1,3}, t in {0,2} |
| left | Left multiplication by two signed quaternion units in a common unknown chart |
| both | Each generator maps z to l z r⁻¹ in a common unknown chart on ±1, ±i, ±j, ±k |

**Mathematical checks.** A right translation can send named state zero
to the identity. It leaves regular left actions unchanged and conjugates
the right factor of a two-sided action within the same group. Search
all 7! remaining charts. Negating both quaternion factors preserves the
action, giving 32 distinct two-sided moves. The [verifier](../../slrn/reset_generator_check.py)
independently completes each prefix first, then propagates vertex matches
through the two labeled graphs, restarting in disconnected components.
It uses four-component Hamilton products and explicit relation tables.
Require equal completion sets. Unrestricted counts must be 36, 4 and 1.
At six rows, swapping the two missing destinations reverses parity.
Exactly one completion per action is even.

Use the three fixed layouts in `GAUGES`, with the identity layout
reserved for smoke. Each layout applies a common relabeling to the
following controls. Treat the layouts as dependent.

- The quaternion pair, dihedral pair and commuting pair all admit
  symbolic and two-sided exports. Only the quaternion pair among
  these three admits a left-only export.
- A disconnected pair of inverse four-cycle actions admits left and
  two-sided exports. Exactly 32 ordered goals are unreachable.
- The outside pair matches the dihedral generators' individual cycle
  types. Its mixed word has a six-cycle. Every two-sided product
  raised to the fourth power is the identity. Require rejection by
  both quaternion models and the relation grammar.
- The impostor swaps B's destinations for named states 6 and 7
  after relabeling. It agrees with the quaternion log through twelve
  calls. Require identical fits at both shared prefixes, including
  the wrong unique two-sided prediction at twelve calls. At fourteen
  calls only direct can represent the impostor.

## Decisions and cost

Report `UNSUPPORTED` for zero completions and `AMBIGUOUS` for more
than one, with two serialized witnesses and a separating missing
transition. A unique fit at ten or twelve calls remains `CONDITIONAL`.
Record whether the truth belongs to the class, exact agreement and
every wrong unique prediction. Compare earliest correct unique fits
on the same representable worlds, alongside all misses and exclusions.
A gain over parity at ten calls demonstrates the effect of a stronger
prior. A tie favors the simpler prior. The shared-prefix impostor
prevents an unconditional discovery claim.

Only a unique unrestricted source at fourteen calls permits
`CERTIFIED`. Require equality of the source and independent truth
and exact agreement after reload on all 16 edges and their inverses.
Score every start on all binary action words of lengths two through
six, 992 cases. Compare all 64 ordered shortest paths and unreachable
answers from breadth-first search with independent all-pairs distances
and replay the submitted witnesses. Require rejection of sign,
schema, inverse and incompatible-source controls. Any acceptance of
an incorrect certificate, set disagreement or failed control invalidates
the screen. Report missing exports in coverage and score fidelity
separately where eligible.

Each record has a four-byte header. Direct and even carry 16 labels.
Structured records include eight chart labels and either two relation
parameters or four factor labels. Report actual wire lengths. The
encoding uses whole bytes per label. Two permutations can also be
ranked in four payload bytes since 8! fits in 16 bits. Wire length
alone cannot establish compression.

Time fits, serialization, validation including loading, exhaustive
checks and cached goal workloads at Q = 1, 16, 64 and 256 separately.
Each Q starts with an empty cache. Include `source_check_ns` once
per panel and charge common work in total CPU and wall time. Verifier
template classes are cached within a process. Timings are descriptive.
There is no speed verdict. No cost revision to [I-041](../results/i041-2027-01-01/README.md).

## Run

Python 3.12 standard library. One CPU core, 4 GiB, 720 s outer
limits. No seed. Use fresh paths.

```sh
python -m slrn.reset_as4 --smoke --out as4-smoke.json
python -m slrn.reset_as4 --open --out as4.json
```

Require zero exit, complete `DIAGNOSTIC` in open mode and three
checked layouts with six cells each. Each cell has three prefixes
and five fits. Use `records_hex` to replay the first two witnesses
or sole export. Completion and input hashes cover sorted compact
JSON arrays. The runner checkpoints after each cell and reserves
ten seconds for finalization. Its last timing sample precedes the
final metadata write. Preserve partial and invalid receipts.
