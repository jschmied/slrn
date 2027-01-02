# AS-3 · Can target history replace calibration after a sensor shift?

**Completed · [I-057 open result](../results/i057-2027-01-02/README.md).**
The original engineering protocol follows.

**Prepared · open CPU control.** [Ranking](reset-ranking.md) ·
[Protocol family](active-structure.md#as-3--representation-transfer) ·
[Runner](../../slrn/reset_as3_shift.py) · [Tests](../../tests/test_reset_as3_shift.py)
· [R-033](../research/ideas/r-033.md) · [R-030](../research/ideas/r-030.md)
· [R-014](../research/ideas/r-014.md) · [S-030](../research/sources/s-030.md)

**Measured motivation.** [I-056](../results/i056-2027-01-02/README.md)
charged a shared calibration once while its target-only comparator
started fresh every time. The two calibrated readers tied. Their 6.17%
batch saving at equal prices leaves the value of pooling unresolved.

**Question.** How many synchronized repeats does source calibration
save over a solver retaining target history when the sensor changes
between source and targets? Which savings require a bound on the
shift? Can a stale reader give a wrong answer after paying for a repeat?

## Locked open design

Keep the I-056 two-slot sensor, eight named states and two permutations
per slot. The admissible frame consists of orthogonal columns Uᵢ,Vᵢ of
squared norm 16. The simulator uses the same Walsh construction. Before
the stream, exchange Uᵢ and Vᵢ at a hidden subset of physical labels.
This leaves all diagonal anchors unchanged. An off-diagonal reading can
now contain two original U columns or two original V columns. The
exchange persists throughout a stream. Each episode has an independent
unknown choice of which global slot is true.

- **Primary.** Give the source-assisted pair the public bound of at
  most two exchanges. Cross all 28 two-site masks with both orders.
  Report eight one-site masks and the unchanged case separately under
  that same bound. No method receives the actual count or affected names.
- **Unrestricted control.** Also score a source-assisted solver allowing
  all 256 masks on every stream. Stress masks 0x33, 0x5a and 0xf0 use
  this unrestricted class for both source readers. No false sparse
  promise is supplied. These examples do not exhaust dense shifts.
- **Schedule.** Each stream has 16 episodes. Cross slot order, true
  channel and the four I-056 phases, fastest axis last. Use phase orders
  (0,1,2,3) and (1,0,3,2) in each block. Cycle the three open layouts
  by (8 × slot order + 4 × channel + phase) modulo three. This pairs
  the exact same episodes in both orders. Start with empty target memory
  for each of the 80 streams. No data cross streams. The 1,280 episodes
  are dependent controls. Smoke uses only the identity layout and masks
  0, 1, 3 and 0x33.
- **Access.** All methods get eight named diagonal anchors and the same
  16 single transitions per episode, then may repeat a transition with
  both slots synchronized to its true output. No future inputs, feedback
  on predictions, schedule, physical names or law library enter a solver.
  The two action tables in each slot can be arbitrary permutations.
  Order and law are scoring metadata only.

## Comparisons

| Receipt key | Evidence retained during one stream | Source charge |
|---|---|---:|
| `cold` | Current target only | 0 |
| `pooled` | All earlier target constraints and local column references | 0 |
| `linear` | Same target history plus frozen least squares under the declared bound | 16 |
| `contrast` | Same access as linear, with centered source differences | 16 |
| `unrestricted` | Centered differences with all shifts allowed | 16 |
| `stale` | Conditional zero-shift guess on each target, scored separately | 16 |

**Source information.** Each source method uses the same I-056 pairs
(i,i) and (i,i+1 modulo eight). Align names by anchor equality. For
each discordant endpoint i test whether its original column is Uᵢ
or Vᵢ. In this Walsh frame the frozen linear solution sets the sole
unobserved coordinate to zero. At an included endpoint its normalized
score is 1 or 0 for mixed columns, 7/8 for two U columns and 1/8 for
two V columns. Threshold at 1/2. This off-grid property is specific
to this fit and frame. The classical control integrates successive
differences Vᵢ₊₁ − Vᵢ and subtracts the mean. Positive dot product
with the centered Vᵢ identifies its presence. Test every distinct
endpoint pair and all four column choices.

**Target information.** Both target-only solvers align raw anchors by
equality across relabelings. For each label, the first discordant
reading containing that label defines a local reference. Another such
reading has positive dot product with it exactly when the same column
is used. If both endpoints coincide as an unordered pair, the two
observations are either identical or use opposite columns at both
endpoints. Otherwise only the common endpoint can contribute. Thus
each label needs one unknown orientation bit. Without a source, even
a sparse shift promise leaves the initial frame arbitrary.

**Exact inference.** Enumerate admissible masks in sorted anchor order.
Require opposite corrected sides within each discordant reading and
a permutation for each completed row. Either global slot can supply
the named table. Deduplicate tables while retaining all supporting masks.
A paid repeat reads a diagonal anchor. Plan by minimizing worst remaining
depth over the table set, breaking ties by total depth under recursively
chosen subtrees, then public transition index. Stop only at one table.
Keep every mask supporting it. No oracle labels are added to history.
The stale ablation assumes no exchanges, refuses incompatible logs and
otherwise uses one repeat to pick a channel. Its outputs remain guesses.

## Independent checks and price test

**Mathematical checks.** Relative to the simulated mask, a trial mask
must differ equally at the endpoints of every discordant edge. Otherwise
the two columns could not have come from opposite slots. On each
previously solved episode the difference must also be constant over
all its discordant labels because the true slot was global within that
episode. These conditions suffice by swapping columns and choosing
the corresponding channel. An independent scoring pass enumerates those
physical alternatives and requires exact equality with every solver's
pre-query table set. Cross-check cold sets against the I-056 Gram solver.
Require the unrestricted source and pooled target sets to coincide,
and the two equal-access source readers to agree on queries and surviving
masks. Check all answers before verifying the common direct export on
992 word/start pairs and 64 shortest paths per episode.

**Prediction from the design.** A first phase of 1 touches all labels.
A first phase of 0 touches four labels and each discordant pair in phase
1 touches one of those four. Solving phase 0 therefore links all phase
1 pairs through the shared orientation. After phase 1 every physical
label is linked. One repeat per subsequent episode is necessary and
sufficient because the global channel is still unknown. The pooled
target solver should pay 17 or 19 repeats per stream, including its
first two or four. Even a perfect source reader needs 16. This caps
the possible saving at one or three repeats. A discrepancy invalidates
the interpretation and calls for an audit.

**Primary readout.** Compare total synchronized repeats per 16-episode
stream on the two-site stratum, split by order. Report episode one
and later episodes separately. Also report conditional coverage at
caps 0, 4, 16–20 and 64 given fully paid earlier episodes. The caps
describe the current episode only. Count wrong and refused stale
guesses separately. Charge 128 target resets and 256 passive transitions
per stream plus repeats and the source charge. At equal prices compare
`unit_cost`. If a repeat costs s and a source reset r, source reuse
pays only when repeats saved × s exceeds 16r. Report ties explicitly.
Physical fit and verification work is shared for diagnostics. There is
no measured efficiency or held transfer claim.

**Decision.** If pooling exhausts the advantage after episode one,
retain it for future comparisons. If a sparse shift bound helps, credit
only the matched-prior comparison. A tie with classical differences
leaves no evidence for training on this fixture. Preserve the six-state
holdout, the closed recipes and the separate native SLRN gates.

## Reproduction

Python 3.12 standard library, one CPU thread, 4 GiB, 720 seconds per
invocation, no seed. Use fresh paths. A resource interruption leaves
an incomplete receipt.

```sh
python -m slrn.reset_as3_shift --smoke --out shift-smoke.json
python -m slrn.reset_as3_shift --open --out shift.json
```
