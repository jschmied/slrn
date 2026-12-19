# Can an order-blind shortlist support time selection?

**Stop before device evaluation.** At lags 128 and 160, the only
primary quartet on which D1-L P2 robustly selects the right written
byte four times cannot have both written bytes in M0's top two.
The proposed combination cannot clear the all-pairs requirement.

This is a retrospective feasibility check using the
[crossed results](results/at-h2t-crossed-2026-12-19/README.md).
The blind top-two experiment has not run. The decision below extends
the [earlier consistency rule](at-h2t-crossed.md) to a new endpoint
after seeing the pairwise results. It is exploratory.

## Frozen question

Can M0 discover the two bytes from public input alone, leaving
D1-L to choose between them using the public request? Keep the original
two-write histories, batches, four interventions, final checkpoints,
FP32 arithmetic and fixed 256× projected reads. No model sees the
other intervention, private lags, candidate identities or labels.
Never combine logits across requests or write orders. No fitting,
gain search, choice of permutation or change in shortlist length.

For each row, let M0 propose its two highest-scoring byte IDs among
all 256. Permit no target-based replacement or tie resolution. Require
each selected score to exceed every excluded score by more than the
two error allowances from the cross. For a fixed request require the
same unordered pair across write orders. M0 may change the pair when
the request changes. Each selector uses only its own scores for the
two proposed IDs. A tie inside the selector's error band fails.

Lock proposals before scoring coverage. A history is covered only if
both bytes are available on every row. Count an end-to-end win only
if the history is covered and the selector robustly chooses the right
byte on all four rows. With a stable pair per request, both orders
must be answered from the same pair and require opposite bytes.
Consequently perfect four-row answers already require coverage.

## Check the ceiling without new forwards

Use the private rows pinned by [the summary](results/at-h2t-crossed-2026-12-19/summary.json).
Verify the three row digests and join in order by history ID, split,
lags and labels. Keep the 870 primary histories separate from the
127 replay histories. Exclude only the three equal-byte checks.

For one M0 row let p be target minus paired byte and m target minus
best alternative, both raw. If `m < min(0, p)`, an outside byte beats
both. It occupies at least one of the two slots. Otherwise coverage
is still unknown because an outsider may beat the weaker byte.
Let U count histories with no such exclusion on any row. This is
an upper bound on coverage.

On a covered quartet the two D1-L scores being compared must be
exactly those in its saved pairwise margins. For each permutation
intersect the histories passing U with those satisfying
`pair[i] > band[i]` on every row. This bounds robust joint wins
without observing the actual shortlist. It uses labels solely in
the offline audit. It assumes the same frozen logits and scoring
tolerances as the original run.

| Primary lags | Distinct | U | P1 pair wins | P1 ceiling | P2 pair wins | P2 ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128, 160 | 173 | 48 | 29 | 7 | 1 | **0** |
| 128, 192 | 137 | 45 | 18 | 7 | 8 | 4 |
| 128, 224 | 133 | 45 | 53 | 16 | 24 | 6 |
| 160, 192 | 147 | 50 | 34 | 12 | 8 | 3 |
| 160, 224 | 133 | 54 | 27 | 14 | 13 | 7 |
| 192, 224 | 147 | 54 | 22 | 9 | 5 | 2 |
| Total | 870 | 296 | 183 | 65 | 59 | 22 |
| Separate replay | 127 | 43 | 25 | 5 | 5 | 1 |

On the single P2 pair win in the first row, the strongest outside
byte exceeds the stronger written byte by 0.49089, 0.48888, 0.49089
and 0.48888 logits. The top-two ceiling there is exact. Elsewhere
the bounds do not establish positive coverage, rank or recall.

## Decision order

1. Require both permutations to have more robust joint wins than
   reversed choices on covered histories in **each** primary lag
   pair. Even with zero reversals this needs at least one possible
   win per pair and permutation. A zero ceiling ends the proposal.
   This condition already fails.
2. Were the first condition feasible, score blind M0 coverage first
   and lock the private proposal records. Stop on any integrity
   failure, empty primary coverage cell or empty intersection with
   either selector's saved four-way wins in any cell.
3. Only after both checks would selection be informative. Keep all
   distinct histories in the denominator. Report covered, correct,
   reversed and unresolved by pair and permutation, raw totals and
   equally weighted rates. Compare with D0-L and M0 choosing from
   the same pair. Require both D1-L permutations to exceed both
   controls on equal-weight joint wins as well as clearing step 1.
   Report every near regression separately. No recommendation of
   gain or deployment follows from this two-write diagnostic.

The first stop leaves no job to dispatch. Relaxing the pair rule,
changing the content model or enlarging the shortlist would ask a
different question. The original matrix remains inconclusive.
