# AS-2 · Can action sequences separate the I-054 twins?

**Completed · [I-055 open result](../results/i055-2027-01-02/README.md).**
The original engineering protocol follows.

**Prepared · 2027-01-02.** [Ranking](reset-ranking.md) · [R-033](../research/ideas/r-033.md)
· [R-030](../research/ideas/r-030.md) · [S-030](../research/sources/s-030.md)
· [Runner](../../slrn/reset_as2_suffix.py) · [Policy comparison](../../slrn/reset_probe_policy.py)

**Measured context.** In [I-054](../results/i054-2027-01-02/README.md)
the fitted linear reader preserved the entire visible label set.
The two-sided prior nevertheless made 21,942 unique errors on the
28,994 paired alternatives. Each alternative gave the same single-step
readings as its partner. Can the same sensor distinguish those rules
after additional actions? Which ambiguities persist for every word?

## Evidence and budget

**Design.** Recreate the [I-054 inputs](as4-alias.md) in the same
panel and world order, including the outside example and output-swap
twins. Keep all 764 sensors and 38 worlds. Refit the exact linear
reader once per sensor. Charge 16 calibration resets and 14 passive
reset/step calls per standalone problem. All labels, starting evidence
and direct candidate indices have the I-054 convention. Infer the
visible partition from the calibration scores. No chart, family,
truth, noise coordinates or verifier feedback enters probe selection.
The earlier two-sided prior is scored only after acquisition.

Each new call resets to any named state, executes a binary word
left to right and returns one terminal reading. Intermediate states
are hidden. The same sensor uses exposure (11 + word length + reset
index, −10 − final action index). Its exposure is independent of
the destination. Each call costs a reset, one read and the actual
number of transitions. Report twin probes separately. Repeating
a one-step call gives no information beyond the original 14.
The final source per action follows by elimination of visible counts.

**Primary stratum.** Two merged pairs, all 210 partitions. At most
four extra calls in the separating plan. Report shared, extra and
outside classes separately. Keep the remaining merge counts as
diagnostics, with at most twice the number of merged pairs in extra
calls. This is a new observation regime following the fixed menus
of [I-051](../results/i051-2027-01-02/README.md). It preserves
[I-041](../results/i041-2027-01-01/README.md) and the
[closed decisions](../research/CLOSED.md).

## Separating plan and limits

**Mathematical argument.** Each merged pair has two incoming
sources per action. The unknown is which source maps to which
member. Swapping the two destinations independently for either
action leaves the passive log unchanged. With k merged pairs
there are 4ᵏ candidate tables.

For a pair u,v, look for a word that ends in different visible
classes from u and v. Start with actions whose visible successors
already differ. If they agree, the two distinct images occupy
another merged pair, possibly the original one. Prepend that
action to a separator for the image pair. Proceed in simultaneous
rounds, preferring A on ties. The first successful round gives the
shortest separator by induction on word length. At most k rounds
split any pair. Pairs left over map among themselves under both
actions, so no finite word can separate their members.

For each separable pair in increasing depth order, choose the lower
of the two incoming sources under each action. Execute the action
followed by the separator. The downstream orientations along the
suffix concern strictly shorter separators and have already been
resolved. Thus each reading determines one new orientation. The
whole schedule is fixed by the passive evidence. If r pairs remain
inseparable, 2(k−r) calls of length at most k+1 leave exactly 4ʳ
tables. All have identical observable behavior for every named
reset and every word. A differing orientation into a separable
pair would be detected by the schedule. These claims concern this
permutation model with visible classes of size at most two.

**Checks.** Enumerate all consistent tables independently of the
selector and filter by actual sensor replies. Separately refine
state classes under the true successor tables until stable. Compare
the entire partition of candidates by probe transcript with that
by stable successor classes. Require equal-sized transcript cells,
correct shortest depths and retention of truth. When one table
remains, serialize, reload and verify its forward and inverse maps.
Otherwise refuse exact recovery and retain a distinct consistent
witness. Replay the same schedule on the paired twin and check its
posterior. Distinguish separating the twin from recovering the full
table. Any disagreement invalidates the run.

## Does adapting to responses save calls?

**Design.** At k = 2 offer all 96 reset/word combinations of lengths
two and three to every policy. Shortest separators already suffice
to attain the observable partition within this menu. Score the
mean additional calls to identify the observable equivalence class
under a uniform distribution over **all 16** passive completions
per log. An irreducible class can contain several named tables.
Resolving such a class still requires refusal on the named task.

- Compare the separating plan with greedy information gain, minimum
  expected adaptive calls and the best fixed ordering with early
  stopping. Policies optimize call count. The separating schedule
  also records the exact transition count.
- For adaptive search, charge the number of remaining candidates
  plus the sum of child costs, minimized over informative tests.
  A completed class costs zero. Greedy chooses the split minimizing
  the product of child sizes raised to their own sizes. Equal scores
  favor shorter words, then action order, then reset index.
- For fixed search, charge all candidates in unfinished cells.
  Apply the same next test to every cell, dropping completed cells.
  Minimize over refinements. The sum of independent adaptive costs
  lower-bounds any common continuation. Prune branches that cannot
  improve the incumbent. Replay the selected order. A fixed sequence
  can stop at different times on different branches.
- Collapse identical answer partitions and omit constant tests.
  Compare full-menu classes against the separating plan. Require
  adaptive cost at most either comparator and fixed cost at most
  the separating schedule. The four-call limit applies to that
  schedule. The exact mean-cost searches allow longer branches.

**Decision.** First require exact recovery on every identifiable
case and correct refusal on every impossible case. Compare passive,
two-step and longer probes. Count earlier unique two-sided predictions
confirmed, disproved and still conditional. Report twin separation
and named recovery independently. Then measure adaptive savings versus
fixed and greedy on the common objective. [I-043](../results/i043-2027-01-02/README.md)
and [I-046](../results/i046-2027-01-02/README.md) motivate retaining
both comparisons. A 20% saving over fixed measures adaptation only.
A tie with optimal adaptation leaves no room to improve greedy on
this objective. No training, held transfer, native execution or
speed verdict follows from this open engineering screen.

## Run and read the receipt

Python 3.12 standard library, one CPU core, 4 GiB, 720 s outer
limits, no seed. Preserve incomplete receipts and use fresh paths.

```sh
python -m slrn.reset_as2_suffix --smoke --out suffix-smoke.json
python -m slrn.reset_as2_suffix --open --out suffix.json
```

Require zero exit, complete `DIAGNOSTIC` for open, 29,032 logs,
2,174,854 passive candidates, 28,994 twins and 127,680 candidate
instances for the primary policy comparison. Smoke uses five
sensors and five worlds overlapping the open run.

Within each panel, records follow `worlds` order. A probe stores
the source and word, and its reading is the set of tied labels.
Use `survivors`, `target` and `twin` as zero-based I-054 indices.
Depth counts limit **word length**, including the initial action.
The policy fields give total calls across 16 candidates. Divide
aggregate policy counts by `policy_population`. The fixed order
uses zero-based indices into `MENU`. These policy counts are separate
from the actual probes on the chosen original and twin. Shared
preparation and verifier work enter total runtime through the final
sample before the last write. For transport use gzip if needed and
retain the original JSON digest.
