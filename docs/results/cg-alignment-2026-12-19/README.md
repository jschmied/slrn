# CG-K · frozen read alignment · 19 December 2026

**Close the current C2-0 and Q4-0 training line at this budget.**
On 128 isolated far writes the vocabulary head got **1 right in each
vector arm and 76 in M0** at update 245. Scaling the vector reads to
roughly M0's read RMS left both at 1. Changing the written byte moved
scores in the expected direction, but that preference rarely put the
target ahead of all 255 alternatives.

The [prespecified rule](../../cg-alignment.md) returned
`local_competition` and kept training closed. Closing this comparison
is our recommendation based on the full sequence of tests. The rule
alone identifies a mechanism to inspect.

## Where the target loses

The [width test](../cg-width-2026-12-19/README.md) recovered 128/128
isolated bytes in every arm using a dictionary conditioned on the query
key. Here we apply the model's own shared vocabulary head. S multiplies
projected reads by the previously fixed factors of about 90.08 and
86.01 for the two blocks. M0 runs at native scale.

| Far/1 | Read RMS 0 / 1 | Reads alone hits | Mean target rank | Change alone hits | Full hits | Obstacles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-0 S | .1748 / .1717 | 3 | 68.40 | 2 | 1 | 95 |
| Q4-0 S | .1751 / .1721 | 2 | 67.65 | 3 | 1 | 97 |
| M0 native | .1684 / .1651 | 67 | 4.24 | 112 | 76 | 47 |

Reads alone uses the sum of the two projected reads. Rank on this sum
counts every tying rival ahead of the target. Change alone uses the
difference between final residuals with both reads and with neither,
including the downstream response. Both are diagnostic projections.
A common positive multiplier on the sum cannot change its rank. The
full network can respond nonlinearly to a gain before later branches.

For each history fix the best non-target rival of the full path.
At its final RMS denominator, the mean no-read contribution plus the
mean change gives the full target margin. C2-0 S gives −1.5071 + 0.0610
= −1.4461, Q4-0 S gives −1.5115 + 0.0649 = −1.4466 and M0 gives
−1.1294 + 1.2826 = +0.1532, rounded. An obstacle means the change helps
but the full margin stays negative. Both S arms exceed the threshold
of 64 histories. Selecting the rival on the full path limits the
inference. A negative baseline alone cannot establish that the local
stream learned to suppress memory.

## What changes when the byte changes

Replace the sole far WRITE byte b by c using XOR masks 1, 17, 85 and
255. Compare the original with the edited reads in the original context.
D measures the direct change favoring b over c. T includes downstream
branches at the original final denominator. L is the actual change in
the logit gap after normalization. Positive signs favor the original
byte. Natural replacements retain the edited norms. Matched replacements
restore each original block's norm.

Both reads are replaced together below. Average over masks within
history first. Each support check requires a mean of at least 0.05 and
at least 80 strictly positive history means out of 128.

| Arm | Natural L | Matched D | Matched T | Matched L | Positive D / T / L, matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-0 native | .001928 | .001893 | .001946 | .001935 | 114 / 118 / 117 |
| Q4-0 native | .001971 | .001920 | .001981 | .001971 | 117 / 119 / 118 |
| C2-0 S | .167782 | .164503 | .168956 | .167975 | 115 / 116 / 116 |
| Q4-0 S | .171666 | .166776 | .171918 | .171005 | 117 / 119 / 118 |
| M0 native | 5.533118 | 1.098343 | 5.542549 | 5.512418 | 128 / 128 / 128 |

All four checks pass in both S arms and M0. None meets the negligible
response criterion. The two native vector arms miss the magnitude
threshold. For comparison, C2-0 S natural L on mask 1 alone is .152424.
The four edits per history do not provide 512 independent samples.

M0's matched L is about 2,848 and 2,797 times the native vector effects
and 32.8 and 32.2 times the S effects. Two differences account for most
of the gap at S. M0 starts with about 6.6 times the direct contrast.
Its ratio of mean T to mean D is 5.05 versus about 1.03 in both S arms.
The second feed-forward branch alone adds 3.648 in M0 versus .0012
and .0016 at S. The pooled vector means show little net downstream
cancellation. Effects on individual histories could still cancel.

## All six cells

Each entry gives correct first queries out of 128 in path order
**00 / 10 / 01 / 11** for neither read, block 0 alone, block 1 alone
and both. A disabled read is zero at the query. Later branches are
recomputed. This differs from replacing a read with one from an edit.

| Cell | C2-0 S | Q4-0 S | M0 native |
| --- | ---: | ---: | ---: |
| Near 1 | 76 / 79 / 79 / 76 | 76 / 78 / 80 / 76 | 57 / 96 / 91 / 118 |
| Near 4 | 64 / 72 / 74 / 75 | 64 / 71 / 74 / 72 | 62 / 101 / 94 / 117 |
| Near 16 | 55 / 52 / 54 / 54 | 55 / 54 / 58 / 59 | 33 / 87 / 68 / 112 |
| Far 1 | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 0 / 24 / 7 / 76 |
| Far 4 | 1 / 1 / 1 / 1 | 1 / 2 / 1 / 2 | 0 / 25 / 17 / 69 |
| Far 16 | 0 / 1 / 1 / 0 | 0 / 1 / 1 / 2 | 1 / 19 / 8 / 39 |

At far/16, enabling both reads at S improves mean NLL over 00 by
.1294 and .1158 nats. Yet the changes against the full path's rival
at its denominator are −.5104 and −.4390. Near/16 NLL worsens by
.0152 and .0153. Interference also precedes the vocabulary head.
The earlier far/16 template test recovered 84/128 before gating in
each vector arm and 13/128 and 8/128 after projection. M0 recovered
124/128 before projection and 119/128 after it.

## Budget and limits

Keep M0 as the reference. The [fixed-scale pilot](../../cg-read-path.md)
would cost 15,155,200 positions, but the frozen improvement criteria
failed. Two fresh controls, M0 and even one vector through 1,220 updates
would cost 19,988,480 positions before parity checks. **17,709,568
remain unspent.** Neither widening nor a learned gain follows from
these results.

Scale from initialization could change learning dynamics. A fixed
multiplier on each bounded write after its nonlinearity also scales the
read in the linear recurrence with unchanged gates and projection.
Changing the pre-activation or learning the gain would pose different
questions. A stronger reason to revisit the design would be a means
to suppress other keys while preserving a shared byte representation
and a measurable resource advantage over M0. Require evidence on both
isolated rank and competing writes.

This is one stopped [v2](../cg-k-v2-2026-12-19/README.md) seed pair
and reused validation histories. Only far/1 at S and native M0 determine
the decision. The trace cannot settle performance after longer training
or the general capacity of vector binding.

## Evidence

The execution host reported a successful deterministic single-thread
CPU run with frozen FP32 models, FP64 analysis and zero new training
positions. The [summary](summary.json) records the source revision,
prior report hashes, scales, state commitments, flags and three file
receipts of 768 rows each.

- [Cells](cells.csv) give obstacles, changes and marginal effects.
  [Paths](paths.csv) include both native vector arms and paired gains
  and losses against 00.
- [Blocks](blocks.csv) give RMS, ratios, cosines and defined counts.
  [Terms](terms.csv) give six contributions and partial ranks.
  [Direct scores](direct.csv) cover individual and summed reads.
- [Substitutions](substitutions.csv) give every mask, norm and block
  choice. [Pooled contrasts](pooled.csv) retain support and maxima.

The report SHA-256 is
`bac506746193024120bd1fb3443570d52d35ddcb66cf5e1168f909490bcdae01`
at revision `6924b4e7d82ecff818c4cbef999cc05b369eecfd`.
Independent checks reproduced the aggregate summaries from the tables,
the decision and prior head results. Private rows and checkpoint binaries
remained on the execution host. Their hashes and per-history counts
could not be independently recomputed from this report.
