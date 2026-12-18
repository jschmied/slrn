# A-K D0 diagnostic · 18 December 2026

**Investigate isolated retrieval and interference separately.** D0 lost
more than one nat to each matrix model even with only the target write
active. The other 15 writes widened both gaps. Any follow-up should
report both components so an improvement in one cannot hide a loss in
the other.

- **Isolated retrieval.** Test read amplitude first. Removing decay
  helped until the projected reads were restored to their native norms.
  Test gate allocation separately at fixed norm. The uniform gate still
  helped under that control.
- **Interference.** Start with block 1. Its excess contribution cleared
  the decision threshold against both matrices. Block 2 cleared it only
  against M0.
- **Decoder.** The linear probe gained 21 correct answers on D0, with
  uncertainty spanning both a loss and a useful gain. Defer a decoder
  change. This test cannot establish that the binding lost information.

These are priorities for later tests. The replay used offline knowledge
of the target write. It supplies no deployable correction, new training
result or change to the screening rules.

## What was measured

The [protocol](../../ak-d0-diagnostic-proposal.md) fixed the contrasts
after the [21/22 means](../ak-read-gain-replication-2026-12-18/first-query.csv)
were known. We used the same three A-K P1 checkpoints at update 977.
Each of 1,000 far A1 histories had 512 tokens, 16 writes and eight queries.
Only the earliest query counted. All writes preceded it, so no earlier
read could have entered the attention cache. The target-only replay
kept all tokens and restricted memory writes in both blocks to the
target position. A genuine one-write history is a different task.

Loss is negative log likelihood of the correct value in nats, averaged
equally over histories. Lower is better. The penalty is intact loss less
target-only loss. G is D0's target-only loss minus the comparator's.
C is the difference between their penalties.

| Arm | Intact | Target only | Penalty | Penalty 95% interval |
| --- | ---: | ---: | ---: | ---: |
| D0 | 3.6144 | 1.3300 | 2.2844 | [2.2030, 2.3658] |
| M0 | 0.6465 | 0.0483 | 0.5983 | [0.5559, 0.6422] |
| M0-d | 1.9551 | 0.2802 | 1.6749 | [1.6048, 1.7463] |

| D0 minus | G | C | Intact gap = G + C |
| --- | ---: | ---: | ---: |
| M0 | 1.2817 | 1.6861 | 2.9679 |
| M0-d | 1.0497 | 0.6095 | 1.6593 |

Which component is larger depends on the comparator. M0-d shares D0's
decay spectrum and incurred a much larger penalty than undamped M0.
The arms trained separately. Their difference alone cannot identify
the causal effect of decay. All identities hold before rounding.

## Isolated target

Each change applies to both blocks at the first query. Undamping replaces
the isolated state with the original target write. A uniform gate assigns
each D0 mode weight 1/16. Matching restores the native projected read's
L2 norm in each history and block, after gain where applicable.

| Arm | Native | Undamped | Matched undamped | Uniform | Matched uniform |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 | 1.3300 | 0.8935 | 1.3511 | 1.2007 | 1.2024 |
| M0 | 0.0483 | 0.0483 | 0.0483 | — | — |
| M0-d | 0.2802 | 0.1270 | 0.2802 | — | — |

Removing decay narrowed D0's gap to M0-d by 0.2832 nat. The D0 benefit
fell from 0.4365 to −0.0211 nat under norm matching. That makes amplitude
the first control to test. The small matched effect gives
little support for changing relative decay rates. The gate benefit
survived norm matching at 0.1276 nat. Its adjusted lower bound was
0.1092, only 0.0092 above the threshold. Neither intervention tested
the effect on an intact memory or their combined effect.

### Can a fixed linear decoder recover more?

The probe used both native isolated reads, 512 features in total.
Each arm fitted one FP64 ridge classifier with penalty 0.001 and an
unpenalized intercept on the same 2,930 ordinary far training histories
across all loads. The [protocol](../../ak-d0-diagnostic-proposal.md)
fixes fit-only centering and pooled RMS scaling. No probe score entered
the replay. Counts below are out of 1,000 evaluation histories.

| Arm | Native hits | Probe hits | Misses recovered | Hits lost | Lift (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 | 812 | 833 | 137 | 116 | +2.1 |
| M0 | 1,000 | 918 | 0 | 82 | −8.2 |
| M0-d | 995 | 899 | 5 | 101 | −9.6 |

The D0 gain masks substantial turnover. The probe recovered 137 native
misses and lost 116 native hits. Both matrices lost accuracy with this
probe, and M0 had no headroom. The fixed classifier gives no evidence
for a general decoder replacement.

## Competing writes

Starting from intact memory, replace one block's projected read with
its own isolated read and recompute downstream operations. Patching
both reproduced the target-only loss. The following are the four losses
by substitution, then the signed interaction and the two contributions
averaged over substitution orders.

| Arm | Neither | Only 1 | Only 2 | Both | Interaction | B1 | B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 3.6144 | 2.4229 | 3.0299 | 1.3300 | −0.5084 | 1.4457 | 0.8387 |
| M0 | 0.6465 | 0.2445 | 0.2788 | 0.0483 | +0.1715 | 0.3163 | 0.2820 |
| M0-d | 1.9551 | 1.0001 | 1.2639 | 0.2802 | −0.0287 | 0.9694 | 0.7055 |

| Arm | Benefit of 1 alone [95%] | Benefit of 2 alone [95%] | Interaction 95% interval |
| --- | ---: | ---: | ---: |
| D0 | 1.1915 [1.1288, 1.2552] | 0.5845 [0.5330, 0.6372] | [−0.5407, −0.4761] |
| M0 | 0.4021 [0.3703, 0.4349] | 0.3677 [0.3364, 0.4002] | [0.1525, 0.1910] |
| M0-d | 0.9550 [0.9015, 1.0099] | 0.6912 [0.6438, 0.7391] | [−0.0565, −0.0009] |

Interaction equals neither minus each single-patch loss plus both.
D0's negative interaction means the joint benefit exceeds the sum of
the two isolated benefits by 0.5084 nat. Block 1 helped in either order,
by 1.1915 alone and 1.6999 after block 2. No sign reversal triggers a
joint test first. Block 2 still contributed to D0's penalty. Its excess
over M0-d remains unresolved at the chosen threshold.

## All 17 decision contrasts

The table gives ordinary paired 95% intervals and the intervals used
for decisions. The latter use linear percentiles at 2.5/17 and
100 − 2.5/17 percent for approximately 95% family coverage. Each of
100,000 draws reused the same 1,000 sampled history indices across all
arms and effects (NumPy PCG64 seed 11, batches of 100).

A positive effect clears +0.10 nat at the adjusted lower endpoint, or
+3 percentage points for probe lift. Negative uses the mirrored upper
endpoint. An interval wholly inside that band is small. All other
effects remain unresolved. Benefits subtract the changed loss from
the native target-only loss. G, C and block differences subtract the
named matrix from D0.

| Effect | Mean | 95% interval | Adjusted interval | Decision |
| --- | ---: | ---: | ---: | --- |
| G vs M0 | 1.2817 | [1.2246, 1.3399] | [1.1949, 1.3715] | positive |
| G vs M0-d | 1.0497 | [0.9948, 1.1061] | [0.9664, 1.1368] | positive |
| C vs M0 | 1.6861 | [1.5940, 1.7783] | [1.5463, 1.8255] | positive |
| C vs M0-d | 0.6095 | [0.5001, 0.7177] | [0.4451, 0.7720] | positive |
| Undamp D0 | 0.4365 | [0.4072, 0.4665] | [0.3920, 0.4821] | positive |
| Undamp M0-d | 0.1532 | [0.1424, 0.1646] | [0.1371, 0.1709] | positive |
| Undamping benefit, D0 minus M0-d | 0.2832 | [0.2537, 0.3136] | [0.2384, 0.3289] | positive |
| Undamp D0, matched | −0.0211 | [−0.0361, −0.0062] | [−0.0438, 0.0017] | small |
| Uniform gate | 0.1293 | [0.1125, 0.1460] | [0.1038, 0.1548] | positive |
| Uniform gate, matched | 0.1276 | [0.1154, 0.1400] | [0.1092, 0.1467] | positive |
| B1 vs M0 | 1.1294 | [1.0584, 1.2009] | [1.0214, 1.2374] | positive |
| B1 vs M0-d | 0.4764 | [0.3900, 0.5622] | [0.3438, 0.6071] | positive |
| B2 vs M0 | 0.5567 | [0.4989, 0.6153] | [0.4688, 0.6460] | positive |
| B2 vs M0-d | 0.1332 | [0.0652, 0.2014] | [0.0292, 0.2368] | unresolved |
| D0 probe (pp) | 2.1 | [−1.0, 5.2] | [−2.7, 6.8] | unresolved |
| M0 probe (pp) | −8.2 | [−9.9, −6.5] | [−10.9, −5.7] | negative |
| M0-d probe (pp) | −9.6 | [−11.6, −7.7] | [−12.6, −6.8] | negative |

## Read geometry

D0's mean norm of the sum of the other projected reads was nearly twice
the mean target norm in both blocks. The corresponding pairs were
8.277 vs 4.349 in block 1 and 8.459 vs 4.395 in block 2. Mean cosines
were 0.0001 and 0.0119. A near-zero mean cosine does not exclude
interference after the nonlinear residual path.

The final margin is the target logit minus the largest competing logit.
For D0 the mean isolated margin falls across the lag bins. These are
descriptive groups of different histories and have no decision role.

| First lag | Histories | D0 isolated margin | D0 intact margin |
| --- | ---: | ---: | ---: |
| 128–159 | 447 | 1.479 | −1.109 |
| 160–191 | 245 | 1.274 | −1.327 |
| 192–223 | 176 | 0.931 | −1.532 |
| 224–255 | 132 | 0.865 | −1.492 |
| Overall | 1,000 | 1.251 | −1.287 |

The [D0](D0.json), [M0](M0.json) and [M0-d](M0-d.json) summaries contain
the complete overall and per-bin trace means, both blocks' margins,
baseline errors, probe fit label counts and digests. All cosines were
defined. Block 1 margins use the frozen final head diagnostically.
Only the final output determines loss.

## Evidence and limits

- **Interrupted attempt.** At `baac641` the first D0 batch stopped
  at offset zero when the collector combined CUDA and CPU tensors.
  No batch completed. The [fix](../../history.md) changed metric
  collection. The rerun began at zero in a fresh directory. It shared
  the first 32 case IDs, input receipts and environment with the stop.
  No partial results entered the analysis.
- **Completed attempt.** [Status](status.json) records revision
  `c48a5cb9c7f34b5c0abe56855bfaf1d8a405611b`, 29.87 seconds and
  654.39 MiB peak PyTorch allocation. The [GB10 environment](environment.json)
  used deterministic FP32 with TF32 and autocast off. All arms used
  batches of 32. The [input inventory](inputs.json) pins the original
  models, code, gain calibration and screen receipts.
- **Runner controls.** All three arms reproduced 1,000 intact predictions
  each and reported zero maximum absolute error on both saved losses.
  The runner checked masks, public age features, off-query reads,
  per-write reconstruction, tied matches, projection additivity,
  read reinsertion and norm controls under the frozen tolerances.
  Maximum observed loss differences for the M0 undamped and M0-d
  matched-undamped identities were 6.11 × 10⁻⁷ and 1.91 × 10⁻⁶ nat.
- **Independent audit.** All eight output hashes matched. We checked
  the original source inventory and configuration hashes, regenerated
  all 8,000 A1 and 7,816 training histories, verified the ordered subsets,
  disjoint public histories and fit label counts, and matched all six
  published baseline means. From the saved rows we checked the trace
  summaries, all 17,000 effects and the loss identities per history.
  Direct resampling reproduced all 17 decision intervals and 12 context
  intervals in the [statistics](statistics.json), including the adjusted
  endpoints for every decision effect.
- **Scope.** The audit used saved outputs. It relies on the runner for
  checkpoint execution, the original per-query comparisons and probe
  fitting. The [run instructions](../../ak-d0-diagnostic.md) describe
  the private files. The status includes hashes for the withheld case
  inventory and paired rows. No individual records or model weights
  are included here. Intervals condition on these checkpoints and fitted
  probes. They cannot account for earlier inspection of the means or
  training-seed variation. No other seed was pooled. A-T remains closed
  and the single-write screen's 41/42 repeat remains ineligible.
