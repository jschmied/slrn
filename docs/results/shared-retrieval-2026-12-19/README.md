# Shared A-K retrieval · 19 December 2026

**Both memory fits stopped at update 245.** S32 answered nine more
isolated distant queries correctly through the full network. Its
direct mean rank exceeded M0 by **2.0703125**, above the
[frozen limit](../../shared-retrieval.md) of 2. Direct rank sums
were 753 and 488 over 128 histories. The largest passing sum for
S32 was 744. The two direct hit floors (32 each) and full hit floor
(57 for S32) passed. This was a completed threshold stop. No 971 or
1,220 memory checkpoint or final screen followed.

## Reading the same byte two ways

Direct scores use each model’s vocabulary head on its summed reads,
including both copies of the shared read. A strict hit beats every
rival. Full scores include attention and the feed-forward branches.
Entries show S32 / M0. Each row uses the first query in each of 128
matched validation histories. N counts writes in the history. Some
near queries precede later writes.

| Cell | Direct hits | Full hits | Full correct in only this arm | Full NLL in nats |
| --- | ---: | ---: | ---: | ---: |
| near/1 | 50 / 65 | 121 / 116 | 6 / 1 | 1.948 / 2.214 |
| near/4 | 52 / 74 | 112 / 112 | 10 / 10 | 2.001 / 2.245 |
| near/16 | 45 / 64 | 108 / 108 | 7 / 7 | 2.225 / 2.534 |
| far/1 | 41 / 71 | 74 / 65 | 25 / 16 | 2.758 / 3.295 |
| far/4 | 34 / 59 | 75 / 61 | 28 / 14 | 2.957 / 3.461 |
| far/16 | 22 / 34 | 50 / 44 | 27 / 21 | 3.324 / 3.735 |

On far/1 the full S32 path recovered 43 direct misses and lost 10
direct hits. M0 recovered 22 and lost 28. Only 96 distinct target
bytes occurred. Repeated isolated bytes had identical direct ranks
within each arm. Counting each observed byte once gives 29 versus
53 direct hits and mean ranks 6.823 versus 3.948. That descriptive
reweighting leaves 160 bytes unobserved. The decision uses histories.

[All signal cells](signal.csv) include rank sums, gains and losses
from direct to full, and median per-history RMS ratios. The median
norm of the summed distractor component divided by the summed target
norm was 0.288 / 0.458 at far/4 and 0.664 / 0.960 at far/16. There
was no distractor at far/1. Reduced interference alone cannot explain
the isolated reversal. The [frozen causal diagnostic](../../shared-causal.md)
asks whether the recovered answers actually follow the stored byte.
The fits differ in address width, payload width and sharing. No causal
attribution or final competition result follows from these prefixes.

## Controls and cost

The archived v2 attention models passed on fresh seed 82 data without
additional fitting. N=16 validation accuracy reached 99.75% for T0 far
and 99.975% for T1 near. Both near screens and T0 far exceeded 99%.
The largest reported T1 far upper bound was 0.007 at A1 N=4 against
0.01390625. The 3,000 leakage replays reported zero maximum change.
[Control cells](controls.csv) include both validation and screening.
Blank entries denote inapplicable bounds or leakage checks. Raw control
rows and checkpoint binaries remain on the execution host.

The GB10 runs used initialization 61 and training stream 62. Both arms
saw 1,960 sequences and 11,515 training queries each. M0 reproduced
the archived v2 initial and final tensor hashes and 245 step records.
Last training losses were 2.886 and 3.232 for S32 and M0. The full
81,920 preflight charge plus 2,007,040 fit positions consumed 2,088,960
of 17,709,568 positions, leaving 15,620,608. No further fit is implied.

| Receipt | SHA-256 |
| --- | --- |
| Preflight | `87a93ec380c918190161cd2e68673f8d71093a287d2f1aa9075f734190b2e4cd` |
| Controls | `f9a54986d3065871025d1cf880ebcd9186c57b7fba371c294cd1a52cd40295fa` |
| Signal | `6ddbce3dcca1794cb6bd0f078732ba437da4cc4d6ebe532fd285f146ec077d54` |
