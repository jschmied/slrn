# A-K retention at 32 writes

**Hold the trained half-subtraction candidate.** On fresh histories it
answered 186 more oldest-write queries correctly than b10 across the
three pairs. It lost 893 correct answers on the other writes and made
199 fewer strict switches. Keep b10 as the aggregate recall reference
and M0 as the oldest-write reference.

The [wide study](../ak-wide-2026-12-19/README.md) found an exploratory
weakness on chronological writes 1–8. [Part A](../../ak-frozen.md)
tested it with frozen models. [Part B](../../ak-retention.md) trained
one alternative on the same three streams. Both parts used A1 far/32
histories with eight queries at distances of 128–255 tokens for natural
recall. The constructed order test is separate.

In each delta block, the write adds `β k (vᵀ − λ kᵀ S)` to memory.
Full subtraction (b10) uses λ = 1. Half subtraction uses λ = 0.5. Both
start the learned write gate at 0.1. M0 uses additive writes. The
half-versus-b10 comparison changes the subtraction coefficient, while
the M0 comparison also differs in gating and calibration.

## Part B decision on seed 195

All three fits and the confirmation screen completed. Four of seven
prespecified requirements failed. In the gate table, differences subtract the
named reference from the trained half model. Higher accuracy and strict
switch rates are better, and lower negative log likelihood (NLL) is
better. Units are percentage points (pp) and nats. Brackets give paired
95% intervals.

| Required comparison | Effect [95% interval] | Gate | Result |
| --- | ---: | ---: | ---: |
| Oldest accuracy vs b10 | +1.658 [+1.379, +1.948] | Lower > 0 pp | Pass |
| Oldest NLL vs b10 | −0.0653 [−0.0680, −0.0627] | Upper < 0 nats | Pass |
| Oldest accuracy vs M0 | −0.428 [−0.814, −0.053] | Lower > −0.5 pp | **Fail** |
| Oldest NLL vs M0 | +0.0275 [+0.0225, +0.0325] | Upper < +0.02 nats | **Fail** |
| All-query accuracy vs b10 | −0.719 [−0.806, −0.632] | Lower > −0.5 pp | **Fail** |
| Strict switches vs b10 | −1.619 [−1.953, −1.294] | Lower > −1 pp | **Fail** |
| Both oldest effects favorable vs b10 | 3 of 3 pairs | At least 2 of 3 | Pass |

The oldest accuracy point estimate against M0 is within the 0.5 pp
margin, but its lower bound misses the requirement. The entire NLL
interval exceeds the allowed cost. Both aggregate losses against b10
exceed their allowed margins even at the favorable end of the interval.

### Where the answers changed

The same 4,096 histories supplied 32,768 original queries per fit.
Only 3,739 queries in 2,028 histories targeted the oldest eight writes.
The rates below average three fits. Net counts sum the three paired
differences against b10. Each edit contributes one strict switch opportunity.

| Writes or outcome | Per fit | M0 | b10 | Half | Half − b10 (pp) | Half − M0 (pp) | Net vs b10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 3,739 | 92.467% | 90.381% | 92.039% | +1.658 [+1.379, +1.948] | −0.428 [−0.814, −0.053] | +186 |
| 9–16 | 8,280 | 92.118% | 93.152% | 93.128% | −0.024 [−0.182, +0.138] | +1.010 [+0.776, +1.253] | −6 |
| 17–24 | 11,982 | 92.102% | 95.401% | 94.202% | −1.199 [−1.329, −1.069] | +2.100 [+1.892, +2.308] | −431 |
| 25–32 | 8,767 | 92.335% | 97.342% | 95.609% | −1.734 [−1.899, −1.575] | +3.274 [+3.032, +3.515] | −456 |
| All queries | 32,768 | 92.210% | 94.779% | 94.060% | −0.719 [−0.806, −0.632] | +1.850 [+1.722, +1.976] | −707 |
| Strict switches | 4,096 | 85.710% | 90.413% | 88.794% | −1.619 [−1.953, −1.294] | +3.084 [+2.612, +3.556] | −199 |

Half lies between M0 and b10 on all four **mean** quartile accuracies.
On writes 9–16 the comparison with b10 is unresolved. Initialization 27
even favors half by 0.302 pp [0.024, 0.575] in that exploratory slice.
Half lost to b10 in all pairs on writes 17–24 and 25–32. Those two groups
account for 887 of the 893 net losses outside writes 1–8.

| Writes | M0 NLL | b10 NLL | Half NLL | Half − b10 (nats) | Half − M0 (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 0.5242 | 0.6170 | 0.5517 | −0.0653 [−0.0680, −0.0627] | +0.0275 [+0.0225, +0.0325] |
| 9–16 | 0.5375 | 0.4959 | 0.4990 | +0.0030 [+0.0016, +0.0045] | −0.0386 [−0.0418, −0.0353] |
| 17–24 | 0.5282 | 0.3832 | 0.4373 | +0.0541 [+0.0528, +0.0554] | −0.0909 [−0.0937, −0.0881] |
| 25–32 | 0.5238 | 0.2862 | 0.3819 | +0.0958 [+0.0939, +0.0976] | −0.1419 [−0.1454, −0.1385] |
| All queries | 0.5289 | 0.4124 | 0.4511 | +0.0387 [+0.0377, +0.0398] | −0.0778 [−0.0796, −0.0760] |

## Part A with frozen weights

Part A measured b10 minus M0. The six original models saw 4,096 fresh seed-193 histories. Of 32,768
queries, 3,834 in 2,096 histories targeted writes 1–8. Accuracy fell
and NLL rose on these queries in all three pairs. The two primary
intervals confirmed the deficit despite better overall recall. A strict
switch requires both the original and the edited answer to win outright.

| Writes or outcome | Queries or edits per fit | b10 − M0 (pp) | b10 − M0 (nats) |
| --- | ---: | ---: | ---: |
| 1–8 | 3,834 | −1.904 [−2.342, −1.477] | +0.0981 [+0.0918, +0.1046] |
| 9–16 | 8,304 | +1.136 [+0.865, +1.398] | −0.0372 [−0.0412, −0.0331] |
| 17–24 | 11,883 | +3.265 [+3.038, +3.496] | −0.1450 [−0.1485, −0.1415] |
| 25–32 | 8,747 | +4.821 [+4.551, +5.090] | −0.2356 [−0.2401, −0.2310] |
| All queries | 32,768 | +2.536 [+2.392, +2.677] | −0.1134 [−0.1159, −0.1109] |
| Strict switches | 4,096 | +4.224 [+3.695, +4.753] | — |

### Frozen replay on the same 512 histories

Only the first 512 histories used both subtraction scales on identical
b10 weights. They contributed 475 oldest queries from 262 histories.
The table compares half subtraction with the unchanged b10 scores.
The prefix contained 4,096 queries and 512 assigned edits per fit.

| Outcome | Half − b10 (pp) | Half − b10 (nats) |
| --- | ---: | ---: |
| 1–8 | +1.684 [+1.014, +2.381] | −0.0667 [−0.0721, −0.0614] |
| 9–16 | −0.378 [−0.720, −0.062] | +0.0034 [+0.0010, +0.0058] |
| 17–24 | −1.158 [−1.486, −0.833] | +0.0547 [+0.0520, +0.0574] |
| 25–32 | −1.887 [−2.338, −1.447] | +0.0959 [+0.0914, +0.1006] |
| All queries | −0.822 [−1.034, −0.618] | +0.0384 [+0.0358, +0.0410] |
| Strict switches | −1.172 [−2.018, −0.326] | — |

On that matched prefix, M0, b10 and half scored 1,303, 1,277 and
1,301 oldest hits across the three pairs. Half closed 24 of 26 net hits.
Of the 55 M0 hits that b10 missed, half recovered 16. It also gained
nine answers both missed and lost one both had correct. A percentage
based on the net gap is unstable because 45 of 10,000 resamples had
a zero or reversed gap.

Oldest NLL was 0.5390, 0.6407 and 0.5740 nats respectively. Half closed
65.6% of the matched NLL gap. The exploratory half-minus-M0 residuals
were −0.140 pp [−1.417, +1.157] and +0.0350 nats [+0.0191, +0.0504].

The trained candidate also lost accuracy on newer writes. Comparing
the frozen and trained point estimates across different histories
cannot isolate how much training changed the trade-off. One trained
alternative cannot establish a monotone response to λ.

### Does preceding query context explain the loss?

Seed 194 produced 1,024 layouts, 32 per focal write rank, after 412
rejected draws. Each layout held writes, focal query, time and target
fixed. Seven companions came after the focal query, immediately before
it within 28 positions, or 63–69 positions earlier. The distant condition
lies outside the two blocks’ 62-position local path. All 6,144 distant
comparisons reproduced the first-query logits exactly. Both memory
matrix digests matched across all views.

Nearby minus first measures the response to local companions. The
interaction below subtracts M0’s response from b10’s.

| Initialization | Accuracy interaction (pp) | NLL interaction (nats) |
| --- | ---: | ---: |
| 25 | +0.195 [−0.879, +1.270] | −0.00078 [−0.00612, +0.00452] |
| 26 | −0.391 [−1.465, +0.684] | −0.01054 [−0.01438, −0.00681] |
| 27 | −0.098 [−1.172, +0.977] | +0.00125 [−0.00328, +0.00586] |
| Mean | −0.098 [−0.716, +0.521] | −0.00335 [−0.00591, −0.00079] |

The small NLL interaction favors b10. The accuracy interval spans zero.
Even with the focal query first, the 256 oldest-rank layouts gave a
b10-minus-M0 NLL difference of +0.1006 nats [+0.0778, +0.1238] and
accuracy of −1.302 pp [−2.734, +0.130]. Earlier queries are unnecessary
for that loss. This exploratory subset cannot rule out other context
effects on natural histories.

In a separate probe, both blocks stopped writing immediately after
the oldest queried target, keeping public inputs fixed. Across the
512 replay histories, the mean half-minus-b10 target margin was −0.134
with writes stopped and +0.085 with all writes. In the 262 histories
where that target was among writes 1–8, the difference rose from
−0.059 to +0.184. This supports a contribution from later writes.
The probe compares two settings on the same b10 weights and cannot
identify a unique cause of the trained b10 versus M0 gap.

## Paired estimates and controls

Initializations 25, 26 and 27 use training streams 125, 126 and 127.
Within each pair, the wide models share the initial backbone and paired
projections. Part B reuses the b10 initial weights, archived seed-11
gains and exact ordered training stream. It trains from initialization
for 977 updates per fit. All six earlier fits stay frozen during scoring.

All natural comparisons resample whole histories with replacement,
keeping every arm, query and edit together. Each draw uses the sum of
eligible hits or losses divided by the sum of eligible counts. Pair
effects receive equal weights. The 10,000 shared PCG64(3663) draws use
linear percentile intervals conditional on these three fits. The prefix
and the constructed layouts use their own resampling populations.
Secondary slices have nominal intervals with no multiplicity correction.

| Comparison, initialization | Oldest pp | Oldest nats | All pp | Strict pp |
| --- | ---: | ---: | ---: | ---: |
| A b10 − M0, 25 | −1.565 [−2.270, −0.845] | +0.0896 [+0.0789, +0.1003] | +2.768 [+2.530, +3.015] | +4.248 [+3.369, +5.151] |
| A b10 − M0, 26 | −1.617 [−2.396, −0.873] | +0.0972 [+0.0863, +0.1083] | +2.484 [+2.246, +2.716] | +4.614 [+3.735, +5.518] |
| A b10 − M0, 27 | −2.530 [−3.318, −1.742] | +0.1076 [+0.0965, +0.1189] | +2.356 [+2.109, +2.600] | +3.809 [+2.905, +4.712] |
| A replay − b10, 25 | +2.316 [+0.911, +3.863] | −0.0691 [−0.0778, −0.0604] | −0.708 [−1.099, −0.317] | −1.172 [−2.734, +0.195] |
| A replay − b10, 26 | +1.684 [+0.581, +3.067] | −0.0604 [−0.0689, −0.0522] | −0.586 [−0.952, −0.244] | −0.977 [−2.344, +0.391] |
| A replay − b10, 27 | +1.053 [+0.213, +2.049] | −0.0706 [−0.0795, −0.0622] | −1.172 [−1.562, −0.806] | −1.367 [−2.734, −0.195] |
| B half − b10, 25 | +1.524 [+1.088, +2.002] | −0.0646 [−0.0690, −0.0603] | −0.647 [−0.784, −0.507] | −1.831 [−2.441, −1.245] |
| B half − b10, 26 | +1.658 [+1.216, +2.126] | −0.0640 [−0.0684, −0.0597] | −0.833 [−0.980, −0.687] | −1.660 [−2.173, −1.123] |
| B half − b10, 27 | +1.792 [+1.271, +2.339] | −0.0674 [−0.0721, −0.0629] | −0.677 [−0.830, −0.525] | −1.367 [−1.953, −0.781] |
| B half − M0, 25 | −0.267 [−0.958, +0.426] | +0.0209 [+0.0120, +0.0298] | +2.081 [+1.871, +2.298] | +3.638 [+2.808, +4.468] |
| B half − M0, 26 | −0.963 [−1.627, −0.327] | +0.0281 [+0.0194, +0.0367] | +1.617 [+1.401, +1.834] | +2.222 [+1.465, +2.979] |
| B half − M0, 27 | −0.053 [−0.698, +0.583] | +0.0335 [+0.0248, +0.0421] | +1.852 [+1.639, +2.072] | +3.394 [+2.588, +4.224] |

Edit assignments balance the eight query slots using PCG64(3664)
in A and PCG64(3665) in B. Each model sees the same replacement byte
within a history. A strict switch requires unique first place for the
original and replacement targets on their respective inputs. Every
recorded memory-off comparison had zero logit change.

<details>
<summary>Per-slot NLL effects and edit counts</summary>

NLL differences below are in nats on the unedited queries. Each cell
uses the equal-pair mean.

| Query slot | A b10 − M0 | A replay − b10 | B half − b10 | B half − M0 |
| --- | ---: | ---: | ---: | ---: |
| 1 | −0.0248 [−0.0315, −0.0183] | −0.0094 [−0.0155, −0.0033] | −0.0044 [−0.0070, −0.0017] | −0.0370 [−0.0420, −0.0321] |
| 2 | −0.0516 [−0.0584, −0.0450] | +0.0090 [+0.0032, +0.0148] | +0.0095 [+0.0069, +0.0120] | −0.0477 [−0.0529, −0.0425] |
| 3 | −0.0703 [−0.0768, −0.0637] | +0.0232 [+0.0175, +0.0291] | +0.0231 [+0.0203, +0.0258] | −0.0604 [−0.0655, −0.0555] |
| 4 | −0.1028 [−0.1097, −0.0960] | +0.0376 [+0.0312, +0.0439] | +0.0333 [+0.0307, +0.0360] | −0.0662 [−0.0711, −0.0613] |
| 5 | −0.1228 [−0.1295, −0.1164] | +0.0427 [+0.0361, +0.0492] | +0.0465 [+0.0440, +0.0492] | −0.0844 [−0.0893, −0.0794] |
| 6 | −0.1551 [−0.1620, −0.1483] | +0.0594 [+0.0529, +0.0662] | +0.0556 [+0.0528, +0.0583] | −0.0956 [−0.1007, −0.0904] |
| 7 | −0.1728 [−0.1794, −0.1661] | +0.0665 [+0.0597, +0.0737] | +0.0668 [+0.0642, +0.0695] | −0.1096 [−0.1148, −0.1045] |
| 8 | −0.2070 [−0.2138, −0.2003] | +0.0782 [+0.0719, +0.0848] | +0.0793 [+0.0767, +0.0820] | −0.1216 [−0.1268, −0.1166] |

Counts sum the three fits. Each slot shows strict original hits /
strict replacement hits / joint switches. Full screens have 1,536
opportunities per slot across the three fits. The first 512 histories
have the slot counts shown in the prefix row.

| Study and model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A M0 | 1416/1422/1328 | 1416/1413/1309 | 1411/1434/1329 | 1433/1422/1333 | 1424/1413/1320 | 1419/1407/1311 | 1410/1413/1308 | 1424/1408/1317 |
| A Delta-b10 | 1414/1416/1321 | 1426/1433/1344 | 1449/1454/1380 | 1447/1453/1373 | 1457/1457/1392 | 1471/1456/1407 | 1469/1484/1425 | 1486/1476/1432 |
| Prefix opportunities | 162 | 213 | 180 | 186 | 222 | 186 | 222 | 165 |
| Prefix Delta-b10 | 142/147/131 | 192/197/183 | 170/166/158 | 171/179/165 | 212/207/197 | 178/173/168 | 215/215/209 | 160/156/152 |
| Replay half | 142/149/132 | 191/198/183 | 170/168/159 | 170/180/164 | 212/207/197 | 174/170/161 | 213/209/202 | 158/152/147 |
| B M0 | 1412/1400/1297 | 1411/1402/1296 | 1411/1416/1318 | 1427/1433/1337 | 1412/1416/1313 | 1433/1412/1330 | 1424/1426/1334 | 1410/1418/1307 |
| B Delta-b10 | 1412/1415/1309 | 1438/1419/1343 | 1447/1453/1380 | 1452/1459/1389 | 1449/1467/1394 | 1485/1472/1428 | 1473/1478/1423 | 1483/1489/1444 |
| B Delta-half | 1418/1421/1325 | 1424/1419/1328 | 1440/1442/1366 | 1446/1444/1370 | 1431/1447/1360 | 1455/1446/1378 | 1454/1463/1390 | 1455/1463/1394 |

</details>

## Evidence and budget

The GB10 scheduler reported zero exit codes throughout. Part A took
4.11 s for preflight and 104.63 s for the frozen screen. Part B took
5.03 s for preflight, 160.89 s for fitting and 121.13 s for confirmation.
No interruption appears in the supplied logs. B preflight and fit
reported the Triton 3.9 default of enabled FP fusion. All four before
and after inventories of the original 34 wide files matched.

The independent audit verified the stage chains, regenerated natural
events and edits, and reconstructed the paired results. In A, strict
Mac order replay failed exact JSON equality on five NLL values, with
maximum absolute difference 1.74 × 10⁻¹⁸ nats. The control logits,
digests and mean effects agreed. Both natural reports reproduced
exactly. All 2,931 recorded B steps matched their update schedule and
query totals. The supplied data support a score audit. The checkpoint
weights, optimizer state and full natural logits were unavailable
for independent inference.

A used zero training positions. B reserved 61,440 for disposable
probes and used 12,005,376 for the three fits. The confirmation screen
used zero. The 301,184 carried forward plus 12,000,000 added leave
**234,368 training positions** after reservations.

| Evidence | Git commit or SHA-256 |
| --- | ---: |
| A runner commit | `07affcd1854f381986ed6e5825947dc86ecc4fd5` |
| A plan | `517fddceabf92e4ad8fd82a38d39456273e502a0f098bc5841816e9503b395b7` |
| A preflight/report.json | `e7547c2282812e5e25059706d1ba6eb9893177d0938bc49fa7c6100506aebe7c` |
| A screen/report.json | `3fe73b12b762cf60495d7d5be28783859e489fcbd215f348e83953d31918d185` |
| A screen/natural.jsonl | `ced29205e6abd20d244f4792462ca83b78e8b1f0f0aa013357da521658652c89` |
| A screen/order.jsonl | `2e33913fd44e53e3d6a9ba41aba31ca4b8554baa3d49daf5d08eb7c252b6d0b6` |
| B runner commit | `bca19460a0391a944eeface6f30dcec930ff2531` |
| B plan | `bc028fc6f6998d4a06196219f720b6af200d201598a3e9448855e7172084d9d1` |
| B preflight/report.json | `27faac2649738f38d1126df4bd13c08e7e5d45215301979e84d7b319210971c4` |
| B fit/report.json | `c8906079bc40305c57a821472ffc19ec69e91c88e3a585c5b4af0f18672d1606` |
| B screen/report.json | `df6a335de9a5924d3549cefca6dfd83f3a367f62d9f53c163f5f87c0d3b6ad95` |
| B screen/natural.jsonl | `0b5a8765098e80e2458f68810f54509afa51668dee6c1eb2a664e6760438aba0` |
