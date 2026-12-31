# I-034j · Fixed spacing improves binding but loses relevant evidence

**Measured on train families. HOLD X4-R.** With the same padding rule, the two
offq fits improved by 24.5 and 31.75 of 32 W3 pairs. The first reached 27,
one pair short of the required 28. Independently, all four fits lost at least
one success on `d2_hop1` and both offq fits lost successes on changed queries.
Every guard row moved. Every failed guard lost a compact success.

[Locked design](../../plan/x4r-formatter.md) · [runner](../../../slrn/i034j.py) ·
[formal report](study.json) · [checksum](SHA256SUMS) · [R-030](../../research/ideas/r-030.md)

## Binding on the untouched query

W3 contains three off-query words. W0 replaces them with equivalent direct
records. Within each format the formatter spreads the same 13 records over
20 slots in their original order. A pair scores only when both sides are exact
for that order. Abstentions fail. Average the four common orders per pair and
sum over 32 pairs. Each bracket gives a 95% whole-pair bootstrap interval.

| Frozen fit | Format | Compact /32 | Spaced /32 | Spaced − compact /32 |
|---|---|---:|---:|---:|
| 891815-base | W3 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 891815-base | W0 | 31.75 [31.25, 32] | 31.75 [31.25, 32] | 0 [0, 0] |
| 891815-offq | W3 | 2.5 [0, 5.5] | 27 [23.25, 30] | 24.5 [20, 28.25] |
| 891815-offq | W0 | 26.25 [22, 30] | 31 [29.25, 32] | 4.75 [1.5, 8.5] |
| 891816-base | W3 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 891816-base | W0 | 32 [32, 32] | 31.75 [31.25, 32] | −0.25 [−0.75, 0] |
| 891816-offq | W3 | 0 [0, 0] | 31.75 [31.25, 32] | 31.75 [31.25, 32] |
| 891816-offq | W0 | 0 [0, 0] | 32 [32, 32] | 32 [32, 32] |

Both offq fits clear the W3 gain rule (≥4 with a strictly positive lower
bound) and the W0 rule (no net decline). Only 891816-offq also clears the
absolute W3 threshold. The two base fits are descriptive for binding.
Their W3 scores stay at zero. The guard veto applies to all four fits.

The paired differences use the registered 2,000 shared draws of 32 whole
pairs with replacement, NumPy `default_rng([891843, 911])`, percentiles 2.5
and 97.5. The compact and spaced intervals are descriptive recounts using
the same indices. All intervals are conditional on these fits and panel.

## Where the guards failed

Each fit saw the same 128 one-hop queries with 14 records and 128 changed
queries with 13 records. All 128 rows in each set moved and each set had
at least one compact success to protect. Exact uses all nine outputs including
abstention. Forced choice ranks the eight answers alone. The table shows
compact → spaced counts. The last column counts distinct rows losing either
success, so a row losing both counts once.

| Fit | Guard | Exact /128 | Forced /128 | Rows lost |
|---|---|---:|---:|---:|
| 891815-base | d2_hop1 | 128 → 127 (1 lost, 0 gained) | 128 → 128 (0 lost, 0 gained) | 1 |
| 891815-base | Changed | 128 → 128 (0 lost, 0 gained) | 128 → 128 (0 lost, 0 gained) | 0 |
| 891815-offq | d2_hop1 | 127 → 64 (64 lost, 1 gained) | 128 → 77 (51 lost, 0 gained) | 64 |
| 891815-offq | Changed | 128 → 70 (58 lost, 0 gained) | 128 → 76 (52 lost, 0 gained) | 58 |
| 891816-base | d2_hop1 | 0 → 0 (0 lost, 0 gained) | 42 → 43 (1 lost, 2 gained) | 1 |
| 891816-base | Changed | 3 → 3 (0 lost, 0 gained) | 46 → 49 (0 lost, 3 gained) | 0 |
| 891816-offq | d2_hop1 | 127 → 7 (120 lost, 0 gained) | 127 → 12 (115 lost, 0 gained) | 120 |
| 891816-offq | Changed | 124 → 12 (112 lost, 0 gained) | 126 → 18 (108 lost, 0 gained) | 114 |

On 891815-base, one-hop row 29 became an abstention with the correct forced
choice. On 891816-base, no compact one-hop row was exact. Forced accuracy rose
from 42 to 43, yet two new successes masked the loss of row 105. Either loss
alone vetoes the formatter. On 891816-offq, changed-query rows 50 and 127
lost only forced correctness, bringing the union to 114 despite 112 exact losses.

### Lost row indices

Indices are zero-based in each guard array. Ranges include both ends. Changed
queries for pair `p` occupy rows `4p` through `4p+3` in order A0, A1, B0, B1.
The columns are disjoint. Both base fits retained all changed-query successes.

| Fit | Guard | Exact only | Forced only | Both |
|---|---|---|---|---|
| 891815-base | d2_hop1 | 29 | — | — |
| 891815-offq | d2_hop1 | 0, 13, 28, 36, 39, 43, 51, 57, 89, 100, 105, 109, 114 | — | 1–3, 7, 9–10, 15, 18–19, 23, 27, 29–30, 32–34, 38, 40–42, 44, 46–49, 52–53, 58, 60, 64–65, 69, 72–73, 79–80, 85–86, 95–96, 98, 104, 110–112, 118, 121, 123, 125–127 |
| 891815-offq | Changed | 11, 48, 61, 76, 85, 92 | — | 0, 2, 4–5, 7, 9–10, 12, 17, 19, 21, 23–24, 31–32, 36, 38, 41–42, 46, 52, 57–59, 63–67, 69–70, 73, 80–83, 88, 93, 95, 100, 102, 106, 110, 112–114, 118, 120, 123, 125–127 |
| 891816-base | d2_hop1 | — | 105 | — |
| 891816-offq | d2_hop1 | 4, 16, 34, 43, 113 | — | 1–3, 5–11, 13–15, 17–33, 35–38, 40–42, 44–55, 57–63, 65–66, 68–101, 103–110, 112, 114–127 |
| 891816-offq | Changed | 42, 55, 61–62, 104, 115 | 50, 127 | 0–2, 5–19, 21–25, 27–37, 39–41, 43–49, 51, 53–54, 56–60, 63–80, 82–89, 91, 93, 95–98, 100–103, 106–108, 110, 112–114, 116–126 |

Exact-only losses imply abstention while the correct answer still ranks first
among the eight choices. For losses of both, the saved correctness flags alone
cannot tell an abstention from a wrong commitment. The report gives aggregate
wrong commitments, abstentions and per-row correctness under `cells`.

## Scope and provenance

The operator reported a successful pinned smoke followed by one formal CPU
run on GB10 (31 s, 1.0 GB, merge `ff7fd82`). The archived source digest matches
`ecee3c2`. Panel 891843 used the four frozen [I-034d](../i034d-2026-12-31/README.md)
100k fits. The report contains 2,014 distinct fingerprints. Only the unused
`line_only` variants for pairs 9 and 12 were excluded for historical collisions.
All primary pairs and guards remained. Maximum float64 replay discrepancy was
1.23e−13 and FP32 discrepancy was 1.65e−4 (upper bounds). FP32 exact and forced
decisions matched the native replay. Recounting the archived flags reproduces
all 12 gates and the bootstrap index digest without drawing another panel.

**Recommendation.** Close this fixed formatter and pause X4-R. Keep I-034b
on hold and B2 unselected. [I-034i](../i034i-2026-12-31/README.md) found
different transfer routes across fits. Here, even the fit that reached
31.75/32 lost 120 exact one-hop successes. There is no remaining layout or
route search to pursue under this question. The broader R-030 question of
learning when evidence is relevant remains unresolved. Reopen only for a
distinct capability question. This panel says nothing about held-out families.
