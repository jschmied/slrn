# X5 / I-035 Stage 1: T1_SO2 and T2_SU2 at C_mid, 2026-12-31

Registration: [docs/exp-ec7.md](../../exp-ec7.md). Runner `slrn/ec7_run.py` at `1326e94`, GB10 CUDA. T1_SO2 (run r3, 2026-12-30, 309 min;
r1 was stopped by a steering directive, r2 by the queue watchdog; neither is used) and T2_SU2 (2026-12-30 20:32 to 12-31 02:16, 343 min); both verified on CUDA
(`ec7_run verify`, rc 0). 8 deciding seeds (891701-891708), 10,000 updates, batch 128 per fit. Deciding fits use the validation-selected
architecture per arm and task (`val_selected` in each cont JSON; e.g. L-orth a3 for T1, a1 for T2; R a1 for T1, a3 for T2); the `a3`
benchmark set only the timing projection. Files:
`cont_C_mid_T1_SO2.json`, `cont_C_mid_T2_SU2.json`, `manifest-t1so2.json`, `manifest-t2su2.json`; `SHA256SUMS` covers both run roots
(checkpoints kept in the ledger).

| group | V1 (R vs D-best, R vs U; d16, d64) | competitor seeds passing seen-d4 (D / U) | V2 primary L-orth | L-orth absolute pass / paired win (of 8) | other L arms pass |
|---|---|---|---|---|---|
| T1_SO2 | INCONCLUSIVE_INELIGIBLE_COMPETITOR | 1 / 0 | INCONCLUSIVE | 4 / 3 | 0 |
| T2_SO3 | INCONCLUSIVE_INELIGIBLE_COMPETITOR | 0 / 0 | INCONCLUSIVE | 8 / 2 | 0 |
| T2_SU2 | INCONCLUSIVE_INELIGIBLE_COMPETITOR | 0 / 0 | INCONCLUSIVE | 8 / 0 | L-bil 1 |

SO3 and SU2 are scored separately and never pooled. No Holm-secondary L arm passed in any group.

## Reading

- V1 is inconclusive in every group because the competitors were ineligible: D-best and U did not reach seen-operation competence,
  so there is no eligible comparison for R. This is not a win for R.
- V2: L-orth passed the absolute gate on 4/8 (T1_SO2) and 8/8 (T2_SO3, T2_SU2) seeds but won the paired comparison on only 3/8, 2/8 and
  0/8, short of the registered >= 7/8 joint requirement. Inconclusive, not negative.
- V3 (persistent-bit compression, T3) is not part of Stage 1.
- Training saturation is unknown: the runner keeps only `final_train_loss`, not a loss trajectory. "Not learned under recipe R at
  budget B" is the strongest negative statement these runs support.
- Stage 1 provenance for I-035s: canonical JSON of runner commit and both verified manifest digests,
  sha256 `f7989b64d2be16124609a723f5e617d6b88f537ddfa524fe0e09b8c9e3537445`
  ([I-035s results](../ec7s-i035s-2026-12-31/README.md)).
