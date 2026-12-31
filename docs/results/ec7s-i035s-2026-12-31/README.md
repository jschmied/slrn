# I-035s: X5 equal-capacity four-way screen (128 persistent bits, T2_SU2, V_val), 2026-12-31

Registration: [docs/exp-ec7s.md](../../exp-ec7s.md). Runner `slrn/ec7s_run.py` at `a66caed`, GB10 CUDA, 03:55-04:09 (run 14 min incl.
internal verify; separate `verify` rc 0). Seeds 891775/891776, 10,000 updates, batch 128 (1.28M example presentations), lr 1e-3, V_val only.
Before the run: `calibrate-cpu` ok (`calibrate-cpu.json`); `project --device cuda` 11.43 min projected for the 8 fits
(`project-cuda.json`), read before the run was released. Stage 1 provenance: `stage1-provenance.json` (sha256 `f7989b64...`, runner
`1326e94`, T1/T2 manifest digests as in [Stage 1](../ec7-x5-stage1-2026-12-31/README.md)) and `stage1-rationale.txt`; both are recorded in
`manifest.json`. Per-cell JSONs and the manifest are committed; checkpoints are in the ledger (`SHA256SUMS`).

Thresholds: composition p95 <= 10 deg on every V2 subset and k, seen-d4 competence <= 25 deg, separation >= 5 deg on both seeds.
No non-finite values; zero-vector rate 0.0 in every cell.

| view | arm | composition both seeds | seen-d4 p95 (75/76) | max V2 p95 (75/76) | k16 law consistency p95 | k16 truth p95 | d64 unseen p95 |
|---|---|---|---|---|---|---|---|
| SU2 (primary) | D-best_s128 | OPTIMIZATION_LIMITED_UNRESOLVED | 136.4/136.4 | 146.3/146.6 | 128.6/129.6 | 145.7/139.7 | 142.4/144.2 |
| SU2 (primary) | L-bil-n_a1 | fail | 3.3/3.6 | 15.7/15.1 | 4.1/4.7 | 9.4/10.7 | 17.8/20.4 |
| SU2 (primary) | R_a1 | pass | 0.6/0.6 | 2.6/2.5 | 1.4/1.2 | 2.4/2.5 | 4.4/4.7 |
| SU2 (primary) | U_a1 | OPTIMIZATION_LIMITED_UNRESOLVED | 143.8/140.2 | 162.8/156.1 | 0.2/0.7 | 143.7/143.1 | 142.2/142.6 |
| SO3 | D-best_s128 | OPTIMIZATION_LIMITED_UNRESOLVED | 175.4/175.5 | 176.8/177.5 | 169.5/170.0 | 174.7/175.7 | 175.6/176.8 |
| SO3 | L-bil-n_a1 | fail | 6.6/7.2 | 31.4/30.2 | 8.2/9.4 | 18.7/21.4 | 35.5/40.8 |
| SO3 | R_a1 | pass | 1.3/1.1 | 5.2/5.1 | 2.9/2.4 | 4.7/5.0 | 8.9/9.3 |
| SO3 | U_a1 | OPTIMIZATION_LIMITED_UNRESOLVED | 174.7/175.3 | 177.2/177.0 | 0.4/1.3 | 174.8/175.1 | 175.3/176.3 |

| view | pair | status A / B | verdict |
|---|---|---|---|
| SU2 | L-bil-n_a1 vs D-best_s128 | COMPOSITION_FAIL / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SU2 | L-bil-n_a1 vs U_a1 | COMPOSITION_FAIL / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SU2 | R_a1 vs D-best_s128 | COMPOSITION_PASS / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SU2 | R_a1 vs L-bil-n_a1 | COMPOSITION_PASS / COMPOSITION_FAIL | UNRESOLVED |
| SU2 | R_a1 vs U_a1 | COMPOSITION_PASS / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SU2 | U_a1 vs D-best_s128 | OPTIMIZATION_LIMITED_UNRESOLVED / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SO3 | L-bil-n_a1 vs D-best_s128 | COMPOSITION_FAIL / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SO3 | L-bil-n_a1 vs U_a1 | COMPOSITION_FAIL / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SO3 | R_a1 vs D-best_s128 | COMPOSITION_PASS / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SO3 | R_a1 vs L-bil-n_a1 | COMPOSITION_PASS / COMPOSITION_FAIL | R_a1_SEPARATES_OVER_L-bil-n_a1 |
| SO3 | R_a1 vs U_a1 | COMPOSITION_PASS / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |
| SO3 | U_a1 vs D-best_s128 | OPTIMIZATION_LIMITED_UNRESOLVED / OPTIMIZATION_LIMITED_UNRESOLVED | UNRESOLVED |

## Reading

Screening evidence only: no I-035 verdict, no causal claim, no automatic escalation.
- R_a1 clears composition on both views. On SU2 (primary) it misses the 5 deg separation margin over L-bil-n_a1 (consistency margin
  2.7 / 3.5 deg): unresolved. On SO3, a separate view of the same predictions with roughly doubled small angles at the same 5 deg cutoff,
  R_a1 separates over L-bil-n_a1 on both seeds.
- L-bil-n_a1 is seen-op competent but fails composition (max V2 p95 15.7/15.1 on SU2).
- U_a1 and D-best_s128 miss seen-d4 competence (p95 > 25 deg), so their arm status is OPTIMIZATION_LIMITED_UNRESOLVED (not a
  composition fail) and every pair verdict involving them is UNRESOLVED. L-bil-n_a1, by contrast, is competent and has arm status
  COMPOSITION_FAIL. U shows close agreement after a
  shared suffix (k16 consistency 0.2-1.3 deg) despite large truth error (143-175 deg); hidden-state collapse is a hypothesis, not shown.
- D-best_s128 (saved diagnostics, no new compute): 121-126 of 128 bits active, 1,908-2,018 unique codes of 2,048 at every depth,
  collisions 30-140; decode(encode(q0)) at d=0 is poor (SU2 median 57.0 / 53.8 deg). Training supervises depths 1-4 with no d=0
  reconstruction loss, so this alone does not localize the trained-task failure or show information loss. The error persists on a
  fresh one-step prediction: SU2 p95, seeds 75/76, d0 reconstruction 102.4 / 106.7 deg, seen-op d1 81.8 / 85.1 deg, d64 oracle-prefix
  restart 103.3 / 100.9 deg. Mechanism and budget stay open.
- Final train loss: R 2.8e-5 / 2.2e-5, L-bil-n 1.0e-3 / 1.2e-3, U 1.63 / 1.56, D-best 1.29 / 1.36.
