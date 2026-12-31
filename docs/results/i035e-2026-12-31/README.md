# I-035e: frozen T2 generator extraction and replacement, 2026-12-31

Registration: [docs/exp-i035e.md](../../exp-i035e.md). Runner `slrn/i035e.py` at `d9d9272`, GB10 CPU, a single draw of
panel 891830 at 15:22 under the exposure ledger (10 s). Inputs: the eight Stage 1 L-orth T2_SU2 a1 checkpoints
891701–891708 (d = 4), pinned through I-035o; V_val operations only, with calibration operations byte-disjoint from the
512 held operations and rollouts. Controls: reflected opposite-ideal recovery 1.4e-16, mixed-generator separation 4.7e-15
(the single-factor path fails it at 2.6, as designed). `study.json` is the full report; `SHA256SUMS` binds it. No
training, no timing, no X5 verdict change.

## Result: the learned generator is an 18-coefficient su(2) map, exact in closed form

All eight seeds, held operations (relative RMS unless marked):

| seed | top-3 energy | bracket closure | factor share | outside su(2) | A² = −r²I | two-factor exp | one-factor exp | 18-scalar map | d64 SU(2) p95 native / 18-scalar / law (deg) |
|---|---|---|---|---|---|---|---|---|---|
| 891701 | 0.999999 | 3.9e-4 | ASD 0.999999 | 1.2e-3 | 2.6e-3 | 3.6e-7 | 2.3e-3 | 2.4e-3 | 2.48 / 0.73 / 0.034 |
| 891702 | 0.999999 | 3.6e-4 | ASD 0.999999 | 8.9e-4 | 1.9e-3 | 3.5e-7 | 1.8e-3 | 2.0e-3 | 2.59 / 0.60 / 0.036 |
| 891703 | 0.999999 | 3.3e-4 | SD 0.999999 | 9.5e-4 | 2.1e-3 | 3.5e-7 | 1.9e-3 | 2.3e-3 | 2.37 / 0.53 / 0.029 |
| 891704 | 0.999999 | 3.1e-4 | SD 0.999999 | 1.0e-3 | 2.2e-3 | 3.6e-7 | 2.0e-3 | 2.4e-3 | 3.30 / 0.49 / 0.036 |
| 891705 | 0.999999 | 3.1e-4 | ASD 0.999999 | 1.0e-3 | 2.4e-3 | 3.6e-7 | 2.1e-3 | 2.3e-3 | 3.00 / 0.67 / 0.036 |
| 891706 | 0.999999 | 3.1e-4 | ASD 0.999999 | 8.1e-4 | 1.8e-3 | 3.6e-7 | 1.6e-3 | 2.0e-3 | 2.30 / 0.74 / 0.045 |
| 891707 | 0.999999 | 3.4e-4 | SD 0.999999 | 1.1e-3 | 2.3e-3 | 3.2e-7 | 2.1e-3 | 2.2e-3 | 2.04 / 0.66 / 0.036 |
| 891708 | 0.999999 | 2.8e-4 | SD 0.999999 | 1.0e-3 | 2.2e-3 | 3.5e-7 | 2.0e-3 | 2.4e-3 | 3.38 / 0.62 / 0.035 |

- **Algebra.** Three principal generator directions carry 0.999999 of the energy on every seed; their brackets close on
  their own span to 3e-4 with structure constants within 1.3e-3 of the su(2) values. The generator lies almost entirely in
  one of the two commuting su(2) factors of so(4) (anti-self-dual on four seeds, self-dual on four, a basis orientation
  choice), with 0.08–0.12 % outside the recovered su(2).
- **Quadratic identity.** A(v)² = −r²I holds to 0.18–0.26 % relative RMS, so the closed form cos(r) I + sinc(r) A matches
  native matrix_exp to 0.16–0.23 %. The exact two-factor exponential (closed form on each commuting factor) matches native
  to 3.2–3.6e-7.
- **Level 1, faithful reproduction: passes 8/8.** Keeping the operation MLP and replacing matrix_exp by the two-factor
  closed form stays within the registered screen at d1, d16 and d64 in SU(2) and SO(3), with no new zeros.
- **Level 2, smaller operator: fails the registered screen 8/8, by being more accurate.** An identified linear map with
  18 coefficients (against 646 MLP parameters) reproduces the held generators to 2.0–2.4e-3 relative RMS. Its d64 SU(2)
  truth p95 is 0.49–0.74 deg against 2.04–3.38 deg for the native model (SO(3) 0.98–1.48 against 4.07–6.76), with no new
  zeros. The registered screen also requires a native discrepancy of at most 0.1 deg; the map differs from native by
  1.9–3.3 deg, so it is not a faithful reproduction, and the screen records a miss.
- **Level 3, known law through the learned interfaces (reference only):** 0.029–0.045 deg. The learned encoder and decoder
  are near exact; most of the remaining native error sits in the operation MLP's generator.

## What this changes

The T2 L-orth core's operation path reduces, on V_val, to a linear map from the operation coordinates into one su(2)
factor followed by a closed-form exponential. Keeping the learned map, the exponential can be replaced exactly. Replacing
the learned map by its 18-coefficient linear extraction removes 97 % of the operation-map parameters and cuts d64 truth error
by a factor of 3 to 7. Because it changes outputs by about 2–3 deg, this is an approximation step (level 2) that happens to
correct the MLP, not a faithful replacement, and it was fitted on calibration operations drawn from the same validation
family. Whether it generalizes beyond V_val needs a separate, reviewed test; the sealed test panels stay untouched. This
is extraction within SU(2) on a supplied family, not arbitrary law discovery, and the X5 verdict stays inconclusive.
It sets up the cost study (D): the candidate execution path is an 18-coefficient generator plus a closed-form or
quaternion product, measured against native matrix_exp end to end.
