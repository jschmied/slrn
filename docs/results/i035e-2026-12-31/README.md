# I-035e: frozen T2 generator extraction and replacement, 2026-12-31

Registration: [docs/exp-i035e.md](../../exp-i035e.md). Runner `slrn/i035e.py` at `d9d9272`, GB10 CPU, a single draw of
panel 891830 at 15:22 under the exposure ledger (10 s). Inputs: the eight Stage 1 L-orth T2_SU2 a1 checkpoints
891701–891708 (d = 4), pinned through I-035o; V_val operations only, with calibration operations byte-disjoint from the
512 held operations and rollouts. Controls: reflected opposite-ideal recovery 1.4e-16, mixed-generator separation 4.7e-15
(the single-factor path fails it at 2.6, as designed). `study.json` is the full report; `SHA256SUMS` binds it. No
training, no timing, no X5 verdict change.

## Result: two-factor exp passes native parity; the 18-coefficient approximation improves validation accuracy but misses parity

All eight seeds. Top-3 energy and bracket closure are calibration measurements (2,048 operations); the other columns
are held operations (relative RMS unless marked):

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

- **Algebra (calibration).** Three principal SVD directions carry 0.999999 of the generator energy on every seed. In the
  basis of the fitted 18-coefficient generator G, the brackets close on that span to 3e-4 and the cyclic structure
  constants lie within 0.00135 of the su(2) values; the principal SVD basis reverses the cyclic sign on seven seeds and
  matches within 2.3e-7 after orientation alignment. On held operations the generator lies almost entirely in one of the
  two commuting su(2) factors of so(4) (anti-self-dual on four seeds, self-dual on four, a basis orientation choice), with
  0.08–0.12 % outside the recovered su(2); even the fitted G keeps 0.028–0.039 % of its norm in the smaller factor.
- **Quadratic identity.** A(v)² = −r²I holds to 0.18–0.26 % relative RMS, so the one-factor closed form cos(r) I + sinc(r) A
  differs from native matrix_exp by 0.16–0.23 %; a single quaternion factor is therefore a further approximation. The
  exact identity is exponentiating the given so(4) matrix through both commuting factors: it matches native to 3.2–3.6e-7.
- **Level 1, faithful reproduction: passes 8/8.** Keeping the operation MLP and exponentiating through both factors stays
  within the registered screen at d1, d16 and d64 in SU(2) and SO(3), with no new zeros (maximum held Frobenius error
  3.8e-6, worst rollout p95 native discrepancy 0.00043 deg).
- **Level 2, smaller operator: misses the registered screen 8/8 on native discrepancy.** An identified linear map with 18
  coefficients (against 646 MLP parameters) approximates the held generators to 2.0–2.4e-3 relative RMS. Its native
  discrepancy already exceeds the 0.1 deg bound at d1 (0.218–0.318 deg SU(2) on all eight) and reaches 1.89–3.33 deg SU(2)
  and 3.77–6.66 deg SO(3) at d64. Separately, on V_val its d64 truth p95 is 0.49–0.74 deg SU(2) against 2.04–3.38 for the
  native model (0.98–1.48 against 4.07–6.76 SO(3)), a 3.09–6.75x improvement, with no new zeros.
- **Level 3, known law through the learned interfaces (reference only):** 0.029–0.045 deg. This tests the encoder and
  decoder together; it does not separate their errors.

## What this changes

On V_val the T2 L-orth operation path is closely approximated by a linear map from the operation coordinates into
(almost entirely) one su(2) factor, followed by an exponential. Keeping the learned map, matrix_exp can be replaced by the
exact two-factor closed form without changing results. Replacing the learned map by its 18-coefficient linear
approximation removes 97 % of the operation-map parameters and, on V_val, lowers d64 truth error 3.09–6.75x, but it is an
approximation (level 2), not a faithful replacement, and it was fitted on calibration operations drawn from the same
validation family. Whether it generalizes beyond V_val needs a separate, reviewed test; the sealed test panels stay untouched. This
is extraction within SU(2) on a supplied family, not arbitrary law discovery, and the X5 verdict stays inconclusive.
It sets up the cost study (D): the candidate execution path is an 18-coefficient generator plus a closed-form or
quaternion product, measured against native matrix_exp end to end.
