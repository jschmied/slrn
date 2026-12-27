# Exp 5 autonomous HALT: results (2026-12-27)

Protocol: [exp5-autonomous-halt.md](../../exp5-autonomous-halt.md), runner `63ce1bd` (antigravity-advisor), 96 sealed
3-seed CPU rows, verify max_abs_diff 0.0. Trained d1-2, tested d3-8, fork3, cycle8.

- On clean SO4x3 records every head (exact, scalar, mlp, cosine), even answer-only, stops correctly at d3-8 (0
  premature, 0 overshoot). Exp 1's 96 % early STOP came from the unlearned execution core, not the HALT head.
- Noisy HALT reads: scalar leaks the hidden state into its decision (gauss .15: .97 -> .59-.61); mlp (.995) and
  cosine (.996-.999) resist.
- Without latching, post-STOP rollout flips 98 % of answers (drift L2 1.15); an SO(4) latch cuts it to 0 %.
- A continuous product latch breaks shallow scalar heads (premature 50-65 %). **Use hard absorption at the first
  halt_logit >= 0.** The 12k-update Exp 2+3 checkpoints have >= 10-logit margins, so they are not in that regime.
