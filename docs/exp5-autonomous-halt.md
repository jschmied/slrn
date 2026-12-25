# Exp 5 · Autonomous HALT Heads & Post-STOP Stability

Standalone CPU study and drop-in HALT module on `main` (`f56d0de`), matching
the exact Exp 2+3 plug-in contract (`#5855`, `#5861`):
- `halt_head(halt_read: Tensor[B, 1], h_new: Tensor[B, 12]) -> Tensor[B]`
- `halt_diagnostics(raw_h[B, T, 12], raw_logits[B, T, C], raw_halt_logits[B, T], lengths[B], answer[B])`

## Questions Tested (`#5860`)

1. **Bit reading vs state shortcut & depth invariance:** Trained strictly on
   `d1–2` without true length, do `scalar`, `mlp`, and `cosine` HALT heads key
   cleanly on `halt_read` (transferring to `d3–8`, `fork3`, and `cycle8` with
   identical calibration across all 8 `D4` orbit states), both under uniform
   `d1–2` training and under an adversarial `d1–2` state-parity confound
   (`skew_train=True`)? And how does answer-only `e1_ponder_only` compare to
   calibrated `halt_bce`?
2. **Noisy & M8b-read HALT bits:** Behavior across `clean_slot`, streaming M8b
   (`e1_familiar/novel`, `corr_09`, and `eps=0.05` pointer bleed), current E1
   `additive_k16` bank, and Gaussian noise (`sigma=0.15, 0.30`).
3. **Post-STOP unmasked drift:** Comparing standard unmasked continuation
   against `stop_id_reg` (post-STOP state L2 + logit KL regularisation) and
   `so4_latch` (smooth absorbing transition retracted onto `S^{11}`).
