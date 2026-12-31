# I-035t · Fixed-budget competence screen for U_a1 and D-best_s128

**Development screen, V_val only.** Owner authorization 2026-12-31 (GB10 ledger GO.md); scope cleared #6827, #6829. Atlas:
R-005, I-035, I-035s, I-035s-d. V_test, every I-035 / I-035s seed, the retired 891771/72 and the I-035s-d / I-035s-L seeds
(891787, 891788, 891811) stay unused. No I-035 or I-035s status, verdict or pair separation changes; historical R / L-bil-n
results are context only.

## Motivation

[Measured, I-035s] At 10,000 updates, lr 1e-3, U_a1 and D-best_s128 missed seen-d4 competence (SU(2) p95 143.75 / 140.23 deg
U, 136.38 / 136.37 deg D; SO(3) 174.72-175.52 deg; train loss 1.3-1.6), so both arms were OPTIMIZATION_LIMITED_UNRESOLVED and
every pair involving them UNRESOLVED. [Measured, I-035 Stage 1] Both learning rates {1e-3, 3e-3} were searched; the selected
C_mid T2_SU2 configurations (3e-3 U/a3 and the 24-bit D/a1) were seen-d4 eligible on 0/8 seeds each. Those are different
specs from the ones screened here. [Measured, I-035s-d] Both fail before any transition step
(k = 0 reconstruction p95 U 48/137 deg, D-best 108/139 deg) and on a fresh one-step restart (about 100 deg); training
supervises depths 1-4 only (`ec7_run._sample_train_batch_t2`), with no d = 0 term. New axes here: 40k updates, lr 3e-4, and a
d = 0 reconstruction loss.

## Grid (every cell on both seeds, no early stop, all reported)

Arms U_a1 and D-best_s128 at their registered I-035s specs (128 persistent bits; D-best inside the packed 16-byte wrapper at
evaluation) x updates {10,000, 40,000} x lr {3e-4, 1e-3, 3e-3} x aux {none, d0} = 24 settings, 48 fits, 1.2M updates.

- Training otherwise as I-035s (`ec7_run.train_ec7_arm` recipe): AdamW (0.9, 0.999, eps 1e-8, weight decay 1e-4), clip 1,
  batch 128 (32 trajectories per depth 1-4, Haar q0), chordal loss, linear warmup 200 then cosine to 0.05 x lr. The 10k and
  40k cells are independent runs with their own schedules (a 40k cell is never read at 10k).
- Within a seed every cell of both arms sees the same batch at the same step index (step stream
  `default_rng(seed * 100003 + step * 997 + task_salt)` as in I-035s); every cell of one architecture shares its initialisation
  (`build_ec7_model(arm, task, spec, seed=seed)`). Training uses the differentiable STE D-best; evaluation and replay use the
  packed 16-byte wrapper.
- **d0**: aux = 0.25 x `_chordal_loss(decode(encode(q0)), q0)` (the registered chordal loss including its norm penalty, mean
  over the batch) on all 128 q0 of the step's batch, the same starts the depth terms use and the same starts for U and D. It
  is checked finite and added to the step loss before backward, clip and step; main and aux losses are logged separately. The
  aux-none cells are the matched controls. The training function is a copy of `train_ec7_arm` with this one optional term;
  with aux none it must reproduce `train_ec7_arm` parameters bitwise (test).

## Seeds

Fit seeds 891813 and 891814, shared by all cells (evaluation draws as in I-035s, from the fit seed: seen-d4 on V_train
operations, V2 and endurance on V_val, never V_test). Post-fit CPU readout panel per fit seed, built explicitly from
`default_rng([seed, 9035])` (V_val only), shared by every cell of that seed: the I-035s-d Q1 layout (16 Haar starts x 512
suffixes of 16 operations, first 64 suffixes for across-suffix pairs) and Q2 layout (512 matched samples, 18-step sequence
g, h, suffix, full vs one-step restart per step), plus d = 0 reconstruction on the 512 Q2 starts. Both fit seeds are checked
against the ledger before any draw, including initialisation; checkpoints are reloaded with explicit specs (no legacy
defaults). Smoke and tests 891818 only; CPU calibration and
projection 891820 only. All reserved in the GB10 exposure log after a word-level collision check; the formal run marks
891813/891814 DRAWN under a ledger lock before the first fit.

## Read

Per fit: finite, zero-vector rate, seen-d4 p95 (SU(2) primary, SO(3) separate), the I-035s V2 table (descriptive), d = 0
reconstruction, full vs restart per step, final train loss, D packing / bit utilisation; CPU readout: start washout across
starts vs suffixes as in I-035s-d.

A fit is **invalid** if training hit a nonfinite loss or nonfinite parameters (`nonfinite_train_loss`, `nonfinite_params`) or
evaluation reported nonfinite values; invalid fits and their reasons are kept. A setting is **COMPETENT** if on both seeds
the fit is valid, seen-d4 zero-vector rate is 0 and seen-d4 SU(2) p95 <= 25 deg (unrounded); max V2 zero-vector rate is
reported separately. Per arm: the list of competent settings, or **NONE_COMPETENT_IN_GRID** if and only if all 24 of its
fits completed with replay verified and no setting qualifies (a null applies to this grid only). A missing fit or a failed
replay gives **INCOMPLETE**, never NONE.
Locked selection rule for any later paired test (not run here; needs its own registration, a disjoint fresh seed pair and
refits of R and L-bil-n under the same budget on common panels): among competent settings of an arm, lowest max-over-seeds
seen-d4 SU(2) p95; ties by fewer updates, then lower lr, then aux none.

## Operation

Code `slrn/i035t.py`, reviewed before any formal draw. CPU calibration and a CUDA projection on 891820 are read before the
formal run is queued through the GB10 dispatcher; a separate verify pass re-reads every artifact.
