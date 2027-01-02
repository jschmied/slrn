# IG-C · When is a learned residual worth applying?

Open CPU mechanism experiment motivated by [I-064](../results/i064-2027-01-02/README.md)
and [I-065](../results/i065-2027-01-02/README.md). Use one thread,
4 GiB, 600 s and `python -B -m slrn.ig_correction --exposure-log "$LEDGER" --out "$NEW"`
once on 891906. Replace the exposure argument with `--smoke` for wiring.
No original recipe is retrained. This tests a limited operator class.

## Split and intervention

Use 128 training, 64 calibration and 32 disjoint evaluation parents.
Each supplies matched exact rotations, rotations with independent angular
bias up to .10 radians, and unfamiliar systems. The latter mix rotations
and reflections in development and contain two active reflections on test.
Operators share Euclidean coordinates and preserve norm. Use 32 noisy
observations per slot (Gaussian output noise σ=.018). Record signed
tangential discrepancy relative to the primary output and its estimated
standard error. Neither a regime flag nor the true operator reaches the
test-time residual. Supervise ridge heads on development relative matrix
errors. Freeze weights and the calibration table before evaluation.

Compare operator only, always apply the learned residual, confidence gate,
uncertainty features in a second ridge head, orthogonal projection of the
always-corrected matrix, and projection with the confidence gate (primary).
Gate by discrepancy magnitude divided by standard error at 1, 2, 4 and 8.
A bin opens only after at least 16 calibration slots, positive one-step
gain and zero one-step harm at .020 on the first unit vector. That probe
is a proxy. Projection enforces an invariant and may preserve a wrong law.

Per system use 96 unit starts and fixed 16-token programs. First dot product
≥.90 against the goal after a transition latches, otherwise censor at 16.
Joint requires exact first hit and every active state within .020. Compare
rescued and damaged queries separately to operator only. Report lost path,
HALT and norm (tolerance 1e-9) even for previously unsolved queries. Require
positive pooled joint gain on imperfect and unfamiliar separately, no loss
of any correct trajectory, correct state path, norm or stopping decision
in any regime, and unchanged unrelated slots. Otherwise stop. Show parent
variation. No inference of general safety from this bounded screen.

## Editable records

Extend [C](../results/i059-2027-01-02/README.md) to a continuous plane.
Keep persistent slots, shared identity chart (zero fitted bytes), temporary
two-scalar state and optional correction separate. Verify that changing
slot 1 leaves corrected slot 0 within 1e-14. Separately execute original,
edited and restored banks without correction. Check the unrelated slot
and all 96 all-zero-word trajectories bitwise. Compare privileged supplied
matrices and angle/orientation generators separately from noisy observations
decoded by least squares and learned ridge records. Count both active
records, backup, all three inputs, acquisition including substitute creation,
edit and restoration, calibration and policy arrays, and full CPU and RSS.
Float64 correction inputs per three-slot system include 96 primary bytes
and 3,072 support bytes. The executor expands two active matrices to 64 bytes.
The [IG-4F](ig-factor.md) edit test independently charges learned nonidentity
coordinates. This screen cannot establish transfer to a learned chart.
