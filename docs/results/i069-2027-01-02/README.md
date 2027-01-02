# I-069 · Shared coordinates for executable laws

**Measured · DIAGNOSTIC · 2027-01-02.** A compact cubic chart generalized
outside the calibration disk on 15 of 16 systems. **No eligible arm met
all eight registered 95% thresholds** at 32, 64 or 128 pairs per operation.
The known-family and supplied-inverse ceilings passed. No minimum qualifying
sample size or compute saving was established. [Protocol](../../plan/ig-factor.md)
and [complete formal tables](tables.md) including every arm, budget, depth,
paired parent difference against degree ten, fit diagnostics and cost.

## Where the signal holds

Each row counts predictions within .020 in visible space. Inside and
outside have 4096 probes each. Changed probes require true movement above
.040. Each 64-step column requires the entire prefix for 512 starts.
Refit uses disjoint observations with the chart frozen. Edit replaces
one slot without changing the other. Preservation and restoration checks
passed. Each parent supplies **one** unseen token sequence shared by 32
starts. These are 16 independent systems. The programs supply operation
tokens and have no learned routing or HALT.

| Method | Pairs/op | Inside | Outside | Changed /2026 | Original / refit / edit at 64 | Bank B |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Cubic | 32 | 3892 | 3842 | 1898 | 480 / 480 / 480 | 192 |
| Joint | 32 | 3933 | 3711 | 1842 | 470 / 448 / 448 | 192 |
| Geometric | 32 | 3792 | 3628 | 1778 | 448 / 448 / 448 | 192 |
| Neural | 32 | 2625 | 299 | 1030 | 84 / 38 / 57 | 336 |
| Classical | 32 | 333 | 26 | 56 | 0 / 0 / 0 | 192 |
| Degree ten | 32 | 2731 | 256 | 1465 | 155 / 134 / 162 | 2112 |
| Degree ten | 128 | 3962 | 1788 | 1973 | 476 / 471 / 478 | 2112 |
| Chebyshev ten | 128 | 3971 | 1754 | 1974 | 479 / 479 / 475 | 3200 |

Cubic at 32 exceeded degree ten at 128 outside on 15 parents, trailing
by 121 probes on the other. The pooled difference was +2054 outside,
−70 inside, −44 on independent refits and −75 on changed probes.
Original 64-step differences were +4 pooled, three parents ahead, 12
tied and one behind by 32. Degree ten at 64 itself reached 482 original
survivors. The strongest advantage concerns extrapolation outside support.

At 32, cubic retained 488, 480, 480, 480, 480 and 480 original trajectories
through ticks 1, 4, 8, 16, 32 and 64. Parent 11 (zero-based) accounted for
all its misses. It reconstructed 15/64 training pairs, scored 2/256 outside,
0/128 changed and lost all three long tests. All three starts returned
without convergence. Its design conditions were only 2.03 and 1.94 and
round-trip error below 2e-15. Invertibility alone cannot identify the law.
At 64 and 128 pairs this parent still lost every long trajectory.

## How strong is the prior?

The blind fitter receives the observed pairs alone. The 12 shared
parameters of three cubic additive layers include free axes and allow
the target coordinate class up to a global rotation absorbed into the
slots. An unused layer can be the identity. The fitted chart is not
unique. Joint changes the optimizer by fitting the same chart and both
affine slots together. Geometric additionally assumes scaled orthogonal
actions with translation, including reflection. This matches the underlying
operation class and is a stronger prior. Neither improves consistently on
the profiled cubic. No trained SLRN cell is compared here.

The classical and neural couplings have bounded displacements, so they
cannot represent arbitrary unbounded polynomial displacements globally.
Their approximation power on a finite disk is a separate question.
Classical also fixes the axes. Layer counts, starts, regularization,
stopping tolerances and parameterizations differ. Comparing these arms
cannot isolate axis choice or saturation. The signal supports identification
within a favorable class. Transfer to other sensor families remains open.

## Optimizer audit on the same observations

**Exploratory only.** At 32, classical converged on 45/48 starts but fit
only 94/1024 training pairs. Its 2650 solver evaluations exceeded cubic's
2510. Neural reported zero converged starts. To check the budget explanation
raised by [I-060](../i060-2027-01-02/README.md), [effort.py](effort.py)
reused those 16 systems and varied starts and iteration limits. Nine
starts include the original three plus two deterministic bounded
perturbations per start. Selection still uses support loss only. The table
uses local CPU counts throughout, including the 3 × 80 baseline.

| Arm | Starts × iterations | Converged | Train /1024 | Outside /4096 | Original / refit / edit at 64 |
| --- | --- | ---: | ---: | ---: | --- |
| Classical | 3 × 80 | 45/48 | 92 | 26 | 0 / 0 / 0 |
| Classical | 3 × 240 | 48/48 | 92 | 26 | 0 / 0 / 0 |
| Classical | 9 × 80 | 138/144 | 146 | 34 | 0 / 0 / 0 |
| Classical | 9 × 240 | 144/144 | 144 | 30 | 0 / 0 / 0 |
| Neural | 3 × 80 | 0/48 | 735 | 297 | 79 / 34 / 54 |
| Neural | 3 × 240 | 3/48 | 937 | 787 | 326 / 322 / 302 |
| Neural | 9 × 80 | 1/144 | 909 | 471 | 169 / 136 / 118 |
| Neural | 9 × 240 | 11/144 | 1008 | 1293 | 488 / 452 / 438 |
| Cubic | 3 × 80 | 39/48 | 975 | 3842 | 480 / 480 / 480 |
| Cubic | 3 × 240 | 48/48 | 974 | 3842 | 480 / 480 / 480 |
| Cubic | 9 × 80 | 100/144 | 1024 | 4096 | 512 / 512 / 512 |
| Cubic | 9 × 240 | 140/144 | 1024 | 4096 | 512 / 512 / 512 |

Additional starts resolved parent 11 and reached 100% on all eight cubic
tests in this panel. Longer optimization alone left it at 2/256 outside.
Neural was budget sensitive. The classical gap persisted even after
every start reported convergence. This weakens a simple iteration-limit
explanation while leaving local minima and model mismatch unresolved.
The extra search was chosen after seeing failures and cannot change the
formal decision. Require a fresh preregistered comparison.

## Accounting and verification

Cubic stores 96 shared bytes and two 48-byte float64 slots, one eleventh
of raw degree ten. Dense Chebyshev stores explicit indices and would take
2144 bytes with implicit order. Include one replacement slot for rollback.
At 32 pairs, charge 1024 float32 support bytes per system for acquisition,
1024 for refit and 512 for edit. Across 16 systems formal cubic versus
degree ten spent .226 versus .012 CPU s discovering, .0027 versus .0167
refitting both slots and editing one, and .408 versus .336 including
evaluation. The evaluation includes scoring and multiple rollouts. Fast
edits offer an amortization hypothesis. No end-to-end speedup here.

Formal `56d77fc`, 891903, one thread, 13.666 CPU s, 13.725 wall s,
756,858,880 peak bytes. [Formal receipt](factor.json.gz), Python 3.12.3,
NumPy 2.5.5, SciPy 1.18.1, torch 2.15.0+cu132. The separate effort grid
took 15.275 CPU s locally. The local Darwin arm64 formal replay differed
on 173/14976 count cells (six probe counts and 18 prefix counts per fit).
All direct and privileged counts agreed. The decision was unchanged.
[Supplement](sensitivity.json.gz) includes attempts, fit times and each
difference as parent, support, method, zero-based count index, formal,
local. Probe order follows the tables, followed by six ticks each for
original, refit and edit.

Run `PYTHONPATH=. python -B docs/results/i069-2027-01-02/verify.py`
for hashes, source pins, gates and table verification. Add `--replay`
for local formal refits. Run `effort.py` with the same environment for
the exploratory grid. Neither replay opens a new reservation.
