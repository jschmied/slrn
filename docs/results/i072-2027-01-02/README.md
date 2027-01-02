# I-072 · Paired sensor transfer

**Measured · DIAGNOSTIC · 2027-01-02.** Factorisation helped substantially
when the coupling family contained the true chart. **Blind discovery
across sensor families remains unsolved.** Cubic, geometric and joint
again passed on the original sensor. On the twisted sensor every blind
method missed at least one gate on every system at 32, 64 and 128 pairs
per operation. Both privileged controls were perfect there. Close this
fixed comparison with an in-class result only.

[Locked protocol](../../plan/ig-restarts.md) · [Earlier replication](../i071-2027-01-02/README.md)
· [Full results](tables.md) · [Archived counts and attempts](transfer.json.gz)

## What changed

Each of 64 fresh systems supplied two views of the same latent points,
operators, token assignment, disjoint refits, edit and one 64-token word
shared by 32 trajectory starts. Fits started from scratch on each view.
This tests transfer of the fitting procedure. No fitted chart was carried
between sensors. The original sensor uses polynomial shears. The alternative
rotates each point by a signed amplitude times sin(1.7 radius²).
Blind methods saw only observed pairs.

At 32 pairs per operation, the primary cubic fit went from perfect on
all eight gates to 36/16384 outside and zero surviving trajectories on
each long test. Differences below are twisted minus original in percentage
points, with descriptive 95% limits from 10,000 shared parent resamples.

| Method | Original outside /16384 | Twisted outside /16384 | Paired difference | Original / twisted 64-step survivors out of 2048 |
| --- | ---: | ---: | --- | --- |
| Cubic | 16384 | 36 | −99.78 [−99.86, −99.69] | 2048 / 0 |
| Geometric | 16133 | 22 | −98.33 [−99.93, −95.21] | 2016 / 0 |
| Joint | 15713 | 23 | −95.76 [−99.87, −90.54] | 1965 / 0 |
| Neural | 2420 | 37 | −14.54 [−17.66, −11.71] | 1049 / 0 |

Original cubic, geometric and joint had 0, 2 and 3 failed systems at
32. All three passed the eight pooled 95% gates at every size. At 128,
degree ten scored 8499 outside on the original sensor and 613 on the
twisted sensor. Chebyshev ten scored 8393 and 618. Neither direct fit
qualified. The known-family control on the twist fits one amplitude
with the correct radial form and frequency supplied. Its success shows
that these pairs suffice under a strong prior.

## Where the failure begins

Even the observed training pairs were hard to reproduce at 32. Cubic
fit 209/4096 on the twist, geometric 186, joint 211 and neural 137.
Cubic scored 624/16384 inside and 493/16384 on independent refits.
The failure starts during acquisition, before long rollouts or edits.
Of 576 neural starts per view, three converged on the original and one
on the twist. None of the 64 selected neural fits converged in either
view. Conversely 49/64 selected twisted cubic fits reported convergence
and still failed. Neither increasing starts alone nor a categorical
claim about the capacity of generic invertible maps follows from this test.

Round-trip errors were below 3.2e−15 in both directions. The twist
preserved radius. The median of per-system median local Jacobian condition
numbers rose from 2.96 to 4.81. The maxima were 106.05 and 40.91.
Thus the sensor change also altered conditioning. The observed displacement
filter retained 8073 original and 8086 twisted edit probes, 8050 in common.
The outside and trajectory comparisons use identical latent test sets
without this filter. The paired result bounds the evidence for the
tested families and budgets. It does not isolate a unique cause.

At 128 pairs, twisted degree ten retained 7897/8192 untouched probes
and 4404/8086 changed probes. In the idealised case of unit scale and
zero translation, the radial angle cancels for a rotation and doubles
for a reflection. The actual [generator](../../../slrn/ig_task.py)
contracts by factors in [.93, .99) and translates the points. The
idealised symmetry suggests an explanation for the gap but does not
predict these counts exactly.

## Accounting and verification

Formal `49fe9c2`, seed 891908, one CPU, 214.590 CPU s, 214.810 wall s,
841,080,832 peak bytes. Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1,
torch 2.15.0+cu132. The [tables](tables.md) include all sizes, prefix
curves, failed system counts, worst rates, costs, convergence and contrasts.
The runner checked alignment, real and complex paths, one-slot change,
preservation and restoration during the run.

Run `python -B docs/results/i072-2027-01-02/verify.py` from the repository
root. It checks both receipt hashes, source pins, budgets, recorded
geometry, 17280 blind attempts and nested selections. It recomputes 108
score rows and 1472 paired intervals from the archived counts without
new fits or exposure. Add `--write` to regenerate the tables.

[Proposed next diagnostic and budget](../../plan/ig-chart-fit.md)
