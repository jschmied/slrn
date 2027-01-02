# I-064 · Assisted execution with a supplied chart family

**Measured DIAGNOSTIC · STOP · 2027-01-02.** No learned arm passed
the [locked shallow and edit gates](../../plan/ig-operator.md) on both
views. Depth stays closed. The CPU fitter knew the chart family and
estimated each operator from its own 32 public pairs. The model also
had a visible feedback register and public margin features. Credit is
limited to assisted execution. This single paired draw cannot establish
blind discovery, an advantage of IG or an effect of any one recipe change.

## Selected outcomes

Each pair lists identity / hidden. Shallow joint uses 256 original hits
per view, changed joint 129 / 130 changed hits, premature STOP 128
censored originals per view. At these counts a pass requires ≥231 original
solves, ≥104 changed solves, ≤2 premature stops and ≥99% retention
with a positive denominator **in each view**. Retention uses initially
correct untouched answers. Indexed is the separate fit-only control.

| Arm | Step | Shallow | Changed | Premature | Retained (identity, hidden) | Hidden bins 1–2 / 3–4 |
| --- | ---: | --- | --- | --- | --- | --- |
| Indexed | — | 256/242 | 129/116 | 0/0 | 124 of 124, 121 of 121 | 120/122 |
| IG | 5000 | 243/227 | 125/108 | 3/4 | 113 of 113, 107 of 107 | 113/114 |
| GRU | 5000 | 232/216 | 122/102 | 5/4 | 109 of 109, 102 of 102 | 112/104 |
| MLP | 5000 | 249/232 | 126/109 | 4/3 | 120 of 120, 114 of 114 | 115/117 |
| Loop | 3500 | 245/231 | 126/106 | 4/4 | 117 of 117, 111 of 112 | 116/115 |
| SSM | 5000 | 238/232 | 124/109 | 4/3 | 112 of 112, 111 of 111 | 116/116 |
| Bilinear | 5000 | 249/231 | 126/110 | 3/2 | 120 of 120, 110 of 110 | 114/117 |
| Direct | 3500 | 71/66 | 57/55 | 14/16 | 28 of 28, 15 of 15 | 66/0 |

Bilinear passed hidden and missed identity by one premature STOP.
IG missed premature on both views and fell four shallow hits short on
hidden. GRU also missed changed hits on hidden. Direct uses the fitted
operator only at position one. The indexed control passed both views.
Its 14 original hidden misses concentrate on zero-based development
parents 16 (eight) and 31 (six). Both had at least one original fit
with support residual sum of squares above 1e-8. Indexed provides a
comparison on this sample, with no guarantee of optimality.

## What accounts for the gap?

**Planned ablation.** Removing only the additive correction from the
frozen recurrent arms raised hidden shallow counts in all six cases.
Routing and STOP still operate on the resulting predictions. This
comparison measures the effect of removing the correction at inference.
It leaves the other learned components in place.

**Post hoc STOP tests.** On each archived trajectory replace only the
STOP logits by the signed public goal margin of the predicted states.
Latch its first nonnegative value and rescore originals and edits,
including recomputing the retention denominator. This uses no reference
state to decide STOP. Separately, exhaust all attainable scalar cutoffs
of the learned STOP logits per arm, shared across views and edit status.
The last column reports whether any cutoff passes all four gates in
both views on these same examples. No cutoff was chosen for deployment.

| Arm | Correction off, learned STOP (shallow) | Public goal, correction on (shallow) | Public goal premature | Public goal passes both | Scalar cutoff exists |
| --- | --- | --- | --- | --- | --- |
| IG | 247/233 | 249/232 | 1/2 | Yes | No |
| GRU | 244/232 | 230/218 | 0/1 | No | No |
| MLP | 249/236 | 251/235 | 1/2 | Yes | Yes |
| Loop | 250/237 | 248/235 | 0/2 | Yes | No |
| SSM | 247/234 | 238/230 | 0/1 | No | No |
| Bilinear | 249/235 | 253/232 | 0/2 | Yes | Yes |
| Direct | — | 78/71 | 10/12 | No | No |

For IG the public goal test also gives 128/115 changed solves and
retains 118 of 118 and 112 of 112. With correction disabled and public
goal applied together, IG reaches 256/240 shallow. A public goal test
can still stop early on an erroneous state. GRU and SSM still miss
shallow gates with correction enabled. None of these post hoc changes
revises the locked result.

**Recommendation.** Move the next shallow comparison to blind
acquisition under [IG-4](../../plan/integrated-mechanisms.md). Exclude
the generating chart family and its coefficients from the fitter and
model. Compare generic support-based identification and a learned
transition on matched support, edits and budgets. Predeclare both the
learned STOP and a paired public-goal diagnostic on identical trajectories.
A threshold-only rerun has limited value given the sweep, the strong
indexed baseline and the correction ablation. Keep discovery claims
conditional on independent execution on withheld compositions and
interventions.

## Receipt and independent replay

[Receipt](operator.json.gz) at `41de9a0`, seed 891899, GB10, PyTorch
2.15.0+cu132, NumPy 2.5.5. Wall 409.58 s and charged 46.95–65.00 s per
arm. Both parts, gzip and uncompressed bytes matched transport hashes.
Raw SHA-256 `b593f144b97324e9f489cc28b255185cb34626417ab7ca1ce6704a76f436756e`.

Run `PYTHONPATH=. python -B docs/results/i064-2027-01-02/verify.py`
from the repository root. The [verifier](verify.py) checks code and
weight hashes, inventory, finite traces, recorded budgets and checkpoint
selection. It recomputes affine coefficients and residuals within the
archived charts. CPU replay of the seven selected arms, six correction-off
controls and indexed control matched all archived metrics. Raw predictions
agreed at atol .0002 and rtol .00002. Independent scoring also matched
and reproduces the STOP diagnostics. Training, chart search, timing and
the exposure ledger were not rerun. Unselected checkpoints have summary
scores only.
