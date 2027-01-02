# I-061 · First-entry task difficulty before training

**Measured · DIAGNOSTIC · SHALLOW_REVIEW.** In the [CPU check](../../plan/ig-task-check.md)
at [f18e1d2](../../../slrn/ig_check.py), no eligible solver cleared all
four hidden-view thresholds. Proceed to one paired feasibility screen.
This does not establish a need for geometry or recurrent learning.

Each cell counts joint successes out of 128, including token, prefix
error ≤.02 and first STOP. The final column requires every prefix
correct through 32 and no stop. Queries differ between views. The
32 parent systems are the independent units within a view.

| View and solver | 1–2 | 3–4 | 5–8 | 9–16 | 17–32 | No hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity affine, structured or inverse | 128 | 128 | 128 | 128 | 128 | 128 |
| Identity kernel | 128 | 127 | 125 | 123 | 115 | 113 |
| Either nearest | 0 | 0 | 0 | 0 | 0 | 0 |
| Hidden inverse, privileged | 128 | 128 | 128 | 128 | 128 | 128 |
| Hidden structured | 120 | 120 | 120 | 120 | 120 | 120 |
| Hidden kernel | 94 | 79 | 61 | 49 | 34 | 32 |
| Hidden affine | 2 | 0 | 0 | 0 | 0 | 0 |

| Hidden solver | Changed hits | Untouched accuracy | Retained among correct | Early on censored |
| --- | ---: | ---: | ---: | ---: |
| Inverse | 412/412 | 131/131 | 131/131 | 0/128 |
| Structured | 386/412 | 122/131 | 122/122 | 1/128 |
| Kernel | 252/412 | 74/131 | 71/83 | 4/128 |
| Affine | 0/412 | 2/131 | 2/2 | 24/128 |
| Nearest | 0/412 | 0/131 | undefined | 30/128 |

**Interpretation.** Structured retained 100% of its initially correct
unaffected predictions and stayed below 2% premature stops. Depth 5–8
(93.75%) and changed hits (93.69%) both missed 95%. All 48 original
misses and all 26 changed-hit misses came from two systems, indices 1
and 31. Every start there had original validation MSE above .028.
This is consistent with sensitivity to the fit as in
[I-060](../i060-2027-01-02/README.md). The true chart is feasible and
the privileged solver succeeded. The structured curve is flat. Kernel
performance decreases across the hit-depth bins. Censoring is a
different endpoint and does not imply impossibility.

**Controls and resources.** The rank-deficient twin refused. The inverse
fit passed original, edited and unrelated cases. The wrong bank had
zero joint successes. The stale inverse missed all changed hits.
All restore and unrelated-bank equality checks passed in the runner.
Each pair and view cost 160 support transitions, 10,240 total across
views counting paired renderings. Formal open seed 891893, Python
3.12.3, one CPU thread, 5.397 CPU s, 5.407 wall s and peak 787,394,560
bytes. No learned arm ran in this check.

**Independent audit.** Run `python verify.py` here with NumPy 2.5.5
and SciPy 1.18.1. [Replay](verify.py) reconstructs the reference from
the known view and support, refits affine operators and direct methods,
checks validation choices on archived chart candidates and compares
the free trajectories to the receipt's routes, depths, decisions and
success flags. It uses recorded precision to order near ties. It does
not rerun nonlinear optimization, the seed ledger or timing. Restore
is an in-process check. All seven code hashes and the [receipt](task.json.gz)
matched. SHA-256 after decompression
`e1839888de4b4b8277a4eabcd168ac798d5bc0d169921faeac0c92dbe95ca846`.
