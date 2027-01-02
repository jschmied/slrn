# I-070 · Selective residual correction and protected stopping

**Measured · DIAGNOSTIC · STOP · 2027-01-02.** The primary selective
policy rescued 5459 queries and damaged zero previously correct joint
solutions. It lost **15 previously correct stopping decisions**. The
[registered rule](../../plan/ig-correction.md) protects stopping even
on previously unsolved queries. Retain operator-only execution. Do not
promote the correction. [All policy counts, parent ranges and memory
costs](tables.md).

## What the calibration tally means

Fit the two ridge heads on 128 development parents, calibrate on 64
others and freeze before testing on 32 disjoint parents. Each calibration
parent supplies three slots in each of three paired regimes, including
the substitute slot. The 576 entries are correlated slot observations.
Each row counts slots, one-step rescues and one-step harms of the
**unprojected** correction on a single unit vector at .020 tolerance.
The score is the absolute signed tangential mismatch estimate divided by
its estimated standard error (floor 1e-8). Left insertion places exact
boundary values in the lower bin.

| Score | Slots | Rescues | Harms | Gate |
| --- | ---: | ---: | ---: | --- |
| ≤1 | 134 | 0 | 0 | Closed |
| (1, 2] | 58 | 0 | 0 | Closed |
| (2, 4] | 38 | 0 | 0 | Closed |
| (4, 8] | 30 | 2 | 0 | Open |
| >8 | 316 | 304 | 0 | Open |

All bins met the 16-slot minimum. Only two showed any benefit. The gate
therefore opens strictly above four, covering 346 calibration slots and
306 rescues. The first open bin rests on two rescues. Zero observed
one-step harm does not bound the risk to a 16-step stopping decision.
Projection onto an orthogonal matrix is applied after gating. The gate
never saw a trajectory-level or HALT target.

## Held evaluation

Each regime uses the same 32 parent indices, 96 queries each and paired
random draws. Imperfect uses biased rotations. Unfamiliar switches from
mixed operations in development to two active reflections. This shifts
the combination of familiar operations within the same plane. It does
not test arbitrary unseen operator families. A first goal dot product
≥.90 must occur on the correct tick, or remain below threshold through
tick 16. The active state path must remain within .020.

| Regime | Operator joint | Selective joint | Changed slots /64 | HALT before → after | Lost HALTs | Parents with losses |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Exact | 3072 | 3072 | 0 | 3072 → 3072 | 0 | 0 |
| Imperfect | 118 | 2733 | 59 | 2229 → 3018 | 13 | 9 |
| Unfamiliar | 168 | 3012 | 60 | 2748 → 3057 | 2 | 1 |

The two perturbed regimes gained 2615 and 2844 joint successes. In
each, 31 parents improved and one tied. No selective path or norm losses
occurred in any regime. Aggregate HALT gains conceal regressions on
individual queries. In the paired replay all 15 lost HALTs began with a
wrong operator path but correct stop. Twelve stopped early, including
four formerly correct no-hit cases. Three stopped late. Nine corrected
paths passed .020 despite those stopping errors. At the first disagreement
the largest absolute reference margin was below .01225. For a unit
goal vector a .020 state error can move the dot product by up to .020.
The path tolerance therefore cannot guarantee a preserved first hit.

Always applying the residual broke 249 exact joint solutions. Invariant
projection alone broke the same number while preserving norms. The
uncertainty-conditioned head lost 83 exact solves. Confidence gating
alone matched selective joint counts but lost norm on 2944 imperfect and
3044 unfamiliar queries at tolerance 1e-9. Protection of norms, solutions
and stopping are distinct requirements.

## Editable records

The memory check is separate from corrected execution. Swapping the
second slot preserved all 3072 all-zero-word outputs per regime and
format bitwise. Each original bank returned exactly after restoration.
Corrected unrelated matrices also agreed to 1e-14. Supplied matrices
(64 bytes) and angle/orientation generators (32 bytes) solved every
original, edited and restored case. Both receive privileged operators.

Reconstruction from observations (2048 bytes) scored 2396 original and
2239 edited on rotations. Learned ridge records (64 bytes) scored 2390
and 2223. Exact and imperfect share identical targets and support here.
On reflections the respective counts were 1946 and 1929 versus 1898 and
1928. A 32-fold smaller ridge bank trades some accuracy for persistent
storage. Both require 3072 input bytes per system including replacement.
See the tables for backup bytes and edit timings. Identity coordinates
cost zero fitted bytes. The two expanded matrices cost 64 bytes and
one evolving state 16 bytes. The correction additionally uses the
three supplied matrices (96 bytes), noisy support and a shared 504-byte
policy including the tally. No learned-chart transfer is inferred.

## Verification

[Formal receipt](correction.json.gz) at `56d77fc`, 891906, one CPU
thread, 1.557 CPU s including .034 s training and calibration, 1.565 wall s,
711,008,256 peak bytes. Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1,
torch 2.15.0+cu132. Raw SHA-256
`89db07fed160bdb7689526ffab0c70b81f8c867649ecec40c188da88e1262f69`.

`PYTHONPATH=. python -B docs/results/i070-2027-01-02/verify.py` checks
pins, count identities, calibration rule and tables. Add `--replay`
to verify both heads, rebuild the tally, check all policy and memory
counts, independently recompute paths and first stops and list the
15 losses. Entries give regime, zero-based parent and query, true and
predicted tick (17 censored), corrected path validity and signed true
margin at first disagreement. The local replay matched all counts.
No new split or draw.
