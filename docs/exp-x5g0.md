# X5-G0 · Can the evaluator reject a faithful but wrong teacher?

[I-035g / R-014](research/ideas/r-014.md) is a harness check. Read [I-035c](results/i035c-2026-12-31/README.md),
[I-035e](results/i035e-2026-12-31/README.md) and [I-035d](results/i035d-2026-12-31/README.md)
validation receipts offline. Verify full report hashes, eight checkpoint pairs across
reports, T1 drift, compact parity misses and structured passes. Never query the original
models, train, expose sealed inputs or tune execution. Preserve all prior verdicts.

**Prior work.** [Data informativity](https://arxiv.org/abs/1908.00468) motivates separating
unique identification from sufficient observations for prediction. [HAE](https://proceedings.mlr.press/v202/keurti23a.html)
uses a group representation prior. [SINDYc](https://arxiv.org/abs/1605.06682) and
[AI Feynman](https://arxiv.org/abs/1905.11481) motivate sparse and symbolic comparators
for later extraction claims. Here even a perfect generic fit only checks this interface.

## Locked experiment

`python -m slrn.x5g0 --smoke --out NEW_FILE` uses 891823 with four independent
test starts. Replace `--smoke` by `--exposure-log LEDGER` for reserved 891838,
32 starts, one synthetic world. Preserve failed draws and incomplete records.
Allow 1–3 CPU min, 1 GiB host and zero GPU min. Use one numerical thread
(OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to 1).

Draw a planar rotation with angle uniform on [0.42, 1.21) radians and a random
reflection axis. Use two hidden similarities, a rotation and a randomly oriented
map with singular values 3 and 1. Give each gauge fresh opaque action tokens.
Share exactly four float64 transition pairs per action per condition across arms,
with starts on a randomly rotated signed coordinate frame. Only calibration bytes
enter the separate extractor module. No family label, gauge, hidden state probes or
oracle responses. This is code-level separation within one process.
Save thresholds and code hashes before generation and all hashed submissions before
scoring. Freeze these rules before either gauge is unblinded.

- **A** receives a joint rotation/reflection prior up to similarity. Fit homogeneous
  linear maps and check determinant, trace and the product involution.
- **B** chooses orthogonal Procrustes then diagonal least squares in observed coordinates.
  Closed library only. Abstention is allowed on the nonorthogonal gauge.
- **C** fits one unrestricted affine map per token by least squares with no dispatch.
  No generalization to unseen actions is tested.
- All arms require rank 3 for [x,1] with singular values >1e−10 times the largest,
  condition ≤1e6 and maximum absolute calibration residual ≤1e−9. Otherwise abstain
  on the whole program. Retain all matching B labels, using the first for predictions.

## Falsification rules

Freeze programs, then score repeated actions and both alternating orders at depths
1, 2, 16, 64 and 256 without restarting. Include independent starts, calibration
starts and the reflection frame. Decode to canonical coordinates only for evaluation.
Use a complex rotation and an axis projection formula for independent truth.
Score maximum Euclidean gaps. Fidelity to teacher and exact truth each require ≤1e−8.
Screen teacher competence and candidate truth separately at the unit-circle chord
for 1°. Require both plus fidelity and no twin ambiguity to certify.

- Require exact positive coverage from A and C in both gauges and B in the orthogonal
  gauge. Check reflection squared and the reflection sandwich inverse to 1e−8 and
  RF versus FR separation >0.1. No blanket abstention.
- For one token use four collinear axis points with identical replies for identity
  and reflection. A hidden normal gives opposite answers. Require abstention.
  Also require abstention on unstructured norm-matched random angular-bin rotations.
- A collapsed teacher uses the rotation for both tokens. A second teacher adds 0.1°
  per rotation. A faithful submission must fail truth in each case. The latter passes
  one step and misses at depths 16 and 64 (1.6° and 6.4° on repeated rotations).
- A state-dependent teacher rotates correctly on the calibration frame (within 1e−10)
  and adds 0.5° elsewhere. Calibration bytes must match the positive case exactly.
  Require a one-step pass and teacher failure from calibration starts at d16 and d64.
  A correct linear solution can then pass truth and fail fidelity.

Exercise planted submissions independently even on abstention. Stop on any false
certificate, failed control or missed required positive. Report abstentions, all errors,
query counts, serialized JSON program bytes including token keys, evaluator adapters
separately and together, fit and verification costs, peak RSS and core rollout time.
Count 8 FLOPs per two-component affine update, 6 per coordinate transform, 16 bytes
of state. Rollout counters cover the four main schedules. Additional checks enter
verification time. No timing comparison or breadth claim. Only a complete formal
pass supports a G1 design with a single nonorthogonal challenger.
