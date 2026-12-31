# I-035f · T1 drift without material latent amplification

**Measured on validation paths.** The first local defect changes little in length
but becomes more visible to the decoder on every fit. Removing cross-plane coupling
reduces d64 error materially on three of six eligible fits. Correcting plane phase
helps on two, including one of those three. Neither explains all the drift.
**Keep T1 as a negative control for X5-G.** No remedy selected or X5 verdict changed.

[Protocol](../../exp-i035f.md) · [design](../../plan/x4r-layout-t1-drift.md) ·
[formal report](study.json) · [checksum](SHA256SUMS). GB10 CPU, 2026-12-31,
runner `90e58da`, panel 891837 (`4da48ec6…`), 23 s and 0.8 GB reported by the
operator. All eight [I-035c](../i035c-2026-12-31/README.md) a3 fits used the
same 512 starts and 64-step B_val paths, with 256 separate turns for plane
fitting and 256 for checking. No training or test exposure.

## Conditioning and readout

No singular value crossed 1±1e−4 in 262,144 steps or as many prefixes.
The maximum step and prefix condition numbers were 1.00000264 and 1.00002369
(upper bounds rounded up). The corresponding maximum spectral norms of
QᵀQ−QQᵀ were below 3.29e−6 and 2.42e−5. This audit covers the cached matrices,
excluding the state cast. The absolute native versus fp32 change in d64 p95
was below 0.041° on every fit.

In the fp32 shadow, transport only the first defect through subsequent learned
steps. At d64 its p95 latent norm ratio ranges from 1.000006 to 1.000014.
The table reports median decoded defect norms and the component transverse to
the decoded reconstruction, then p95 angular error against truth after adding
the isolated defect to reconstruction. The final column uses the complete shadow
rollout. Decoder bias enters once.

| Fit | Decoded d1 → d64 | Transverse d1 → d64 | Isolated d64 ° | Full d64 ° |
|---|---:|---:|---:|---:|
| 891701 | 0.00114 → 0.05453 | 0.00053 → 0.02968 | 11.40 | 26.75 |
| 891702 | 0.00267 → 0.02952 | 0.00078 → 0.01607 | 3.95 | 11.27 |
| 891703 | 0.00353 → 0.05023 | 0.00133 → 0.02949 | 6.74 | 23.44 |
| 891704 | 0.10621 → 0.12916 | 0.00364 → 0.03648 | 6.94 | 178.52 |
| 891705 | 0.00378 → 0.03033 | 0.00087 → 0.01924 | 3.05 | 4.86 |
| 891706 | 0.00396 → 0.03658 | 0.00218 → 0.02133 | 5.89 | 23.64 |
| 891707 | 0.02881 → 0.15263 | 0.01396 → 0.08416 | 23.94 | 35.96 |
| 891708 | 0.00220 → 0.10446 | 0.00122 → 0.05855 | 15.66 | 33.93 |

All d64 median reconstruction norms were 0.787–1.070. No undefined sensitivities
or zero initial defect denominators occurred. The median exact angular shift from
reconstruction at d64 ranged from 0.016 to 0.080 radians. This supports rotation
into decoder-visible directions even without latent growth. An isolated error
cannot describe accumulation or cancellation. On 891704 its d64 error is only
6.94° against 178.52° for the full shadow. The archived PP, PH, HP and HH
components split the first defect by start and end subspace. They cannot count
excursions that return to the same subspace.

## Matched intervention sequence

All four float64 products start from the same **unprojected** shadow encoding.
Full reproduces shadow d64 p95 within 0.000026°. Decoupled removes both cross
blocks. Polar replaces the compressed plane block by its polar rotation.
True phase then substitutes the known rotation. Outside-block dynamics stay
fixed in those last three arms. Entries are absolute angular p95 at d64, degrees.

| Fit | Eligible | Native | Full | Decoupled | Polar | True phase |
|---|---|---:|---:|---:|---:|---:|
| 891701 | yes | 26.77 | 26.75 | 23.86 | 23.71 | 23.52 |
| 891702 | yes | 11.27 | 11.27 | 6.52 | 6.42 | 4.22 |
| 891703 | no | 23.48 | 23.44 | 11.85 | 11.24 | 9.22 |
| 891704 | no | 178.49 | 178.52 | 179.12 | 178.75 | 62.75 |
| 891705 | yes | 4.85 | 4.86 | 3.84 | 3.83 | 0.95 |
| 891706 | yes | 23.63 | 23.64 | 23.58 | 23.49 | 21.72 |
| 891707 | yes | 35.92 | 35.96 | 35.77 | 35.67 | 35.05 |
| 891708 | yes | 33.91 | 33.93 | 28.73 | 28.22 | 27.56 |

Use differences of p95, left minus right, with 2,000 paired whole-path
resamples. A reduction must reach 2° with positive 95% lower bound.
Both original and fresh plane checks must pass. No path compression flags
occurred. Exclude 891703 and 891704 from plane interpretation even where
their numerical contrasts are large.

| Eligible fit | Full − decoupled ° [95%] | Decoupled − polar ° [95%] | Polar − true phase ° [95%] |
|---|---:|---:|---:|
| 891701 | **2.89 [0.77, 4.49]** | 0.15 [0.08, 0.24] | 0.19 [-0.75, 1.00] |
| 891702 | **4.75 [3.45, 6.66]** | 0.11 [-0.03, 0.16] | **2.20 [1.88, 2.58]** |
| 891705 | 1.02 [0.86, 1.31] | 0.01 [-0.01, 0.03] | **2.88 [2.69, 3.11]** |
| 891706 | 0.07 [-0.56, 0.69] | 0.08 [0.05, 0.10] | 1.77 [1.16, 2.39] |
| 891707 | 0.19 [-1.77, 2.99] | 0.10 [0.06, 0.23] | 0.62 [-1.42, 3.74] |
| 891708 | **5.20 [2.44, 7.71]** | 0.51 [0.32, 0.69] | 0.67 [-1.09, 1.41] |

- **Coupling** clears on 891701, 891702 and 891708. The two large residuals
  of 23.52° and 27.56° on 891701 and 891708 persist even with true plane phase.
- **Stretch or contraction** clears on none. The largest eligible reduction is 0.51°.
- **Phase** clears on 891702 and 891705. No contrast clears on 891706 or
  891707. These are ordered interventions, so the gains depend on earlier changes.

Rotation, bias and mixing controls had errors below 4.2e−13. The shear was
flagged and the quarter turn exposed the hidden defect at unit norm.
Maximum accounting and four-way recombination errors were below 4.5e−15.
