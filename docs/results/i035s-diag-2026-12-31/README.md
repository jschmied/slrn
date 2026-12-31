# I-035s-d: frozen CPU diagnostic of the I-035s checkpoints, 2026-12-31

Code `slrn/i035s_diag.py` at `28c4bdd` (cleared #6804 / #6805; it adds stricter seed refusal, task/split identity checks and
line wrapping to `66e368e`, cleared #6800 / #6802). One CPU call, 11 s, seed 891787 drawn once (reserved and logged in the GB10 exposure log). No training.
Inputs: the eight published I-035s checkpoints (`a66caed`), bound to the published manifest (sha256 `a9d11587...`), spec and code
hashes and every cell identity before the draw; D-best runs inside `PackedDiscreteRolloutWrapper`. V_val operations only;
`hg` is derived offline as in the main V2 probe. File: `diag-28c4bdd.json` (draw fingerprints, source and manifest hashes inside).

Aggregation: a spread is the mean distance over distinct unordered pairs within one fixed suffix (or fixed start); the table shows the
mean of those per-suffix (per-start) means. Across-start means use all 512 suffixes; across-suffix means use the first 64. Truth spreads are the matched ground-truth values (left multiplication preserves start
distances, so the across-start truth is the same at every k). SU2 shown; SO3 is in the JSON. No zero-norm outputs occurred.

## Q1: start sensitivity at a fixed validation suffix (16 starts x 512 suffixes)

| cell | k | truth p95 | across starts: decoded / truth | across suffixes: decoded / truth | hidden L2 starts / suffixes |
|---|---|---|---|---|---|
| D-best_s128_seed891775 | 0 | 108.3 | 78.8 / 92.7 | 0.0 / 0.0 | 14.498 / 0.000 |
| D-best_s128_seed891775 | 1 | 101.3 | 89.2 / 92.7 | 77.6 / 89.5 | 11.692 / 11.358 |
| D-best_s128_seed891775 | 4 | 142.0 | 73.3 / 92.7 | 88.4 / 90.2 | 9.360 / 11.757 |
| D-best_s128_seed891775 | 16 | 142.8 | 52.2 / 92.7 | 88.1 / 90.7 | 7.293 / 11.737 |
| D-best_s128_seed891776 | 0 | 139.1 | 91.1 / 92.7 | 0.0 / 0.0 | 14.458 / 0.000 |
| D-best_s128_seed891776 | 1 | 100.9 | 90.4 / 92.7 | 77.0 / 89.5 | 10.866 / 11.360 |
| D-best_s128_seed891776 | 4 | 141.7 | 76.0 / 92.7 | 88.3 / 90.2 | 8.407 / 12.469 |
| D-best_s128_seed891776 | 16 | 144.3 | 53.5 / 92.7 | 89.4 / 90.7 | 6.164 / 12.362 |
| L-bil-n_a1_seed891775 | 0 | 0.1 | 92.7 / 92.7 | 0.0 / 0.0 | 1.401 / 0.000 |
| L-bil-n_a1_seed891775 | 1 | 2.2 | 92.7 / 92.7 | 89.6 / 89.5 | 1.398 / 1.335 |
| L-bil-n_a1_seed891775 | 4 | 4.7 | 92.7 / 92.7 | 90.2 / 90.2 | 1.399 / 1.359 |
| L-bil-n_a1_seed891775 | 16 | 9.3 | 92.7 / 92.7 | 90.7 / 90.7 | 1.399 / 1.363 |
| L-bil-n_a1_seed891776 | 0 | 0.1 | 92.7 / 92.7 | 0.0 / 0.0 | 1.399 / 0.000 |
| L-bil-n_a1_seed891776 | 1 | 2.6 | 92.7 / 92.7 | 89.5 / 89.5 | 1.399 / 1.336 |
| L-bil-n_a1_seed891776 | 4 | 5.3 | 92.7 / 92.7 | 90.1 / 90.2 | 1.399 / 1.359 |
| L-bil-n_a1_seed891776 | 16 | 10.7 | 92.7 / 92.7 | 90.7 / 90.7 | 1.399 / 1.363 |
| R_a1_seed891775 | 0 | 0.0 | 92.7 / 92.7 | 0.0 / 0.0 | 1.401 / 0.000 |
| R_a1_seed891775 | 1 | 0.6 | 92.7 / 92.7 | 89.5 / 89.5 | 1.401 / 1.336 |
| R_a1_seed891775 | 4 | 1.3 | 92.7 / 92.7 | 90.2 / 90.2 | 1.401 / 1.361 |
| R_a1_seed891775 | 16 | 2.4 | 92.7 / 92.7 | 90.6 / 90.7 | 1.401 / 1.365 |
| R_a1_seed891776 | 0 | 0.0 | 92.7 / 92.7 | 0.0 / 0.0 | 1.401 / 0.000 |
| R_a1_seed891776 | 1 | 0.6 | 92.7 / 92.7 | 89.5 / 89.5 | 1.401 / 1.336 |
| R_a1_seed891776 | 4 | 1.3 | 92.7 / 92.7 | 90.2 / 90.2 | 1.401 / 1.361 |
| R_a1_seed891776 | 16 | 2.3 | 92.7 / 92.7 | 90.7 / 90.7 | 1.401 / 1.365 |
| U_a1_seed891775 | 0 | 48.3 | 89.1 / 92.7 | 0.0 / 0.0 | 1.412 / 0.000 |
| U_a1_seed891775 | 1 | 109.7 | 82.8 / 92.7 | 79.6 / 89.5 | 0.825 / 0.786 |
| U_a1_seed891775 | 4 | 143.0 | 32.5 / 92.7 | 75.5 / 90.2 | 0.181 / 0.638 |
| U_a1_seed891775 | 16 | 143.8 | 0.1 / 92.7 | 76.5 / 90.7 | 0.000 / 0.784 |
| U_a1_seed891776 | 0 | 136.5 | 87.3 / 92.7 | 0.0 / 0.0 | 1.931 / 0.000 |
| U_a1_seed891776 | 1 | 107.1 | 87.0 / 92.7 | 79.6 / 89.5 | 0.850 / 0.815 |
| U_a1_seed891776 | 4 | 140.6 | 37.3 / 92.7 | 87.7 / 90.2 | 0.168 / 0.586 |
| U_a1_seed891776 | 16 | 143.8 | 0.2 / 92.7 | 89.8 / 90.7 | 0.001 / 0.789 |

## Q2: V2-style decomposition and one-step restart (512 matched samples, 18-step sequence g, h, suffix)

| cell | V2 truth_seq p95 k=0/1/4/16 | law_consist p95 k=0/1/4/16 | step p95 full / restart at steps 1, 2, 6, 18 |
|---|---|---|---|
| D-best_s128_seed891775 | 130.9 / 139.4 / 143.8 / 141.6 | 134.9 / 136.4 / 133.3 / 128.6 | 100 / 100, 131 / 100, 144 / 102, 142 / 104 |
| D-best_s128_seed891776 | 132.1 / 136.9 / 140.8 / 142.0 | 133.6 / 140.7 / 135.7 / 129.2 | 104 / 104, 132 / 97, 141 / 103, 142 / 100 |
| L-bil-n_a1_seed891775 | 3.2 / 3.8 / 5.7 / 9.9 | 4.7 / 4.7 / 4.8 / 4.8 | 2 / 2, 3 / 2, 6 / 2, 10 / 2 |
| L-bil-n_a1_seed891776 | 3.6 / 4.6 / 6.7 / 10.9 | 5.1 / 5.2 / 5.1 / 5.1 | 2 / 2, 4 / 2, 7 / 3, 11 / 2 |
| R_a1_seed891775 | 0.9 / 1.1 / 1.5 / 2.5 | 1.6 / 1.6 / 1.6 / 1.6 | 1 / 1, 1 / 1, 2 / 1, 2 / 1 |
| R_a1_seed891776 | 0.9 / 1.1 / 1.4 / 2.5 | 1.3 / 1.3 / 1.3 / 1.3 | 1 / 1, 1 / 1, 1 / 1, 2 / 1 |
| U_a1_seed891775 | 134.5 / 139.2 / 137.1 / 138.7 | 143.2 / 133.1 / 82.3 / 0.2 | 114 / 114, 134 / 116, 137 / 112, 139 / 109 |
| U_a1_seed891776 | 123.4 / 138.3 / 142.6 / 145.1 | 145.0 / 138.6 / 78.0 / 0.5 | 104 / 104, 123 / 101, 143 / 98, 145 / 97 |

Step 1 full equals restart exactly in every cell (max abs difference 0).

## Reading (descriptive; no I-035s status, verdict or budget change)

- **U_a1** (4 hidden units): the decoded across-start spread falls from 89 / 87 deg (k=0) to 33 / 37 (k=4) and 0.1 / 0.2 (k=16), and
  the hidden across-start distance reaches 0.000 / 0.001, while the across-suffix spread stays at 76-90 deg (truth 90). This is
  compatible with suffix dependence and start washout on this panel, not with a near-constant output. It is consistent with the k=16 law
  consistency near 0 deg (sequence and composed word end in the same suffix) next to a truth error near 140 deg. The one-step
  restart error is already 97-122 deg p95 across steps, so the single-step map is inaccurate before any accumulation.
- **D-best_s128**: the across-start spread shrinks only partly (79-91 deg at k=0, 52-54 at k=16; Hamming 16.6 bits across starts vs
  36.3 across suffixes at k=16, seed 75) while the across-suffix spread stays near truth. The one-step restart error is about 100 deg
  p95 at every step, so the error is present on a fresh single step, not only after drift.
- **R_a1**: across-start spreads match truth to numerical precision and across-suffix spreads closely match (within 0.034 deg);
  restart p95 0.57-0.75 deg, full 0.65-2.47 deg.
- **L-bil-n_a1**: spreads closely match truth (across suffixes within 0.087 deg). Full rollout error grows (2 to 10-11 deg by step
  18) while oracle restarts remain accurate (2-3 deg) on ordinary validation operations. The original screen also had errors above
  threshold on derived control operations before any suffix (same_axis k=0 law 11.9 / 12.6 deg, truth_comp 10.3 / 10.7 deg;
  neg_inverse k=0 law 11.9 / 10.4 deg), so accumulation does not explain the whole composition failure.
- These are finite-panel, frozen-checkpoint observations. They do not identify why training reached these maps, and they do not show
  that more updates or another recipe would or would not fix U or D-best.
