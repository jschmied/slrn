# X4-R (I-034b) pre-lock receipts, runner 2623097

Formal pre-lock runs of `slrn/ec6_x4r.py` at `2623097`, before any pilot or confirmation run.
Plan: `docs/plan/x4r-i034b-plan.md`.

| file | seed | result |
|---|---|---|
| `calibrate-891693-2623097.json` | 891693 | `calibration_ok`, core binding verified, real-core downstream ok, reserved confirmation seeds not accessed |
| `project-891694-2623097.json` | 891694 | pilot 6.05 ms/step on GB10, about 20.4 GPU-min worst case to 100k steps (50-step extrapolation, reporting only, not a cap), peak CUDA about 44 MB incremental |

Pre-priced confirmation menus (8 seeds, run plus standalone verify): A 267–510 min, B 163–304 min, C 115–208 min.

Seed notes: 891611/12 are retired (drawn by tests of the first runner bundle), as are 321001/02; the confirmation block is 891621–28,
whose I-032 Stage-2 cores are 891601–08. Smoke seeds 891681/82. No pilot or confirmation run has started; each
needs its own approval.

`calibrate-891693-2623097.json` (schema `calib.v1`) carries no `code_hashes` field; its runner commit 2623097 is
attested by the run log and the file name.
