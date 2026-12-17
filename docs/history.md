# Project history

What was done, in order, and what came out of it. Newest entry at the bottom. Every step that changes the plan,
the code or a result gets an entry here, in the same commit or right after it. The commit log has the details;
this page has the story.

Each entry: **what** was done, **result**, **consequence** (what changed because of it), and the commits.

---

## 2026-12-17: Plan reviews v0.7 – v0.9 (before the repository existed)

The plan went through three review rounds. Each round recomputed the plan's numbers from scratch (FP64 algebra on
the known basis functions, no model training).

### v0.7: the real basis cannot separate time candidates

- **What:** checked whether hypothesis H2-T (rotating vs. non-rotating basis for time-addressed recall) can
  actually be tested with the models as defined.
- **Result:** the real (non-rotating) exponential basis D0-L cannot tell the candidate time points apart: its
  cross-candidate response ratio is about 1.0. The outcome of H2-T was therefore fixed by algebra before any
  training.
- **Consequence:** suggested adding an established time memory of the same size (Legendre/LMU, model L16-L) as a
  fair comparison. Adopted in v0.8.

### v0.8: the ranking depends on candidate spacing

- **What:** recomputed the cross-candidate interference of L16-L and the rotating model D1-L.
- **Result:** which one is better depends on how far apart the candidate time points are. At a spacing of 32
  steps L16-L interferes less (0.17 vs. 0.43 / 0.52 for the two D1-L frequency permutations). At spacings of
  4–16 steps D1-L is better.
- **Consequence:** the plan must test several spacings, not one. Led to the AT-Spacing test.

### v0.9: numbers reproduced, one design flaw

- **What:** reproduced all numbers in the plan.
- **Result:** all reproduced. But the AT-Spacing test lags sat only one step away from the trained and held-out
  offsets, so they would not test anything new.
- **Consequence:** v0.10 moved them around a fixed anchor (177) and added the AT-RandomNear control.

## 2026-12-17: Repository and plan v0.10

- **What:** created this repository (private), wrote the README, added the German plan v0.10 and an English
  translation split into chapters (`docs/plan/`).
- **Result:** an independent check of the translation found all 277 code lines and 184 table rows identical to
  the German original.
- Commits: `ae9a3c3`, `b04a6d1`, `ea85ca8`, `4e6be19`.

## 2026-12-17: Plan v0.11 – five corrections before coding (G1 review)

- **What:** a review of v0.10 aimed at what the code will need.
- **Result:** five problems:
  1. In the key arm, "N pairs" was a property of the sequence, but a query only sees the pairs written before
     it. Primary results now use only "full-load" cases, where all N pairs come before the first scored query.
  2. The control "clear the memory just before the query" leaks: earlier queries already copied memory content
     into the local window. Replaced by a replay with memory reads switched off from the start.
  3. Without fading, the matrix memory M0 can never beat 50.195% on two-write time questions, because swapping
     the two values gives it the identical state. Added as a fixed swap test with an exact numerical fixture.
  4. The sign of the damping comparison (H-Decay) was written two different ways. Now M0-d − M0 everywhere.
  5. The statistics and the learning-rate schedule were not fully fixed in advance. Now fixed: one shared test
     set across seeds with joint resampling, "precision not reached" as an allowed outcome, warmup 122 updates
     then constant learning rate, budgets in whole updates (977 / 2442), so the short runs are exact prefixes
     of the long ones.
- **Consequence:** v0.11 is the frozen basis for the code.
- Commits: `a84725b`, `37bc905`, `63e8360`.

## 2026-12-17: README in plain words

- **What:** added a short non-technical explanation at the top of the README, where latent reasoning fits
  (later, after the memory pilot), and a correction that entries fade at very different rates.
- Commits: `2073611`, `db5ad79`, `3114a38`.

## 2026-12-17: G1 – CPU reference implementation (PR #1)

- **What:** the reference model (all memory variants), the data generators for both task arms, analytic filter
  references and all mandatory unit tests from chapter 5. CPU only: no training, no GPU.
- **Result, first version (277 tests):** all passed on macOS ARM and on the GB10 (Linux ARM). All 17
  configurations give the same result whether a sequence is processed at once or step by step. A 32,768-step
  stress run stayed finite; the memory without fading (M0) grew to a state size of 1012, the one with fading
  (M0-d) to 62. No write gate came close to saturation (none reached 0.99).
- **Review findings** (code compared against the plan):
  - the key arm never trained on lags 256–511, although the plan asks for them;
  - the memory-off control from v0.11 was missing;
  - smaller: the resume test used a toy model, GPU random state was not saved, the second frequency
    permutation could not be configured, model sizes were hard-coded without a check, padded rows could turn
    into NaN on a GPU, one test could never fail, the filter-table file had no generator script.
- **Result after fixes (305 tests):** all findings fixed; all tests pass on both platforms. The regenerated
  filter tables agree numerically across platforms (largest difference 4·10⁻⁸); byte-identical only on the
  machine that generated them, as expected with different math libraries.
- **Consequence:** merged. G1 on the CPU is done.
- Commits: `36ba4e5`, `e226f26`, `ad74f88`, `a236778`, `9ac0f17`, `2e2c62b`, `7c5de08`, `36e0db6`, merge
  `fd3b433`.

## 2026-12-17: G1 on the GB10 – first GPU preflight

- **What:** a small script (`eval/gpu_preflight.py`) that runs every one of the 17 screening configurations on the
  GB10 GPU (PyTorch 2.15.0, CUDA 13.2). For each it checks the GPU against the CPU reference on one fixed training
  batch (32-bit floats, fast reduced-precision mode off) and measures training speed with the real optimizer
  settings (batch 8 × 512 positions, 5 warm-up + 20 timed updates). Raw numbers:
  `docs/results/g1-gpu-preflight-2026-12-17.json`.
- **Result, GPU vs CPU:** largest difference 1.4–1.8 × 10⁻⁶ in every configuration; all scored answers identical
  (51 of 51 in the key arm, 8 of 8 in the time arm). That is ordinary float rounding.
- **Result, speed:** the attention-only models (T0, T1) run at about 80 updates per second. The memory models are
  much slower, 2.6 to 10 updates per second, because the reference memory runs step by step in Python. One
  screening run (977 updates) takes 0.2 minutes for T0/T1 and 1.7–6.2 minutes for the memory models; **all 17
  configurations together about 45 minutes**, far below the plan's rough estimate. Memory use is about 350 MB
  per run.
- **Caveat:** a large CPU build ran at the same time, so the speeds are indicative only (for example A0 ran at
  5.3 updates per second in one arm and 2.6 in the other). The run will be repeated with the GPU and CPU to
  itself before any timing is reported as final.
- **Consequence:** the G2a screening fits easily into one evening. A faster memory scan is not needed for the
  pilot.

---

## Next

- G1 on the GB10: GPU parity with the CPU reference, the actual memory use of the state, and a real
  training-step resume test once the training script exists.
- Then G2: the screening runs (seed 11), with the pass/fail rules from chapter 6.
