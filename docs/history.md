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

## 2026-12-17: G1 on the GB10 – GPU preflight

- **What:** a script (`eval/gpu_preflight.py`) that runs every one of the 17 screening configurations on the GB10
  GPU (PyTorch 2.15.0, CUDA 13.2). For each it first checks the GPU against the CPU reference on one fixed training
  batch (32-bit floats, fast reduced-precision mode off), then measures training speed with the v0.11 optimizer
  settings: AdamW, the warmup schedule, gradient clipping, batch 8 × 512 positions, 5 warm-up + 20 timed updates.
  Four batches stay on the GPU and are reused, so data generation is not timed. The script stops if the GPU
  differs from the CPU by more than 10⁻⁴ or changes a scored answer, or if the final loss, the largest gradient
  norm or the trained weights are not finite. Raw numbers: `docs/results/g1-gpu-preflight-2026-12-17.json`.
- **Result, GPU vs CPU:** largest difference 1.4–1.8 × 10⁻⁶ in every configuration; all scored answers identical
  (51 of 51 in the key arm, 8 of 8 in the time arm). That is ordinary float rounding.
- **Result, speed** (GPU and CPU otherwise idle): the attention-only models (T0, T1) run at about 80 updates per
  second, the memory models at 5.2–10.5, because the reference memory runs step by step in Python (A0, D0, D1,
  D0-L, D1-L about 5.3; L16-L 8.3; M0 and M0-d about 10.4). One screening run (977 updates) takes 0.2 minutes for
  T0/T1 and 1.6–3.1 minutes for the memory models: **all 17 configurations together about 34 minutes** of
  training, plus evaluation. Peak memory is about 350 MB per run (the whole training step including warm-up and the final checks, not
  the state alone).
- **What went wrong on the way:**
  - a first run shared the machine with a large CPU build and was up to twice as slow for some models; it is not
    used;
  - the first script version recorded errors without stopping (found in review) and used a constant learning
    rate instead of the warmup schedule; both fixed;
  - the first BF16 attempt failed on a write into the FP32 state. The screening uses FP32 as planned.
    The separate BF16 fix follows below.
- **Consequence:** the G2a screening fits easily into one evening. A faster memory scan is not needed for the
  pilot. Next: the training script.

---

## 2026-12-17 – BF16 projections with FP32 memory

The GB10 preflight exposed a dtype mismatch when a BF16 projection wrote into the FP32 memory buffer.
On the CPU all 13 memory configurations failed. Casting only the writes exposed the same error on query
reads. Casting both made the model run, but L16-L still rounded its matrix product inside the recurrence.

Commit `16038f2` converts each projected result to its destination dtype and disables autocast during the
scan. All 17 configurations passed the CPU BF16 forward and backward checks. For every memory model,
replaying the same writes in FP32 reproduced every state exactly. All 331 CPU tests passed after
integrating the GPU preflight from #2. The CLI keeps FP32 as its default and checks parity in FP32
even when training throughput is measured with BF16.

Each configuration also completed one CPU BF16 AdamW update on the first seed-11 batch of 8 × 512
positions. Loss, gradient norm, updated weights and the subsequent FP32 loss were finite.

G2a stays in FP32. BF16 training was only smoke-checked (finite loss, gradients and weights; it is not a
numerical comparison against the FP32 model). The CUDA-vs-CPU parity test always runs in FP32.

**GB10 check (after review):** the GPU preflight with both precisions passed all checks in all 17 configurations
(`99469e9`). BF16 makes the attention-only models T0/T1 about 1.5× faster (about 120 instead of 80 updates per
second), but the memory models gain at most 5% (5.3–10.8 updates per second), because their step-by-step memory
scan stays in FP32 and dominates. Since the memory models set the screening time, BF16 would save almost nothing
for G2a, so G2a stays in FP32.

---

## 2026-12-17: G1 on the GB10 – memory per sequence

- **What:** a new script, `eval/state_memory.py`, prefills 64 sequences of length 512 on the GPU for each of
  the 17 configurations and measures what stays in memory afterwards: the memory state per block, the
  attention cache (keys, values, positions) per block, and the allocator's own count while the cache is held.
- **Result:** every memory model holds exactly **1024 bytes of state per block**, as the plan budgets. The
  attention cache is 33,024 bytes per block for the windowed models (32 positions) and 528,384 bytes for the
  full-context baseline T0 (512 positions). Per sequence that is **68,096 bytes** for every memory model,
  66,048 for T1 and 1,056,768 for T0. The allocator count matches the logical size exactly.
  Data: `docs/results/g1-state-memory-2026-12-17.json` (clean rerun on the committed script `56c17ce`, seed 11,
  batch 64, not dirty; a first run with the script still uncommitted gave identical numbers).
- **Consequence:** the memory adds 2,048 bytes per sequence (3%) on top of the windowed attention, and the
  whole cache is 1/15.5 of the full-context cache. The byte budget the comparison depends on holds on the
  real GPU. G1 is complete except the training script.

---

## 2026-12-17 – G2a training and screening driver

- Added resumable FP32 training, the seed-11 manifest hashes, paired evaluation,
  validation-based budget selection and a separate decision command in `07dc0d3`.
  See [Running the screening](screening.md).
- CPU checks passed for all 390 tests. A full T0 A-T run to update 978 matched
  a restart at 977 bit for bit, including the optimizer, scheduler, sampler and RNG.
  A one-update exercise ran the complete 17-configuration matrix with four
  histories per cell. These checks test the code. They do not measure G2a quality.
- The full GB10 screening and its evaluation throughput remain unmeasured.

---

## Next

- Run the seed-11 screening on the GB10 and inspect the chapter 6 controls for each arm.
