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
- The GB10 screening was still pending at this point.

---

## 2026-12-17 – G2a on the GB10

The [screening driver](screening.md) ran the frozen v0.11 protocol at `802468a`
in FP32 with seed 11, 8 × 512 positions per update and 1,000 histories per
evaluation cell. **A-K passed the control checks. A-T stopped after both
controls missed the validation threshold.** This single-seed screen gives
descriptive results only.

Receipts: `docs/results/g2a-2026-12-17/` (decision output and per-run summary).

### A-K – controls passed, spectral models near chance

At 977 updates, validation at N=16 gave 98.675% for T0 far and 99.875% for
T1 near. All seven configurations ran at that budget. On A-Near at N=16,
T0 scored 96.7125% and T1 scored 98.9625%. The largest upper 95% bound
for T1 across the far control cells was 0.80%, below the 1.391% limit.

| A1 far, N=16 | Accuracy | Memory reads disabled |
| --- | ---: | ---: |
| T0 | 98.5125% | — |
| T1 | 0.5500% | — |
| A0 | 0.4750% | 0.4750% |
| D0 | 0.5625% | 0.5625% |
| D1 | 0.5375% | 0.5500% |
| M0 | 92.5375% | 0.3250% |
| M0-d | 64.4625% | 0.4375% |

Each A1 column uses the same 8,000 queries in 1,000 histories. Disabling
reads means replaying from position zero with both memory reads suppressed.
M0 reached K90=16 and K50=32. The H1 difference (D1 minus T0) was
−97.975 percentage points. Both H2-K cells (N=4 and 16) triggered the
floor flag, so the small D1–D0 differences cannot establish a rotation benefit.

### A-T – stopped at validation

| N=4 control | 977 updates | 2,442 updates | Required |
| --- | ---: | ---: | ---: |
| T0 seen | 16.8% | 34.3% | 90% |
| T1 near | 13.0% | 39.1% | 90% |

Both controls reached 100% at N=1 in those respective splits at 2,442
updates. At N=2 they scored 51.1% and 53.5%. At N=4 each history has three
candidate timestamps and a fourth write outside the offset grid. The driver
stopped before training the eight A-T memory configurations. The holdout
remains untouched and there is no H2-T result.

### Exploratory follow-up – A-K signal strength

On CPU, all five memory variants produced exactly 2,040 nonzero writes per
block over the first eight training batches, including 11 writes of value zero.
Gradients reached the write projections, query states and read projections.
At initialization on eight far N=1 histories, the RMS of the read relative
to the local stream was 0.109% and 0.075% in D0's two blocks, compared with
14.4% and 14.2% in M0.

A separate CPU test trained on 1,960 fresh far N=1 histories (245 updates,
seed 11, 256 labels) and evaluated 256 histories with unseen keys. The table
shows how much disabling memory raised the negative log-likelihood (NLL),
in nats per query. N=16 tests transfer to a higher load without retraining.

| Exploratory condition | N=1 | N=16 |
| --- | ---: | ---: |
| D0 | 0.00022 | 0.00026 |
| D0 with 16× read gain | 0.00397 | 0.00453 |
| D0 with matched read gain | 0.12438 | 0.13577 |
| D0 with decay set to one and gain rematched | 0.12249 | 0.12693 |
| D0 with uniform mode weights and gain rematched | 0.64407 | 0.46358 |
| M0 | 0.62666 | 0.55810 |

Each matched condition used 64 separate N=1 histories to match M0's initial
read/local RMS ratio in each block. Gains stayed fixed across training and
loads. Raising the gain made the stored value more influential. Uniform
weights with rematched gain helped further at N=1, yet only 8 of 256
predictions were correct. These comparisons do not isolate a unique cause
or establish reliable retrieval.

### Exploratory follow-up – A-T timestamp selection

Regenerating all 19,536 training histories and 16,000 validation histories
reproduced the reported hashes at both budgets. Every query targeted the
write at the public offset. Each N=4 validation split had exactly 250 queries
per offset. Lag 31 is inside T1's window. With no use of the requested offset,
choosing the most frequent of the three candidate values would give 33.7%
expected accuracy on seen and 33.8% on near, accounting for duplicate values.

A CPU replay of the frozen 2,442-update checkpoints reproduced all four
N=4 validation accuracies exactly and the NLLs within 0.000001 nat. For the
intervention we kept histories with three distinct candidate values, reused
each causal prefix and changed only the requested offset Δ. We asked for
each candidate once.

| Control | Top prediction among candidates | Histories where the prediction changed | All three answers correct |
| --- | ---: | ---: | ---: |
| T0 seen | 94.31% | 172/990 | 0/990 |
| T1 near | 97.09% | 205/986 | 1/986 |

The correct offset raised the target value's log probability relative to
the other two offsets by 0.216 ± 0.011 nat for T0 seen and 0.337 ± 0.009
for T1 near (mean ± standard error across histories). The models usually
ranked a candidate first, yet the three candidates together received only
38.1% and 29.0% of the probability mass on average. The requested offset
influenced the scores but rarely changed the winner. This test cannot
attribute the failure to the offset projection, attention or final readout.

---

## 2026-12-18 – A-K read gain on the GB10 (exploratory)

**A larger read gain was sufficient for D0 to learn single-key recall in this run.**
At 977 updates it answered 249 of 256 queries correctly with calibrated gain,
one with 16× gain and none with the original gain. With 16 keys the calibrated
model scored 20.3%, compared with 86.0% for M0.

We trained all six conditions **only at N=1** on the same 7,816 fresh far
histories (seed 11, 256 labels, lags 128–255, FP32, 8 × 512 positions per
update). Both checkpoints used the same 256 evaluation histories per load.
At N=1 all query keys were absent from training. N=16 tested **load transfer**
on new histories with eight queries each. Of 2,048 queries, 1,755 used a key
ID that had appeared in training. This study did not test training at N=16.

Each pair below gives **accuracy / memory advantage**. Advantage is negative
log-likelihood (NLL) with memory reads disabled from the start minus ordinary
NLL, in nats per query. Positive values mean memory helped. The last column
measures interference at N=16 after 977 updates.

| Condition | 245, N=1 | 245, N=16 | 977, N=1 | 977, N=16 | Interference (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 | 0.000 / 0.000 | 0.004 / 0.000 | 0.000 / 0.001 | 0.004 / 0.001 | 0.000 |
| M0 | 0.035 / 0.602 | 0.035 / 0.558 | 1.000 / 6.020 | 0.860 / 5.166 | 0.885 |
| x16 | 0.000 / 0.005 | 0.003 / 0.005 | 0.004 / 0.064 | 0.010 / 0.068 | 0.002 |
| matched | 0.012 / 0.137 | 0.008 / 0.136 | 0.973 / 5.727 | 0.203 / 2.398 | 3.430 |
| nodecay | 0.000 / 0.131 | 0.007 / 0.127 | 0.996 / 5.983 | 0.338 / 3.130 | 2.802 |
| uniform | 0.062 / 0.672 | 0.030 / 0.464 | 1.000 / 6.152 | 0.408 / 3.203 | 3.110 |

- **D0** and **M0** used the original architectures. **x16** multiplied
  each D0 block's projected memory read by 16 before residual addition.
- **matched** used fixed D0 gains of 168.537 and 145.000. Before training,
  each block's read RMS divided by local residual RMS at the query was
  matched to M0 on 64 separate N=1 histories. Calibration proceeded in
  block order because the first read affects the second block's input.
- **nodecay** set D0's decay factors to one. **uniform** replaced its learned
  mode weights with 1/16. Each variant recalibrated its own gains once at
  initialization. Gains stayed fixed across updates and evaluation loads.

For **interference**, we subtracted the first query's NLL with only its
target written to memory from its NLL with all 16 writes. The local input
stayed intact. The first query has no earlier reads to affect its attention
cache. The other 15 writes cost the three calibrated variants 2.80–3.43 nats,
versus 0.88 for M0. The comparison measures interference across the whole
memory path. It cannot isolate the write rule. Near-zero cost for the
original D0 accompanies near-chance recall.

This single-seed diagnostic leaves the v0.11 screening decisions unchanged.
It motivates testing a shared gain under mixed loads. The calibrated variants
differ in gain as well as mechanism, and neither A0 nor D1 was tested here.

[Per-cell results](results/g2a-gain-2026-12-18.csv) include unrounded gains,
memory-off replay, standard errors across histories and the first-query NLL
cost of changing only the target write's value by one modulo 256. The GB10
run used `802468a`, PyTorch 2.15.0+cu132 and the standalone `slrn_ablate.py`
(SHA-256 `9d9d718e67cbdb31be22d5c7e2f5f5a41d78f35e31caba5ccfa5089b0e2f31b9`).

---

## 2026-12-18 — A-K read gain v1 approved and calibrated

PR #7 was merged at `384f172`. The [approved rule](ak-read-gain-proposal.md)
uses two shared FP32 constants for A0, D0 and D1. Commit `e9521b8` adds the
post-projection scaling and sequential calibration. Commit `392a83f` records
the [64-history CPU replay](../slrn/ak-read-gain-v1.json).

| Block | M0 reference | D0 before this gain | Gain | FP32 bits | D0 replay |
| --- | ---: | ---: | ---: | --- | ---: |
| 1 | 0.153360036 | 0.000898932 | 170.602508545 | `432a9a3e` | 0.153360041 |
| 2 | 0.142950952 | 0.000934303 | 153.002700806 | `431900b1` | 0.142950953 |

Block 2 was measured with block 1 already scaled. Both ratios passed the
frozen tolerance. An independent replay with the original `802468a` model
and an external multiplier after each memory projection reproduced the
input hash and both gain bit patterns.

Commit `2994231` adds the [eight-condition A-K runner](screening.md),
history checks, paired comparison, replay diagnostics and restart checks.
The targeted CPU suite passed 189 tests, including a one-update matrix on
handcrafted inputs with a test-only validation override. No new screening
histories were generated or inspected. The real disjointness audit, GPU
checks and N=16 comparison remain pending.

---

## 2026-12-18 — Shared gain improved D0 retrieval at 16 writes

The GB10 completed the approved A-K screen at `2a05f66`. All eight arms
used initialization seed 11, data seed 12 and 977 updates each. T0 far
and T1 near passed validation at N=16 on the first budget. The history
audit and device checks passed according to the runner. All reported
leakage deltas were zero.

**Far A1 at N=16** gave D0 2,036 correct answers out of 8,000 (25.450%),
versus 42 (0.525%) for the same architecture trained with unit gains.
The paired difference was **+24.925 percentage points** with a 95%
interval of **[24.025, 25.850]**, reproduced from 1,000 whole histories
with 10,000 bootstrap draws at seed 11. The frozen rule classifies this
as exploratory improvement at load requiring independent confirmation.

D0 fell from 94.9% at one write to 48.0625% at eight (K90=1, K50=4).
At 16 writes its accuracy fell to 0.325% when both reads were disabled.
Keeping only the target write in memory lowered first-query NLL by 2.465
nats for D0 and 0.549 for M0. M0 reached 92.7125% and M0-d 65.3125%
on intact A1 at N=16.

A0 and D1 stayed near chance on far A1 even with one write. Other writes
alone cannot explain that failure. The separate chapter 6 comparisons
gave −92.425 pp for H1 and −48.925 pp on average for H2-K. Neither
comparison triggered a paired floor or ceiling flag. The controls passed
without evidence of a D1 advantage.

[Results and review](results/ak-read-gain-v1-2026-12-18/README.md)
in `9128766` include all loads, paired counts, diagnostic replays and
the limits of the architectural interpretation.

### 2026-12-18 — Single-write diagnosis of the 11/12 checkpoints

The [CPU probe](results/ak-single-write-2026-12-18/README.md) in `b4cf314`
compared A0, D1 and D0 on 512 hand-built cases each. In blocks 1 and 2,
A0 matched-value cosine rose from 0.012/0.001 to 0.401/0.381 when the
key sign was removed offline. Subtracting the key-only term alone had
little effect. For D1, undoing rotation with the true age raised cosine
from 0.130/0.107 to 0.561/0.560. The true age is unavailable to A-K.

Both calculations left projected read/local RMS well below D0. Even D0's
projected read had near-zero cosine with the input value embedding.
The measurements identify where value direction is lost. They do not
establish an accuracy improvement or a model fix. No training or new
screening data were used. The [reproduction script](../eval/single_write_probe.py)
checks the three checkpoint hashes and reproduces all 144 rows on the
original CPU setup. The small CPU tests run without trained weights.

---

## 2026-12-18 — One D0 replication fixed before data generation

Commit `c4dc1c3` fixes initialization 21 and data 22 for an independent
repeat of the D0 gain comparison. The [amendment](ak-read-gain-replication.md)
preserves the eight-arm matrix, original calibration, validation gates
and paired bootstrap at seed 11. The audit now checks the full seed-12
receipt before generating seed-22 histories.

All 127 targeted CPU tests passed, including one-update eight-arm fixtures
for 11/12 and 21/22 and tests for overlap, digest drift and mixed seeds.
These fixtures used hand-built events and a test-only validation override.
The live replication audit and GPU results were pending at that point.

---

## 2026-12-18 — D0 gain reproduced at 16 writes

At initialization 21 and data 22, D0 got 1,904 of 8,000 far A1 queries
right with the shared gain and 24 with unit gain. The paired improvement
was **23.50 percentage points** with a 95% history bootstrap interval of
**[22.525, 24.4375]**. Both validation gates passed at 977 updates.
This meets the rule for one independent D0 replication. The broader G2b
comparison remains open.

The [results and checks](results/ak-read-gain-replication-2026-12-18/README.md)
in `86ef69a` also show where D0 still falls short. Keeping only the
target write in memory lowered its first-query loss by 2.2844 nats on
average, compared with 0.5983 for M0. Even with the target isolated,
D0's loss remained 1.2817 nats higher than M0's.

---

## 2026-12-18 — A-K single-write reads approved and frozen

PR #13 approved the [amendment](ak-single-write-proposal.md).
Commit `a890ea8` implements A0-abs and D1-relative, freezes the
[derivation record](../slrn/ak-single-write-v1.json) and reuses the
v1 gains. Both candidates retain 2,992,992 trainable parameters,
264 static tensor bytes and 1,024 recurrent bytes per block.

All 68 CPU fixture comparisons met the FP32 tolerances. The derivation
reproduced byte for byte locally. The eight original arms matched
`7795574` exactly on a handcrafted length-512 input at both initialization
seeds. The 215 targeted CPU tests included one-update fixtures with
test-only overrides for validation and conditional repeat coverage.
The live audits, GPU checks and candidate outcomes remain pending.

---

## 2026-12-18 — Neither A-K single-write candidate passed

The [31/32 results](results/ak-single-write-screen-2026-12-18/README.md)
in `40b2c28` cover ten arms trained at `f5f647a`. The controls passed
at 977 updates. A0-abs answered 25 of 1,000 far single-write queries
correctly against four for A0. The gain of 2.10 pp [1.10, 3.10] fell
short of three points, and accuracy stayed below 10%. D1-relative
and D1 each got six right, a difference of 0.00 pp [−0.30, 0.30].
Both intervals use the frozen 97.5% paired history bootstrap.

At 16 writes, A0-abs gained 1.00 pp on far A1 and lost 39.70 pp on
A-Near. D0 retained a 23.35 pp advantage over D0-unit on far A1.
The candidate pass list was empty. The frozen rule ends this screen
without a 41/42 repeat or a change to the original arms.

---

## 2026-12-18 — Proposed D0 diagnostic for review

The [proposal](ak-d0-diagnostic-proposal.md) in `d878381` separates
two parts of D0's first-query loss at 21/22. Relative to M0, 1.2817
nats of the gap remained with only the target write active. The other
1.6861 nats came from the difference in competing-write penalties.
Against M0-d the corresponding gaps were 1.0497 and 0.6095 nats.
These are differences of published means.

The plan fixes paired tests of decay, gating, downstream decoding and
each block's contribution to interference. It maps outcomes to separate
research decisions. No diagnostic has run. Execution requires explicit
user approval.

---

## 2026-12-18 — Offline D0 diagnostic ready for replay

The approved [diagnostic](ak-d0-diagnostic.md) in `3c5138f` checks the
original 21/22 receipts and reconstructs the first far A1 query at
N=16. It tests each block's contribution, attenuation, gate allocation
and a fixed linear probe under the [paired decision rules](ak-d0-diagnostic-proposal.md).

The three configuration hashes and both stream hashes reproduced.
The selected 1,000 evaluation and 2,930 fit histories were disjoint.
On CPU fixtures, independent full forwards agreed with the two
single-block substitutions and the raw D0 gate and decay changes.
These checks establish no effect on a trained model.

---

## 2026-12-18 — First D0 replay stopped during metric collection

The GB10 run at `baac641` passed input verification and stopped in
the first D0 batch of 32 histories. The collector tried to stack CUDA
trace summaries with CPU logit margins. No batch completed and there
are no effects to interpret from this attempt.

Commit `abd9536` stacks each group on its own device and transfers
the trace columns together before joining them with the margins on CPU.
A simulated CUDA regression test reproduced the original failure.
CPU fixture records, probe inputs and labels matched the previous
version byte for byte across all three arms.

---

## 2026-12-18 — D0 loses quality both in isolation and under interference

The fresh GB10 replay at `c48a5cb` completed all three arms. The
[results](results/ak-d0-diagnostic-2026-12-18/README.md) in `e9db3ff`
exclude the interrupted attempt. All six baseline means reproduced.
An independent audit of the saved rows matched the 17 decision effects
and their paired bootstrap intervals.

With only the target write active, D0 lost 1.2817 nats to M0 and
1.0497 to M0-d. The other writes added another 1.6861 and 0.6095 nats
to those gaps. Restoring the native read norm removed the benefit of
undamping. The uniform gate retained its benefit at matched norm.
Only block 1 cleared the excess interference threshold against both
matrices. The D0 probe lift was unresolved.

---

## 2026-12-18 — Three D0 follow-ups proposed for review

The [frozen proposal](ak-d0-followup-proposal.md) in `0c825a3` separates
the amplitude recovered by undamping, gate allocation at fixed norm
and a block 1 read cap. Each test must improve intact loss and its
intended component while limiting harm to the other component.

The proposal uses existing 21/22 weights first. Only passing rules would
reach the existing 31/32 weights. No training is proposed. No follow-up
has run.

---

## 2026-12-18 — D0 follow-up replay ready for the first screen

After approval of the [three rules](ak-d0-followup-proposal.md),
`35793c0` added the [two-stage replay](ak-d0-followup.md). Each rule
uses the same pair of native D0 traces. The transfer check requires
the frozen first report hash and repeats the paired decisions before
it can open the second run directory.

CPU fixtures reproduced full forwards and exercised a transfer with
one synthetic survivor. Both original D0 report inventories and both
manifest streams checked out. Live checkpoint results remain pending.

---

## 2026-12-18 — Plan v0.12 adds two possible research directions

The [German plan](experiment-plan-v0.12.de.md) and its
[English chapters](plan/README.md) in `f91020d` retain the v0.11 pilot
and its G1 corrections. [Chapter 9](plan/09-later-experiments.md)
separates Clifford product binding from changing the state transition.
At G3, SIR asks whether a self-supervised objective preserves short-lived
information needed later.

Both are possible additions. Neither is approved. Each requires a new
decision after G2. The supervised A-K/A-T pilot, thresholds, training
configurations and budget remain unchanged.

---

## 2026-12-18 — No D0 read change passed both stages

The GB10 replay at `f3c954c` tested amplitude, allocation and a block 1
cap. The [results](results/ak-d0-followup-2026-12-18/README.md) in
`39981a6` cover both completed stages and the initial interruption
before replay. Only uniform allocation at matched length (B) passed
on 21/22 and advanced to 31/32.

B reduced intact loss by 0.3330 nats on 31/32. The isolated gain was
0.1029 nats with an adjusted interval of [0.0857, 0.1202]. Its lower
bound had to exceed 0.10. The isolated criterion remains unresolved,
so transfer was not demonstrated. All three rules stop here.

---

## 2026-12-18 — Proposed A-T controls for timestamp selection

On the frozen N=4 replay, T0 seen and T1 near usually picked a stored
candidate, yet answered all three requests correctly on just 0/990 and
1/986 histories. The [control proposal](at-redesign-proposal.md) tests
whether applying the public offset to the query's rotary position helps
the model select a value. Keys, visibility and the task stay fixed.

The proposal starts with CPU checks and reserves a new near/seen namespace.
It keeps the 90% validation bar, adds tests that vary only the requested
offset and caps the two proposed controls at 0.10 GPU hours combined.
No training ran for this proposal. The original A-T screen remains stopped,
the holdout stays sealed and H2-T remains unanswered.

---

## 2026-12-18 — Isolated A-T control runner

The [runbook](at-shift-runbook.md) implements the query rotation proposal
from `b813abb` as `at-shift-v1`. Native models retain their original
coordinates. The new CPU stage checks the old failure, rotary geometry,
isolation and stream commitments. A separate dispatcher entry point
limits the two shifted controls to 360 seconds combined or the smaller
remaining allocation. It stops before the scored screen if validation
fails at the cap. This entry records implementation only.

---

## 2026-12-18 — A-T shifted controls stopped at the negative control

The [A-T shifted controls](results/at-shift-2026-12-18/README.md) locked at 977 updates on
`3e5ec2f`. T0 answered every near and seen request correctly and T1
answered every near request correctly. T1 seen at 32 writes scored
8/1,000. Its 1.4% upper bound exceeded the 1.390625% ceiling despite
zero logit change on target edits. **STOP** after one attempt.
The post-hoc chance analysis leaves the decision unchanged.

---

## 2026-12-19 — Preregister one independent A-T confirmation

The 18 December decision amends the [control proposal](at-redesign-proposal.md)
from `469b881` before any v2 data. The v1 post-hoc chance calculation
motivated one pooled accuracy bound over 10,000 T1 seen histories.
Every cell retains the target-edit veto. All positive gates and the
shared 977/2,442 lock remain unchanged. The [v2 runner](at-shift-runbook.md)
uses seed 12 for new streams and weights. Reserve cleanup inside the
360-second cap. No confirmation result yet. Both earlier stops stand.

---

## 2026-12-19 — Add a per-cell excess veto before confirmation

Review of `bbe48dd` found that a synthetic 48/1,000 in one replication
could pass the pooled test with 4/1,000 in every other cell. Before
any v2 data, the [amendment](at-redesign-proposal.md) added an exact
one-sided binomial test at 0.05/10 in each T1 seen cell. The first
stopping count is 11. Keep the pooled bound, row-level edit veto and
all other gates. The synthetic example now stops on the replication.
The v1 result remains STOP.

---

## 2026-12-19 — A-T shifted controls pass the v2 screen

The [seed-12 confirmation](results/at-shift-v2-2026-12-19/README.md)
at `1e17bc6` locked both controls at 977 updates. All positive cells,
interventions and edited-label checks passed. T1 seen scored 46/10,000
with a pooled upper bound of 0.60%. No cell exceeded eight hits and
distant target edits changed no T1 query logit. This closes the shifted
control test only. The native and v1 stops remain in force.

---

## 2026-12-19 — H2-T stage 1 on hand-built CPU histories

The [H2-T amendment](at-h2t-proposal.md) from `93c3a88` specifies a
paired seed-13 screen with a fixed 977-update ceiling. The isolated
model keeps the native memory path and shifts queries in both attention
blocks. The ten configurations passed CPU initialization and attention
parity checks. The eight hybrids also passed target edits and memory
gradient checks. Independent FP64 calculations reproduced the ridge
reads for D0-L, both D1-L permutations and L16-L. This tests the
implementation only. No H2-T data stream, fit or GPU run was started.

---

## 2026-12-19 — Add the H2-T device preflight

The [GB10 preflight](at-h2t-preflight.md) reserves 409,600 training
positions for one synthetic sizing job across all ten configurations.
It checks FP32 parity on the stage 1 fixtures before any updates and
separates training and forward memory peaks. The job has a 120-second
cap including cleanup. Device measurements are pending.

---

## 2026-12-19 — Prepare one guarded H2-T matrix

The GB10 preflight at `3538e3b` passed all ten FP32 comparisons and
charged 409,600 training positions. The [matrix procedure](at-h2t-matrix.md)
budgets 3,922.83 seconds with reserve within a 4,200-second job.
It fixes 977 updates, gates all eight hybrids on the shifted controls
and keeps a single shared D0-L in the paired analysis. The matrix
has no result yet.

---

## 2026-12-19 — H2-T inconclusive at the retrieval floor

The [seed-13 matrix](results/at-h2t-2026-12-19/README.md) at `b01c72a`
completed in one guarded attempt. All controls passed. Each D1-L
permutation scored 12/2,000 on the primary distant histories versus
13/2,000 for the shared D0-L. Both loads met the joint floor rule.
M0 benefited from reads on some distant cells and lost near accuracy
at high load. No hybrid answered both paired distant requests correctly
on any intervention history. The cumulative charge is 76,439,552 A-T
training positions including preflight. There is no H2-T verdict.

## 2026-12-19 — H2-T frozen endpoint diagnostic prepared

The [diagnostic](at-h2t-frozen.md) follows the requested value through
two blocks and into the query margin on 384 matched seen histories per
checkpoint. M0 provides the swap control. Original-only backward passes
measure endpoint gradients. The runner performs zero updates and adds
no training positions. Device execution and interpretation await review.

## 2026-12-19 — Distant value swaps move D1-L logits without new wins

The [frozen diagnostic](results/at-h2t-frozen-2026-12-19/README.md)
found a small signal before gating and further attenuation at the gate.
Both D1-L permutations favored the replacement on most effective swaps.
No spectral model gained a new replacement win. M0 responded strongly to
one value and was invariant to distant swaps within rounding. The run
added zero training positions. H2-T remains inconclusive.

## 2026-12-19 — Fixed read gain preregistered for frozen A-T weights

The [gain diagnostic](at-h2t-gain.md) compares 256× with unity on
the same distant swaps and all eight near loads. The gain comes from
the one-write read scales. New replacement wins, joint wins and near
losses remain separate. This adds no training positions and leaves
H2-T open. Device execution awaits review.

## 2026-12-19 — H2-T closed at G2a as inconclusive

In the [frozen 256× test](results/at-h2t-gain-2026-12-19/README.md),
only D1-L P1 at four writes met the direction rule. Two new replacement
wins yielded one additional edited hit versus unity. No model answered
both versions of any effective swap correctly. Near accuracy fell in
27 of 32 model/load cells and improved in none. The diagnostic added
zero training positions. This H2-T line stops at G2a as
inconclusive. The 245-update check stays deferred. The remaining G2a
budget is **23,584,768 A-T training positions** out of 100,024,320.

## 2026-12-19 — G-C0 CPU reference for complex and quaternion binding

The [reference](../research/clifford/ref.py) starts after the projections
and returns all states and ungated reads. The [CPU tests](../tests/test_clifford_ref.py)
compare explicit products with FP64 real matrix actions. Run
`python -m pytest -q -s tests/test_clifford_ref.py` from the repository root.
The existing pilot and its checkpoint format are unchanged.

Limits fixed before testing with seed 20261218 were 1e−12 and 1e−6 absolute
error for FP64 and FP32 unit products, 1e−12 and 1e−4 for short histories
through 512 steps, and 1e−3 each for peak relative norm drift and Euclidean
trajectory error over 8,192 unit rotations without decay or renormalization.
The trajectory reference applies FP64 matrices to the original FP64 inputs.
FP32 starts from their casts. Each series has eight independent trajectories.

| Left action | Peak drift | Peak error |
| --- | ---: | ---: |
| Repeated | 1.57411e−4 | 2.70812e−4 |
| Changing | 5.12804e−6 | 6.52330e−6 |

All 19 checks passed, including masks, resets, gradients, the fallback
switch and fixed-axis equivalence to two complex blocks. A matched key
removes the isolated binding up to decay and rotation. A wrong key can
preserve the entire norm. The two-write test reconstructs each intact
ungated read as target plus distractor, so norm preservation alone
cannot establish selectivity. Measure those terms separately before
gating and after projection in any CG-K screen. No GPU or training
positions were used. G-C1 needs its own reviewed protocol.

## 2026-12-19 — Proposed CG-K interference and capacity screen

The [proposal](cg-k.md) separates isolated recall from distractor
interference before gating and after projection. It fixes a common
update-245 signal check before completing the memory arms. Ten models
at the pilot length would exceed 40 million positions. The proposed
971 fitting steps plus at most five preflight equivalents per model
cost at most 39,976,960 positions. This is separate from the A-T
ledger. No fitting, data generation or GPU dispatch took place.

## 2026-12-19 — Proposed crossed A-T test on frozen weights

The [proposal](at-h2t-crossed.md) varies both requested lags and
both value orders on each two-write history. It separates the 127
distinct exploratory pairs from the remaining 870 distinct pairs
and retains three equal-value controls. The data audit covered all
six lag pairs. The decision requires four correct full-vocabulary
answers per history and accounts for near costs at every load.
No model was run. The earlier G2a conclusion and budget stand.

## 2026-12-19 — Implement the frozen crossed A-T diagnostic

The [runner](at-h2t-crossed-run.md) checks both committed streams, the
T0 checkpoint and the existing four memory arms. It scores strict and
tolerance-adjusted quartets separately and checks near replay by load
and lag. The CPU audit reproduced 8,000 near and 8,000 seen histories,
including 870 primary and 127 replay quartets with distinct labels.
The three equal-value cases remain integrity controls. These are input
and software checks only. The diagnostic requires zero training positions.

## 2026-12-19 — Implement the CG-K preflight, controls and early signal check

The [three-stage runner](cg-k-run.md) binds seed-52 data to the reviewed
protocol, checks the ten arms against the pilot and G-C0, and stops the
eight memory arms at update 245. The CPU audit reproduced the earlier
receipts through seed 32 and the ordered training digests at 245 and
971. It found ten no-op exchanges. CPU fixtures cover the checkpoint,
control and signal gates. The three jobs together reserve at most
16,187,392 positions including preflight. There is no device result,
training conclusion or post-245 memory run in this change.

## 2026-12-19 — Crossed A-T detects a two-label preference only

On the [frozen cross](results/at-h2t-crossed-2026-12-19/README.md),
D1-L P1 and P2 at 256× won 183 and 59 of 870 primary quartets
against the paired byte. Neither won a quartet against all labels.
Both lost near hits. The diagnostic stops without training or a gain
recommendation.

## 2026-12-19 — The CG-K control failure follows the fitted T0

CG-K v1 stopped before fitting memory arms. In the
[frozen validation cross](results/cg-t0-cross-2026-12-19/README.md),
pilot T0 cleared 98% on both far N=16 streams and CG-K T0 stayed
below 11% on both. The largest difference in target-write rank
appeared in the second block. The comparison cannot separate
initialization, training data and length. No training was added.

## 2026-12-19 — CG-K v2 stops at the memory signal check

Both [CG-K v2 controls](results/cg-k-v2-2026-12-19/README.md) passed
at update 1,220. At 245, C2-0 and Q4-0 each fell below 1% of M0's
median read-to-residual ratio in both blocks on far single writes.
All four memory fits stopped before the primary comparison. V2 charged
14,131,200 positions, leaving 17,709,568 after earlier charges.

## 2026-12-19 — CG-K read-path review points to the first decoder

In the [frozen diagnostic](results/cg-read-path-2026-12-19/README.md),
block 0 lost 28.71 and 22.27 points of cross-key byte accuracy through
the C2-0 and Q4-0 decoders at update 245. Both already lost separation
at initialization. Fixed scaling met its NLL and near-cost criteria,
but neither arm gained an isolated far hit. Decoder review takes
priority. The pilot was not promoted and no training positions were used.

## 2026-12-19 — CG-K decoder loss extends to both blocks

Across 32 new key pairs, the [frozen decoder review](results/cg-decoder-2026-12-19/README.md)
found broad losses in both blocks, including at initialization.
Both primary arms met the width-sensitivity rule. Replacing the
block 0 decoder with its polar factor at matched read norm gained
no far hits over fixed scaling. Fits remain closed. The review used
zero training positions.

## 2026-12-19 — CG-K recovers isolated bytes before the vocabulary head

In the [frozen width test](results/cg-width-2026-12-19/README.md),
both vector arms matched 128/128 far single writes after projection.
The native and scaled heads each scored 1/128. Extending the learned
row space helped under competition, but neither arm beat uniform
gating at width 32 by the required five points. The fixed rule calls
for tracing residual and head alignment before widening. Fits remain
closed and no training positions were used.

## 2026-12-19 — CG-K reads favor the byte but rarely win

The [frozen alignment trace](results/cg-alignment-2026-12-19/README.md)
found a positive byte preference in both scaled vector arms. On 128
isolated far writes the head on their summed reads alone got 3 and 2
right versus 67 for M0. The full models got 1, 1 and 76. M0 had both
a stronger direct preference and greater downstream amplification.
The fixed decision was `local_competition`. The trace spent zero
training positions and left 17,709,568 available.

---

## Next

- Close the current C2-0 and Q4-0 comparison at this budget. Keep M0
  as the reference. Leave training and widening closed.
- Retain native D0, its learned gate and the fixed decoder. Keep G2b
  unchanged and the 41/42 repeat ineligible. A-K training stays closed.
- Keep A-T training, holdout and spacing closed. Reopening H2-T
  requires a distinct, prespecified time-binding question with a
  decision tied to joint distant wins and near costs.
- Keep the single-write failures of A0 and D1 separate from D0's loss
  on the isolated target and the additional cost of competing writes.

## 2026-12-19 — Shared A-K comparison implemented, reusing the v2 controls

- **What:** amended the [shared retrieval proposal](shared-retrieval.md) to reuse the verified v2 T0/T1
  controls (re-scored on fresh seed-82 validation and screening manifests) and implemented S32, the
  archive replay, the paired screens and a four-stage runner ([runbook](shared-retrieval-run.md)).
- **Result:** 119 focused and 1,648 CPU tests pass on the review host. No fit yet.
- **Consequence:** the comparison costs at most 10,076,160 positions and leaves 7,633,408 of the
  approved budget. One seed, exploratory; the decision table is frozen in c3fd1b7.

## 2026-12-19 — Shared retrieval stopped at 245

- The [signal results](results/shared-retrieval-2026-12-19/README.md) at
  288a106 show 74 versus 65 isolated distant full hits for S32 versus M0.
  The mean direct rank gap of 2.0703125 exceeded the frozen limit of 2.
- Both fits ended. Commit c5dce8d freezes a [CPU diagnostic](shared-causal.md)
  to test whether recovered answers track a controlled byte substitution.
  The remaining budget is 15,620,608 positions.

## 2026-12-19 — CPU replay for the stopped shared retrieval pair

- Implemented the [frozen intervention](shared-causal.md) for the
  [update 245 results](results/shared-retrieval-2026-12-19/README.md)
  recorded in ead0909. Synthetic checkpoints test the runner.
- Only a verified original-host report can support an interpretation.
  The intervention consumes zero training positions.

## 2026-12-19 — Recovered answers follow a controlled byte substitution

- The [CPU replay](results/shared-causal-2026-12-19/README.md) at
  bb484ec found 29 qualifying switches among 43 recovered S32
  answers at far/1. Both sites together yielded 49 versus 42 for M0.
- Review a separate functional isolation proposal. The stopped fits
  stay closed and 15,620,608 training positions remain.

## 2026-12-19 — Proposed functional isolation comparison

- Following e1ab2bd, the [separate proposal](functional-isolation.md)
  pairs a fresh S32 fit with verified native 21/22 references. Full
  recall and strict paired switches determine isolation. The exhaustive
  direct rank probe remains descriptive.
- The ceiling is 4,083,712 positions. No fit or dispatch has occurred.

## 2026-12-19 — Implemented the functional isolation study

- Froze the scoring conventions and stage limits in ef9549f.
  The implementation in 41dde43 binds the archived 21/22 arms,
  verifies the seed-22 prefix, and pairs full recall with controlled
  first-query substitutions on seed 92.
- Added the [private runner](functional-isolation-run.md) and CPU
  checks. The canonical audit covers 46,000 fresh histories and
  9,000 paired edits including no-ops. Original-host archive checks
  and all device stages remain pending. No new training charge.

## 2026-12-19 — Functional isolation passed, competition failed

- [S32 and M0](results/functional-isolation-2026-12-19/README.md)
  each switched all 1,000 isolated histories at 977 updates. At 16
  and 32 writes S32 lost 18.34 pp pooled recall and 449 joint switches.
- Closed this comparison at a7cb43a. The 21/22 pair leaves 11,536,896
  positions and does not settle the broader question of shared storage.

## 2026-12-19 — Compared calibrated C2 and delta writes

- Calibrated C2-0 at 47939f2 and froze the gains in c25cb43.
  Added [the comparison with Delta](results/c2-delta-2026-12-19/README.md)
  to test residual writes at M0 state size. Both fits share the same
  training prefix and one functional screen with archived D0 and M0.
- After the first preflight failed, 9f6c57d added relative tolerance
  for scaled reads. Delta gained on near queries but lost 13.96 pp
  against M0 at 32 far writes. C2-0 gained 3.56 pp against D0 there.
  Both preflights and both fits leave 3,451,392 training positions.

## 2026-12-19 — Prepared the low-β and matrix shape comparison

- Added two exploratory fits after [C2 and Delta](results/c2-delta-2026-12-19/README.md).
  Delta-lowbeta starts both learned biases at −ln 9. This changes initial
  write strength and adds a trainable intercept per block. M0-32x8 trades
  value width for key width at the same parameter count and state size.
- Run `python -m slrn.aspect_run` with the original archive and functional
  CPU receipt, the completed C2 run as `--c2-root`, and a fresh private
  output root. Pass the previous stage report digest to fit and screen.
  Preflight plus both 977-update fits reserve 8,044,544 positions.
- All six arms share seed-92 far and near histories at 16, 20, 24, 28
  and 32 writes. The endpoints reuse standard scores. The screen report
  adds the grid, per-block key participation ranks over the public vocabulary
  and write reversal on the first 128 far histories per endpoint. Spectral
  key factors are proxies. Interpret reversal only if the M0 control passes.
  Near targets can benefit from local attention. Device results remain open.

## 2026-12-19 — Prepared a configurable A-K sweep

- At 4588112 the low-start Delta fit had weak far recall, and M0-32x8
  lost to M0 across the far grid. Reversing writes shifted Delta's
  hits toward the other half of the history.
- The [follow-up](results/ak-sweep-2026-12-19/README.md) shares one
  stream across 11 fits and one screen across 12 snapshots and six
  archived arms. It separates initial read strength, key normalization,
  matrix shape, write retention, training duration and seed sensitivity.

## 2026-12-19 — A-K sweep and matched replication

- The [sweep](results/ak-sweep-2026-12-19/README.md) at 17c7341
  selected Delta-b10 on initialization 21. At 32 far writes it gained
  447 hits across 8,000 queries and lost 152 on the older half.
- The [replication](results/ak-replication-2026-12-19/README.md) at
  32ae983 repeated this split on initializations 23 and 24. Mean loss
  improved overall and worsened on query one. Strict first-query
  switch differences remained unresolved. The single wide pair gained
  2.70 points overall with equal hit counts for older writes.
- These screens shared streams 22 and 92. A CPU analysis now compares
  query one with queries two through eight on shared support by write
  age and lag band. It uses only archived unedited predictions.

## 2026-12-19 — Prepared the wide A-K follow-up

- Froze [three matched wide pairs](ak-wide.md) with fresh data and
  balanced randomized edit positions. The primary comparisons include
  older-write accuracy, strict switches and per-position loss.
- The six probes and six fits reserved 24,133,632 positions.

## 2026-12-19 — Wide A-K results on fresh streams

- The [three matched pairs](results/ak-wide-2026-12-19/README.md)
  at 48b2823 gained 2.51 percentage points in accuracy and 4.10
  in strict randomized-slot switches on average. Newer writes
  accounted for 592 of 603 net correct answers gained.
- The older half remained unresolved. An exploratory split found
  42 net losses on writes 1–8 and 53 net gains on writes 9–16.
  The raw query-position trend in loss largely disappeared after
  accounting for write age and lag band.
- All stages passed. The reported balance is 301,184 training positions.

## 2026-12-20 · Frozen A-K follow-up

- Added [two guarded inference stages](ak-frozen.md) for the six archived wide
  fits. Preflight checks the source chain, recurrence and seed-192 score prefix.
- The fresh screen tests accuracy and NLL on the oldest eight writes. It also
  isolates nearby query context and probes half prediction subtraction on
  frozen b10 weights.
- Zero new training positions. Device results and any later fit decision remain open.

## 2026-12-20 · A-K retention confirmation protocol

- Added [three guarded stages](ak-retention.md) for a single trained
  half-subtraction candidate across three matched initializations and streams.
- Reuse the six frozen wide models and the authenticated seed-11 gains.
  One untouched natural sample compares all nine models under preset gates.
- The budget reserves 12,066,816 positions including disposable probes.
  Device results and the resulting retention decision remain open.

## 2026-12-20 · A-K retention results

- The [frozen and trained comparisons](results/ak-retention-2026-12-20/README.md)
  confirmed the b10 deficit on writes 1–8. NLL remained higher than
  M0’s when the target query came first in the constructed order test.
- On seed 195, trained half subtraction improved oldest-write accuracy
  by 1.658 percentage points over b10. It lost 0.719 points overall and
  1.619 points on strict switches. Both retention margins against M0
  also failed. All device stages completed, and the decision is **hold**.
- Keep b10 as the aggregate recall reference and M0 as the oldest-write
  reference. The remaining training budget is 234,368 positions.

## 2026-12-20 · A-K capacity at 32 writes

- The [capacity runner](ak-capacity.md) paired six new 64×16 fits with
  the six archived 32×16 models. On the same frozen 32×16 weights,
  masking 16 later distractors improved b10’s oldest-write gap by
  2.095 percentage points. The mask requires future query knowledge.
- On [16,384 fresh histories](results/ak-capacity-2026-12-20/README.md)
  the oldest b10 minus M0 accuracy gap moved from −2.307 to
  +0.038 points. Wider b10 also improved overall accuracy by
  4.796 points over its own baseline. All ten checks passed.
  The mean oldest gap fell within margin with net hits of −32, +25
  and +24. Relative reduction in M0 errors rose from 32.95% to 55.36%
  overall. The exploratory excess age penalty stayed at 0.659 points.
  Both interventions support load sensitivity. Width also changes the
  projections and calibration, so the role of bytes alone is unresolved.
- **Stop** at this load. The wider state costs 4,096 extra bytes per
  sequence. The result leaves the age effect at higher loads open.
  No hybrid fit was triggered. The remaining budget is 2,432 positions.

## 2026-12-20 · Frozen A-K load protocol

- [Test 64 writes](ak-load64.md) on the same twelve frozen models.
  Replay the first archived seed-196 batch before opening seed 198.
  Compare chronological ranks 1–16 with the earlier 1–8, retain the
  absolute 1–8 cut and report lag and slot balance. Separate detection
  of an oldest-quarter deficit from the practical margins.
- Both stages reserve zero training positions. No new results yet.

## 2026-12-20 · A-K at 64 writes and the frozen split

- The [load and split screens](results/ak-load-split-2026-12-20/README.md)
  ran on `acc09f7` and `c43e696`. At 64 writes and K=64, b10 gained
  3.713 points overall against M0 but lost 2.045 on the oldest quarter
  with +0.10127 nats NLL. Both gaps fall outside the practical margins.
  Keep the earlier stop at 32 writes scoped to that load.
- Both fixed 8+8 splits lost overall against uniform half subtraction at
  both widths and loads. They rescued some additional old answers while
  erasing more hits. Close this split proposal at 2,048 bytes per block.
  Learned specialization remains untested. No training positions spent,
  2,432 left.

## 2026-12-20 · README status

- The README front page still showed the 12-18/19 state (Plan v0.12 options, the replication result).
  Added a current-status section linking the wide, capacity, retention and load/split results, and
  relabelled the replication section as superseded. Docs only, no runs.

## 2026-12-21 · SLRN-Adapter stage 0

- Added the [frozen Qwen dev gate](adapter-stage0.md), pinned snapshots,
  paired fact renderer, isolated full-context scoring and backward-only
  checks for ADD0, GADD and GDELTA.
- Both tokenizer snapshots yielded the same 1,024 dev histories. CPU tests
  exercise a synthetic tiny Qwen2. Pretrained accuracy, strict switches,
  throughput and GPU memory remain unmeasured.
- Start with 0.5B. Only a completed dev gate miss permits 1.5B. No training.

## 2026-12-21 · Revision 5 full-context results

- The [natural-question gate](adapter-stage0-r5-results.md) returned
  `try_1.5` and then `stop_simplify`. Both models missed both 80% floors
  at both loads. The fallback's most common error matched the relation
  and missed the name. No adapter training or pretrained wiring checks.

## 2026-12-21 · Revision 6 exact-stem completion

- [Revision 6](adapter-r6.md) repeats the public two-field record stem
  immediately before the answer. Both tokenizer snapshots preserved the
  revision 5 draws, write positions, write IDs and gaps. Each question
  grew by four tokens. Tests reject altered stem IDs and stale gate evidence.
- This is an easier exact-match ceiling. Start a fresh development gate
  with 0.5B and keep 1.5B conditional. Pretrained results remain open.

## 2026-12-21 · Revision 6 results: stage 0 passes on 1.5B

- [Revision 6 results](adapter-stage0-r6-results.md): 0.5B missed both floors (`try_1.5`); 1.5B met all four
  (N = 16: 86.4% original, 83.0% strict; N = 32: 87.7%, 84.0%) and passed every wiring check, so the gate keeps
  frozen Qwen2.5-1.5B-Instruct (`keep_1.5`). Exact-stem completion on dev data only. No training yet.
- Edits whose same-relation foil precedes the target still switch less often at 0.5B.

## 2026-12-21 · Stage 1 oracle-write screen

- The [stage 1 proposal](adapter-stage1.md) fixes the 1.5B N16 experiment, both
  key fields and foils, four candidates, two matched diagnostics, paired controls
  and stop rules. Frozen lower features are shared across fits. Only the memory
  matrix carries record content to each clean suffix.
- The offline plan fits 118 updates per arm under 500,000 write positions. A
  tiny BF16 CPU check exposed gradient drift under different attention masks.
  Matching the stock suffix mask resolved it without relaxing the tolerance.
- Run the bounded disposable preflight first and reprice from its receipts.
  GB10 measurements, development fits, additional seeds and test remain open.

## 2026-12-21 · Stage 1 preflight timeout

- The first GB10 attempt at `aab4e37` timed out after the offline plan. No
  variant receipt or completion report survived. The stalled phase and cause
  are unknown. No screen fit was admitted.
- [Preflight diagnostics](adapter-stage1.md#diagnosing-an-incomplete-probe)
  now preserve phase and individual update timings through interruption.
  Retry with the same 300-second worker limit on an idle host. Reprice from a
  complete probe before scheduling the screen.

## 2026-12-21 · Stage 1 transfer stall

- The isolated retry at `2cd681e` passed weight verification and CPU load.
  The worker timed out inside the CUDA move before the first arm. The same
  contiguous embedding transferred successfully after a CPU clone.
- [Stage 1](adapter-stage1.md#diagnosing-an-incomplete-probe) now measures
  CPU materialization and CUDA transfer separately in both execution modes.
  A tiny BF16 checkpoint test checks storage independence, exact bits, ties
  and logits. Full GB10 transfer and preflight still need verification.
  Keep the 300-second cap and the separate screen decision.

## 2026-12-21 · Stage 1 results and one 2M development screen

- CPU staging let the third preflight finish. At `f9744d2` all four 500k
  candidates passed leakage checks and missed the recall gates. Each
  achieved zero strict switches. Almost all the improvement in negative
  log likelihood survived shuffling.
- Three candidates improved after midpoint. The [2M amendment](adapter-stage1-2m.md)
  locks one fresh 473-update fit per candidate and compares correct memory
  with shuffled and wrong-key controls at midpoint and finish.
- A clean miss at 2M moves to an addressing diagnostic. The new probe and
  screen remain open. No test or confirmation look.

## 2026-12-21 · Stage 1 at 2M and the addressing diagnostic

- At `538ce5c` all four candidates passed leakage checks and missed the
  recall gates. ADD0, GADD, GDELTA and COMMON had 9, 8, 11 and 16 restricted
  hits in 4,096 questions and zero strict switches each. All improved NLL
  after midpoint. Correct histories beat shuffled ones, but all four
  same-bag wrong-key intervals included zero at both checkpoints.
- The resulting `diagnose_addressing` decision motivates a
  [frozen development diagnostic](adapter-addressing.md). Replay the
  four saved heads, measure slot selection, move only the write key to
  the pre-value position and separately force the target row to check
  the output path. GB10 results remain open. Test and confirmation stay sealed.

## 2026-12-21 · Correcting the interpretation of forced value reads

- At `c0c40db` the frozen diagnostic exactly replayed stock predictions
  across 32 development batches. Moving the write key before the value
  raised matched NLL for all four heads. None met the diagnostic criteria.
- Forcing the positive target row gave restricted NLL near 10 for GADD
  and GDELTA. Inferring a broken read path from this would be premature.
  The intervention matched injection norm but discarded the sign of the
  target coefficient. In original histories that coefficient was negative
  at 4,096 of 4,096 delimiters for GADD and 3,883 for GDELTA. COMMON
  switched from negative to positive at the final token in every question.
- The [polarity follow-up](adapter-addressing.md#polarity-follow-up)
  compares signed and opposite target rows against stock and the original
  positive route for those three frozen heads. No candidate advances.
  The GB10 check remains open. Test and confirmation stay sealed.

## 2026-12-21 · Polarity results and the frozen selection probe

- At `231bef5` signed routing improved binding and matched NLL over stock,
  positive and opposite routing for GADD, GDELTA and COMMON. Restricted
  signed hits on original histories were 42, 61 and 76 of 4,096.
  No valid target coefficient was within 1e−8 of zero. The apparent
  collapse under positive routing depended on sign. Even privileged
  routing left absolute accuracy below 2% for each head.
- The [selection probe](adapter-selection.md) separates linear decoding
  of raw and projected values from decoding the stock matrix and a new
  matrix with supervised slot matching. Its interpretation table is fixed
  before the GB10 run. All decisions remain diagnostic. No candidate
  advances. Test and confirmation stay sealed.

## 2026-12-21 · Selection results and the frozen interference panel

- At `0324fee` the supervised address ranked the target first on
  3,957 of 4,096 development questions. The mean target share of squared
  coefficients was 34.67%. GADD, GDELTA and COMMON decoded the direct
  V row on 3,859, 3,865 and 3,861 questions. The same decoders on the
  additive read scored 1,414, 1,393 and 1,460. All three reached the
  interference row. The stock update's contribution remains unresolved.
- The [interference panel](adapter-interference.md) replays the frozen
  selection scores and compares a chronological unit delta write with
  the same state size and a larger exact quadratic control. GB10 results
  remain open. No candidate advances. Test and confirmation stay sealed.

## 2026-12-21 · Interference results and the frozen write-order panel

- At `d30844a` neither write passed. Delta gained 13.6–14.2 points over
  fixed, with 13.8–14.6% collateral flips. Quadratic gained 31.4–32.1
  points and cleared strict on all heads. Its only failing check was
  collateral at 9.3–10.1%. Delta ranked the target above its same-relation
  competitor on 2,028/2,036 questions when the competitor came first
  and 697/2,060 when it came later.
- The [write-order panel](adapter-write-order.md) reverses the scan over
  identical causal features, tests an order-independent ridge write at
  64 KiB, and adds a centered quadratic control and per-row edit analysis.
  GB10 results remain open. No candidate advances. Test and confirmation
  stay sealed.

## 2026-12-21 · Write order and the frozen shared-address panel

- At `f052861` reversing delta moved the earlier-minus-later same-relation
  accuracy gap from about +52 to −52 points, supporting scan overwrite.
  Contextual ridge and centered reads cleared strict and gain on every
  head. Both missed collateral. The centered upper limits were 6.00%,
  5.72% and 5.33% for GADD, GDELTA and COMMON against a 5% ceiling.
- The [shared-address panel](adapter-stable-address.md) isolates all
  16 pre-value stems with the saved query projection. It retains contextual
  values, compares ridge and additive writes at 64 KiB and audits the old
  routes with crossed addresses and values. GB10 results remain open.
  No candidate advances. Test and confirmation stay sealed.

## 2026-12-21 · Shared ridge results and the frozen-writer model screen

- At `a7fba98`, shared ridge passed the exact-stem dev probe gate for all
  three heads. GADD, GDELTA and COMMON recovered 3,708, 3,731 and 3,725
  answers out of 4,096. Strict switches were 425, 427 and 422 of 512,
  with 100, 79 and 77 collateral flips out of 3,584. Shared additive
  failed strict, collateral and gain over fixed for all three heads.
  Both routes ranked the target first throughout. On older contextual
  ridge flips, changing values alone matched the edited answer more
  frequently than changing coefficients alone.
- The [model screen](adapter-lm-read.md) freezes the writer and trains
  only a delimiter projection through Qwen's vocabulary loss. Separate
  commands cover disposable preflight, three 118-step fits and a frozen
  word-order check conditional on a dual-space pass. Privileged direct
  values are scored only after sealing all model gates. GB10 model
  results remain open. Test and confirmation stay sealed.

## 2026-12-21 · LM binding scores and the frozen rank diagnostic

- At `62f8af0`, GADD, GDELTA and COMMON recovered 33, 27 and 51 of
  4,096 restricted dev answers and 20, 13 and 29 in the full vocabulary.
  No head passed either gate. Every strict result was 0/512. The
  word-order follow-up remains closed.
- The deranged state increased restricted NLL on the same original
  answers by 1.55, 1.48 and 2.02 nats after removing eight collisions.
  This shows sensitivity to assignment. The ten most frequent predictions
  per head accounted for 72–78% of all restricted answers. Even direct
  target values through the saved projections yielded only 39–59 hits.
- The [frozen rank diagnostic](adapter-lm-ranks.md) replays the LM gates,
  measures the two-answer switch in both directions and subtracts a
  fixed calibration-only mean from restricted logits for analysis.
  At `c4ebbbb` centering moved median rank from 116, 122.5 and 92
  to 84, 94 and 71. Correct switches rose from 1715, 1657 and 2016
  to 2120, 2070 and 2398 of 4088. Strict remained 0/512 and collateral
  rose by 5.1–6.1 percentage points. Even centered privileged reads
  recovered just 69, 54 and 69 of 4096 words.
- The [privileged direct fit](adapter-direct-fit.md) crosses projection
  training and evaluation inputs using the two saved original cells
  and three new W fits. GB10 results remain open. Test and confirmation
  stay sealed.

## 2026-12-21 · Direct-fit results: stop at development review

- At `74fcf76` (same tree as the first run of the direct fit), a W trained
  on privileged direct values recovered 56, 51 and 80 of 4,096 restricted
  dev answers on direct input and 42, 37 and 53 on the shared-ridge read,
  against 33, 27 and 51 for the earlier ridge-trained W. Full-vocabulary
  direct top-1 peaked at 53/4,096. Strict stayed 0/512.
- On the ridge read the 512-way NLL gains of 0.099, 0.056 and 0.063 nats
  are mostly lost in the full vocabulary because less probability lands on
  the answer list (geometric mean list mass 15.8→14.8%, 18.7→17.0%,
  19.0→17.8%).
- Training and dev losses were still falling at step 118, so the
  preregistered W-capacity criterion is not met. Stage 1 stops at dev
  review. The next candidate is a fixed longer schedule on the same
  histories before any change to W capacity or the injection. Test and
  confirmation stay sealed.

## 2026-12-21 · Direct-value panel proposal and open questions

The [proposed development panel](adapter-direct-panel.md) starts with
one repeated training batch, then compares depth, initialization, scale
and a nonlinear bridge with a matched linear control. A separate
236-step comparison keeps the existing injection and histories fixed.
The old dev checkpoints establish improvement between 59 and 118.
They leave the slope near the endpoint open. This proposal has no
new results. Test and confirmation stay sealed.

- **Streaming remains open.** The [shared writer](adapter-stable-address.md)
  knows the write locations, exact stems and history length. It builds
  all addresses and performs a batch Cholesky solve. The 64 KiB figure
  covers only the resulting FP32 matrix. An online recursive least
  squares or Woodbury variant must account for evolving addresses,
  any inverse or factors, update work, scratch space, precision drift
  and reset cost. Compare against the batch solution after each prefix.
- **Explicit attention remains open.** Compare ordinary softmax attention
  over the same 128-dimensional keys and values with the same queries,
  frozen readout, controls and scoring. Fix the attention scale before
  evaluation. Two FP32 vectors per record cost 1024 bytes. At 16 records
  (eight relation types) that is 16 KiB, versus 64 KiB for the ridge
  matrix. Payloads tie at 64 records. Ridge uses fewer payload bytes
  above 64. Measure metadata, build and query cost separately. The
  additive matrix and linear probe controls do not supply this baseline.
- **Persistent edits remain open.** The current edit re-encodes the
  changed causal history and rebuilds the memory. Later contextual
  values may also change. Define the allowed edit message, retained
  state and target semantics before testing a replacement without
  history replay. Compare target recovery, collateral changes, bytes
  and latency against a full rebuild.
- **Independent replication remains open.** Selection, interference,
  write-order, shared-address and model diagnostics reused the same
  512 dev histories. The 3708, 3731 and 3725 correct answers out of
  4096 under the supervised probe are exploratory. Lock a protocol
  before replication on fresh histories. Evaluate paraphrase transfer
  separately. Neither follow-up belongs to the direct-value panel.

## 2026-12-21 · Direct-value panel implementation

- The [registered panel](adapter-direct-panel.md) now has a bounded
  runner with the twelve GADD overfit fits and three fixed 236-step
  comparisons. It replays the prior direct baseline before training,
  verifies each cached injection against a stock hook and retains all
  scores. No cell selects a winner. GB10 results remain open.

## 2026-12-21 · Direct-value results and site by scale design

- The [direct-value panel](adapter-direct-panel.md) completed at
  `c130b0b`. All 47 artifacts and 36 paired intervals reproduced.
  Eight small GADD fits reached the memorization and donor thresholds.
  None reached the reassignment threshold. All scored 0/16 strict edits.
- In GADD, GDELTA, COMMON order, full dev hits increased from 39, 28,
  53 to 269, 260, 358 out of 4096 under the longer schedule. The new
  midpoint already improved over the prior endpoint. All three late
  accuracy intervals included zero. Both assignment preferences
  switched correctly on 3312, 3280, 3484 of 4088 changed questions,
  while both exact answers were correct on only 20, 14, 43.
- The [site by scale comparison](adapter-site-scale.md) replays those
  three baselines and adds nine fixed linear fits. It scores the frozen
  endpoints on all 1888 train histories and the same 512 dev histories
  to measure the gap directly. GB10 results for this comparison remain
  open. Test and confirmation stay sealed.

## 2026-12-21 · Site by scale results and fixed H2 ridge comparison

- The [site by scale panel](adapter-site-scale.md) at `dd9891c`
  reproduced all 40 artifact hashes and 60 primary paired contrasts.
  H2 recovered 2151, 2078 and 2544 of 4096 full dev answers in GADD,
  GDELTA and COMMON order. The accuracy interaction favored doubling
  at H by 12.48, 16.77 and 14.26 percentage points more than at M.
  The COMMON NLL interaction interval included zero. GDELTA had 36
  more collateral flips at H2 than H1.
- The [fixed H2 diagnostic](adapter-h2-ridge.md) checks frozen ridge
  substitution before three new ridge fits. It crosses the inputs at
  the same scalar, separates calibration-only norm sensitivity and
  counts earlier ridge flips. GB10 results remain open. No selection.
  Test and confirmation stay sealed.

## 2026-12-21 · H2 ridge results and frozen assignment controls

- The [H2 ridge run](adapter-h2-ridge.md) at `195eaed` completed
  in 268.55 s. All 24 artifacts, 163 replay hashes and 96 paired
  intervals reproduced. In GADD, GDELTA and COMMON order, RR gained
  59, 42 and 82 full dev hits over DR while list NLL worsened. RR
  answered both assignments exactly on 326, 288 and 498 of 4088
  changed questions. Strict edits reached 38, 26 and 70 of 512, with
  443, 499 and 504 collateral flips on 3584 unchanged targets.
- Frozen norm matching added 294, 246 and 254 full hits over DR on
  original dev. The [assignment panel](adapter-h2-assignment.md)
  extends that setting to every control and separates moving frozen
  value rows from re-encoding. GB10 results remain open. No training
  or selection. Test and confirmation stay sealed.

## 2026-12-22 · H2 edit interference and the Stage 1 comparator

- The [assignment run](adapter-h2-assignment.md) at `1cb9446` passed
  the joint permutation tolerance. Hit counts held, though two full
  top IDs and two list top IDs changed between misses. The largest
  absolute list logit change was 0.25. With frozen reassignment the
  full preference for the new answer over the old one remained positive
  across all heads and paths. Matching DR to the direct norm added
  18, 23 and 25 strict edits, alongside 76, 47 and 66 extra collateral
  flips in GADD, GDELTA and COMMON order.
- RR changed 155, 175 and 173 earlier full answers among 1774.
  The [interference panel](adapter-h2-interference.md) separates
  the edited row from subsequent re-encoding and checks one smaller
  ridge penalty with the same frozen projections. GB10 results remain
  open. Test and confirmation stay sealed.
- The external review's **P3 baseline is explicit key/value attention**.
  Stage 1 must eventually beat it on a comparable task and budget.
  The direct known-slot control supplies the correct address externally.
  P3 must retrieve by content. This panel leaves that comparison open.

## 2026-12-22 · H2 interference results and query sensitivity

- The [interference run](adapter-h2-interference.md) at `03bdb96`
  completed in 175.08 seconds. The recount verified 22 artifacts, 516
  replay hashes and 1152 paired intervals. Reducing the ridge penalty
  from 1/16 to 1/64 improved original recall, strict edits and exact
  binding to both assignments. It reduced collateral and earlier flips
  across all nine comparisons in both spaces. Full-vocabulary matched
  direct projection hits rose from 1393, 1276, 1646 to 1789, 1691, 2159
  of 4096 in GADD, GDELTA, COMMON order.
- Replacing just the edited row produced the final top ID on 76–86%
  of earlier full-vocabulary flips and 24–42% of later flips. Restoring
  later contextual rows added 3.60–5.75 percentage points of collateral
  flips in full vocabulary and 4.46–6.25 on the list. Similar contrasts
  between penalties can obscure these within-cell costs. The number of
  lost correct answers also depends on how many answers started correct.
- The [sensitivity panel](adapter-h2-sensitivity.md) compares 1/256
  with 1/64 at equal solver precision. It checks query amplification,
  common initial hits and the same two edit paths. GB10 results and the
  P3 explicit key/value attention comparison remain open. No training
  or selection. Test and confirmation stay sealed.

### Stage 1 · From ridge sensitivity to explicit memory

- At matched solve precision, λ = 1/256 reduced mixing and raised
  worst-direction relative gain. With matched additive norms the
  three heads recovered 2046, 1987 and 2449 full-vocabulary answers
  out of 4096. The zero-penalty endpoint follows from full row rank
  and near-identical queries and target keys.
- [P3](adapter-p3-kv.md) compares hard lookup and calibrated softmax
  (16 KiB each) with ridge (64 KiB) under one cap. It fixes W and
  scale and shares perturbations across readers. GB10 scores remain
  open. Higher loads are a proposal only. No training or selection.
  Test and confirmation remain sealed.

### Stage 1 · Testing capacity after P3

- At 16 facts hard lookup led both alternatives in exact recall,
  strict edits and exact binding. It had zero clean earlier flips.
  Restoring later contextual writes still changed 178, 229 and 188
  full predictions. The directed rotation switched 2359 slots and
  exposed substantially higher log loss for hard lookup.
- The [load study](adapter-p3-load.md) compares 16–128 facts with
  all-row BF16, explicit eviction controls and a known-slot diagnostic.
  A separate 32 KiB comparison makes BF16 KV evict at 96 and 128.

### Stage 1 · Ridge memory at 16–128 facts

**Stop pursuing this frozen ridge reader for exact recall at these
loads.** In the [load study](adapter-p3-load.md) at `3aa8e50`, ridge
cleared none of the five loads. The 64 KiB criterion required a positive
simultaneous lower bound against every capped KV reader at a load.
All 24 one-sided bounds were below zero.

Each load had 1024 development questions. The table counts clean
full-vocabulary hits for COMMON with the direct-fit projection and
H2 scale fixed.

| Facts | FP32 ridge | All-row BF16 hard KV | Known slot | Ridge minus BF16 KV (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 590 | 630 | 631 | −3.9 |
| 32 | 578 | 661 | 661 | −8.1 |
| 64 | 463 | 611 | 611 | −14.5 |
| 96 | 299 | 564 | 564 | −25.9 |
| 128 | 209 | 559 | 561 | −34.2 |

All-row BF16 KV fit through 128 facts and selected the correct slot
on all 5120 clean queries. At 128 facts, ridge got 13 answers right
that BF16 hard lookup missed, while hard lookup got 363 that ridge
missed. The gap grew even though the direct read still got 561 right.

The exploratory **32 KiB** comparison covered only 96 and 128 facts.
The matrix used BF16 and every explicit reader evicted rows. Ridge
scored 297 and 209. It beat FP32 hard KV keeping 32 pairs, but trailed
BF16 hard KV keeping the last 64 (342 and 245) or a uniform sample of
64 (374 and 285). At 128 facts, ridge gained 109 hits on questions
outside the sample but lost 185 on retained positions.

This verdict covers the frozen Stage 1 setup and these development
loads. Above 128 facts even all-row BF16 KV exceeds 64 KiB. Larger
loads, other capacities and other writers remain open. No training
or held-out evaluation. Test and confirmation remain sealed.

### Stage 2 · Native latent communication

Close the frozen ridge route for exact recall at 16–128 facts. Keep
the Stage 1 results above. Explicit all-row BF16 hard KV is the
retrieval reference in every result table going forward.

The [Stage 2 plan](adapter-stage2.md) fixes a single fresh development
screen on frozen Qwen2.5-1.5B. Compare H2 with a late residual bridge,
then add training-only full-context alignment. Hold the retrieved signal
and training budget constant. Require paired improvements and functional
memory controls before moving to multi-fact and paraphrase questions.
Otherwise diagnose write, carry and read-out losses first.

### Stage 2 · Bridge screen at 64 updates

**Diagnose before advancing.** On 256 development histories with
16 facts each, all four readers used the same BF16 hard KV lookup.
KV denotes the frozen Stage 1 COMMON-H2 reference. A learned a new
projection after final RMSNorm (H2). B injected after block 26 and
C added training-only alignment to B. Only A, B and C shared the
64-update training budget.

The [screen](adapter-stage2.md) at `b7d1c94` gave KV 1230, A 206,
B 85 and C 91 full-vocabulary hits out of 2048. The substitution
checks passed. Both late readers trailed A. C gained six hits over
B (+0.293 percentage points), with a simultaneous lower bound of
−0.049 percentage points. The registered clean comparisons failed.

Report SHA256 `2f4cdebe831da0fb575ca8bce1e4c9f85d578e140816cdcc3bccfbe4a744968f`

### Stage 2 · Frozen retrieval and logit trace

The [trace](adapter-stage2-trace.md) at `a0ffafb` reproduced the
screen. All 2048 retrieved slots matched their targets. Using FP32
keys changed no selections. Replacing the stored BF16 values with
their unrounded projections at fixed slots rescued zero A, two B
and zero C misses overall.

On the 1018 questions that only KV answered correctly, another listed
value tied or beat gold on 957 A, 999 B and 998 C outputs. Value
discrimination was the main observed problem. Each late reader also
lacked a strict lead over both space and the strongest listed rival
at injection on 43 of the 57 questions all four answered correctly.
That early projection alone cannot locate a causal failure.

Report SHA256 `3deb2930feaba784396b6b370953260fd146a117987463ed4134fca9dd3dcc2f`

### Stage 2 · Frozen direction, strength and site swaps

The [12-cell swap](adapter-stage2-swap.md) at `8cd2e92` varied
projection direction, per-question relative magnitude and injection
site. At H2, switching from A to KV magnitude added 701 hits with KV
direction (529 to 1230) and 93 with A direction (206 to 299). The
direction × strength interaction was **+608 hits** out of 2048.

Neither factor cleared the 512-hit threshold at both levels of the
other factor. The site comparison was mixed. At block 26, both KV
and A directions with A magnitude tied bypass at zero hits. The
next screen tested training duration and a fixed relative norm at H2.

Report SHA256 `e1cb4903173d8b3a9e155004f4d5c2a9f3f06b1c746d2ea945ec3bce99278097`

### Stage 2 · H2 training with a fixed relative norm

**DEV USE 4, UNCONFIRMED.** The [H2 screen](adapter-stage2-h2.md)
at `507beaa` reused the same 256 development histories. Four fits
used the same 512 training histories for 256 updates each. C denotes
four 64-step cosine cycles and L a single long cosine with the same
summed learning rate. N learned the native projection. F constrained
its relative norm during learning using the frozen KV calibration
median. R applied the constraint to the trained N weights at inference.

Step 256 was primary. Strict counts require correct answers to the
changed question both before and after the edit.

| Reader | Clean hits / 2048 | Top-1 | Strict / 256 |
| --- | ---: | ---: | ---: |
| KV | 1230 | 60.1% | 103 |
| NC256 | 1150 | 56.2% | 100 |
| FC256 | 1487 | 72.6% | 152 |
| RC256 | 1092 | 53.3% | 86 |
| NL256 | 1126 | 55.0% | 96 |
| FL256 | 1462 | 71.4% | 150 |
| RL256 | 1069 | 52.2% | 83 |

NC at step 64 reproduced A exactly. At step 256, F improved clean
hits and cross-entropy over N and R under both schedules. Rescaling
N alone reduced hits. Every row above had at most five hits under
each substitution. FC256 lost 15 of 639 initially correct answers
to unchanged questions about facts written after the edited fact.

This result concerns H2 after final RMSNorm. A matched fixed-norm
residual fit remains open. A fresh, disjoint development draw must
confirm the H2 comparison before it counts toward multi-fact or
paraphrase work. Test and confirmation splits remain sealed.

Report SHA256 `a0e7e350545eecdcc7d9ce78c8c6977f2fb8cec7fed82975cd2cd538f11a090a`

### Stage 2 · Frozen H2 comparison on fresh development histories

**Confirmed diagnostic reference on fresh development data.** The [plan](adapter-stage2-fresh.md)
at `24ce68e` fixed three readers before scoring. The run at `17db574`
used 512 new histories of 16 facts each. Their unordered key sets were
distinct from one another and from 9,584 prior sets. All 4,096 exact-stem
questions retrieved the correct slot. No weights or scales changed.

| Reader | Clean hits / 4096 | Top-1 | Mean CE | Strict / 512 | Later losses / initial hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| FC256 | 2989 | 73.0% | 1.091 | 288 | 45 / 1371 |
| NC256 | 2318 | 56.6% | 1.931 | 177 | 53 / 1071 |
| KV | 2446 | 59.7% | 1.747 | 191 | 50 / 1147 |

Strict requires both answers to the changed question to be correct.
FC256 gained 16.38 percentage points on clean accuracy and 21.68 on
strict accuracy over NC256. Against KV the gains were 13.26 and 18.95
points. The corresponding one-sided lower bounds were 14.62 and 16.21
points against NC256 and 11.33 and 12.50 against KV.

All 12 bounds and 17 checks passed. The analysis used 100,000 shared
bootstrap draws of 256 intact donor pairs with a one-sided tail of
0.05/12. The largest of eight substitution upper bounds was +0.293
points, below the +1 point limit. No reader flipped any of the 1,763
unchanged answers about earlier writes. Of the 1,821 later answers,
FC256 flipped 131, NC256 flipped 182 and KV flipped 195. Among later
answers both readers initially got right, FC256 lost 21 versus NC256's
50 out of 1,036 and 23 versus KV's 41 out of 1,053.

This confirms the two specified FC256 comparisons at H2 after final
RMSNorm for these frozen fits. H2 feeds the output head directly.
It serves only as a diagnostic reference. The architecture must provide
memory before further attention and nonlinear computation. Injection
after block 26 remains open. Test and confirmation splits stayed sealed.

Report SHA256 `fa9f585a8bbe50f18407c56135107f47b866678ed3f38cd1cc60033ffe987dc9`

### Stage 2 · Fixed relative norm before the last two blocks

**Both intermediate readers qualified in the development screen.**
The [registered comparison](adapter-stage2-intermediate.md) at
`54a1921` used 512 new histories, disjoint from 10,096 previous key
sets. All 4,096 exact-stem questions retrieved the correct slot.
L and L-D applied one fixed-relative-norm addition after block 26,
then ran frozen blocks 27 and 28. Each trained for 256 steps. L-D
also matched a full-context teacher during training. H is the frozen
FC256 diagnostic after final RMSNorm. KV is the Stage 1 reference.

| Reader | Clean / 4096 | Top-1 | NLL (nats) | Strict / 512 | Later losses / initial hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 3063 | 74.8% | 1.215 | 301 | 38 / 1405 |
| L-D | 3095 | 75.6% | 1.235 | 306 | 44 / 1413 |
| H | 3010 | 73.5% | 1.072 | 287 | 37 / 1356 |
| KV | 2532 | 61.8% | 1.746 | 199 | 46 / 1154 |

All 32 one-sided bounds passed on 100,000 paired resamples. Against
H, lower bounds in percentage points for clean and strict accuracy
were −0.68 and −3.52 for L and +0.20 and −2.54 for L-D, clearing the
−5 and −10 tolerances. Against KV they were +10.57 and +12.70 for L
and +11.45 and +14.06 for L-D. Both improved NLL over KV and had
higher NLL than H. Each substitution produced at most 16 hits.

No reader flipped any of the 1,800 unchanged answers about facts
written before the edited fact. On 1,243 later queries that L-D and
H both initially answered correctly, L-D lost 31 and H lost 29. This triggered
the sole review flag. Seven losses overlapped.

With the final RMSNorm and head applied as a probe after blocks 26,
27 and 28, L's mean gold margin over the strongest other listed value
improved by 7.79, 7.44 and 10.95 logits over bypass. Relative to shuffled
memory, the corresponding differences were 10.92, 11.28 and 15.98.
The final separation was larger. These probes cannot establish which
internal computation produced the gain.

The teacher cost 78.7 of 231.4 GB10 seconds. L-D minus L gained 0.78
points clean and 0.98 strict. Both descriptive 95% intervals included
zero. Teacher benefit remains unresolved. Replication on disjoint
development histories and multi-fact composition remain open. Test
and confirmation splits stayed sealed.

Report SHA256 `2adedfe90b0ba52321f45fe84e09c50eb8f8ba4ce1731312fb1fa6c5affdd01b`

### Stage 2 · Frozen block 26 replication

The [replication](adapter-stage2-replication.md) at `f88b1c5` used 512
new development histories with no overlap in unordered key sets. All
4,096 clean lookups selected the intended slot. The run took 103.5 GB10
seconds with no updates or teacher calls. L was primary.

| Reader | Clean / 4096 | Top-1 | NLL (nats) | Strict / 512 | Later losses / initial hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 3092 | 75.5% | 1.224 | 300 | 40 / 1416 |
| L-D | 3138 | 76.6% | 1.238 | 296 | 47 / 1425 |
| H | 3039 | 74.2% | 1.056 | 291 | 48 / 1388 |
| KV | 2531 | 61.8% | 1.743 | 204 | 58 / 1179 |

Strict requires the changed question correct before and after the edit.
Both frozen readers replicated. All 32 bounds passed on 100,000 paired
resamples. Against H, the clean and strict lower bounds in percentage
points were −0.81 and −4.10 for L and +0.39 and −5.08 for L-D, clearing
the −5 and −10 tolerances. Against KV they were +11.31 and +11.13 for
L and +12.43 and +10.55 for L-D. Both improved NLL over KV, with H
still lowest. Each substitution produced at most 11 hits.

All readers had zero flips on 1,785 unchanged earlier answers. The
screen's L-D versus H warning (31 versus 29 losses on 1,243 shared
initial hits) reversed to 29 versus 31 on 1,258 later questions both
initially answered correctly. Nine losses overlapped. No new flags fired.

L-D minus L gained 1.12 points clean (descriptive 95% interval +0.39
to +1.88) and lost 0.78 strict (−3.13 to +1.56). NLL rose 0.014 nats.
These are the same fitted weights on new histories. The effect of
teacher supervision across independent fits remains open.

For L the normalized probe's gold margin over the strongest other
listed value exceeded its shuffled counterpart by 10.96, 11.36 and
16.00 logits after blocks 26, 27 and 28. The increase was 5.03 logits
(4.89 to 5.18), close to the screen's 5.06. The probe leaves the
mechanism open. L advances to a proposed two-fact comparison. Test
and confirmation splits stayed sealed.

Report SHA256 `3f3de352caa632fb2a722803cb3963223b97d54a172ad82ac3f52f65bebb6aa4`

### Stage 2 · Two-fact equality stopped at the explicit reference

The [composition pilot](adapter-stage2-composition.md) at `0f5acaa`
stopped after the references as planned. It used 128 new development
backgrounds with four assignments each. Both isolated lookups selected
the correct slot on all 128 backgrounds. L recalled 195/256 codes for
A and 192/256 for B, clearing the 154/256 minimum for each role.

With both codes visible as text, the frozen model got 377/512 answers
right (73.6%), below the required 410. Full-vocabulary and forced
predictions agreed on all 512 questions. Mean NLL was 0.607 nats.

| Codes shown | Correct | Mean Yes minus No (logits) |
| --- | ---: | ---: |
| Equal | 121 / 256 | −0.293 |
| Unequal | 256 / 256 | −6.523 |

All 135 errors were false No answers, including seven ties. The model
solved 36/128 complete quartets. In all 128 quartets, both matching
pairs had higher Yes-minus-No margins than either mismatching pair.
The mean interaction was +6.230 logits. This within-quartet ordering
coexisted with a strong preference for No at the decision boundary.

The worker exited normally in 35.2 GB10 seconds with zero updates
and zero teacher calls. The explicit format remains unresolved.
No latent comparison or depth effect was measured on development
data. Test and confirmation splits stayed sealed.

Report SHA256 `9884d26805488e37ec8bcf4735c141ee7f6c604bb3f9b02aecffb5b3ede1f3e7`

### Stage 2 · All six explicit equality formats missed the screen

The [format screen](adapter-stage2-format.md) at `35e04a4` used the
same 128 new training backgrounds for all six forms. Each background
had two matching and two mismatching assignments. Full-vocabulary and
forced predictions agreed on all 3,072 rows. Strict counts backgrounds
with all four answers correct.

| Form | Examples | Correct / 512 | Equal / 256 | Unequal / 256 | Strict / 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Y0 · Yes/No | 0 | 374 | 118 | 256 | 39 |
| S0 · Same/Different | 0 | 422 | 166 | 256 | 62 |
| R0 · reversed question | 0 | 148 | 136 | 12 | 0 |
| Y4 · Yes/No | 4 | 301 | 45 | 256 | 7 |
| S4 · Same/Different | 4 | 309 | 53 | 256 | 10 |
| R4 · reversed question | 4 | 202 | 177 | 25 | 0 |

S0 led at 82.4%. It fell short by 39 total hits, 52 equal hits and
15 strict quartets against the respective gates of 461, 218 and 77. Adding
four balanced examples lost 73 correct answers for Y and 113 for S,
with no gains in either. For all four Y and S forms, both matching
margins exceeded both mismatching margins within every quartet. The
model still answered Different on 90 of 256 equal cases in S0.

Reversing the question from same to different required a Yes/No flip.
The answer changed on 64/512 rows without examples and 83/512 with
examples. Only 37/512 rows were correct in both directions in each
condition. On R0 the model answered No on 380/512 rows, where No
now meant equal.

The GB10 worker exited normally in 46.4 seconds with zero updates
and zero teacher calls. The selection record had no winner. Panel 2
inputs were prepared but stayed unscored. Depth work remains paused.
This screen limits conclusions to these formats on the frozen 1.5B
model. It did not test a latent interface.

Report SHA256 `37c0347325e03cd678587f9ed010817799a33b4ebaa8ea6209e27dc80093b481`

### Stage 2 · Conditional lookup often returned the alias

The [conditional screen](adapter-stage2-conditional.md) at `064d596`
asked for the code in the record named by a red or blue selector.
Each of 128 training backgrounds crossed both selectors with all four
assignments of two code words to the records. Strict requires all
eight predictions correct. Forced scoring compares the two code
logits at the same answer position.

| Prediction | Hits / 1024 | Red / 512 | Blue / 512 | Equal / 512 | Different / 512 | Strict / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full vocabulary | 59 | 38 | 21 | 41 | 18 | 0 |
| Forced | 916 | 447 | 469 | 510 | 406 | 48 |

The full prediction was red 339 times and blue 616 times. Of these
955 color answers, 789 matched the selector and 166 named the other
record. The remaining outputs were 66 candidate codes and three
instances of the token ` The`. Mean NLL was 4.5145 nats.

In a post hoc breakdown by presentation order, all 166 wrong colors
occurred with the selector first. With the selector last, 504/512
answers repeated the selected alias and only eight gave the code.
Each order used different backgrounds.

The forced result also fell short of 922 hits. With differing codes,
switching the selector produced two correct answers on 150/256 pairs
under forced scoring and 0/256 with the full vocabulary. The forced
choice stayed fixed on the other 106 pairs, so suppressing non-code
outputs alone would still leave errors.

The GB10 worker exited normally in 24.7 seconds with zero updates
and zero teacher calls. No gate passed. Validation inputs were prepared
but stayed unscored. No latent read or depth intervention ran.

Report SHA256 `dd92a605505d217ac3972bfc222f40b716723e942bb6bab2f74f9e807efa0508`

### Stage 2 · The final 1.5B completion screen stopped on panel 1

The [completion screen](adapter-stage2-completion.md) at `8f84adf`
extended the assistant prefix to `Answer: The selected record's code word is`.
It used 128 new training backgrounds with eight assignments each.
Strict requires all eight correct. All six gates missed.

| Prediction | Hits / 1024 | Red / 512 | Blue / 512 | Equal / 512 | Different / 512 | Strict / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full vocabulary | 10 | 7 | 3 | 6 | 4 | 0 |
| Forced | 889 | 439 | 450 | 512 | 377 | 30 |

The full prediction was red 464 times and blue 545 times. Of these
1,009 color answers, 951 matched the selector and 58 named the other
record. Eleven answers were candidate codes and four were a
space followed by a quotation mark. Mean NLL was 5.2745 nats.

When the codes differed, switching the selector gave two correct
code answers on 1/256 pairs with the full vocabulary and 121/256
when forced to choose between the codes. The full answer named the
correct color on both sides of 238/256 pairs. On 132 of the 135
forced errors the full answer named the right color, yet the model
ranked the wrong code higher. Editing only the unused code changed
135/512 forced choices.

Both hit totals were below the [previous screen](adapter-stage2-conditional.md).
The backgrounds differed, so this comparison cannot isolate the effect
of the prefix. The GB10 worker exited normally in 27.2 seconds with
zero updates and zero teacher calls. Validation stayed unscored.
This ends the registered 1.5B explicit two-fact screens. No latent
composition or depth intervention ran.

Report SHA256 `e6f95f98024fad13c72493a2e49d916067f148b123d4dc94d5027437df0b3cba`

### Stage 2 · Frozen 3B passed only the forced-choice gate

The [3B text baseline](adapter-stage2-3b.md) at `73c4734` used the
plain `Answer:` prompt on 128 fresh training backgrounds. Each had
eight assignments of selector and payloads. Strict requires all eight
correct. Both hit totals exceeded the [1.5B plain screen](adapter-stage2-conditional.md)
totals of 59 full and 916 forced. Different backgrounds prevent a
paired estimate of the effect of model size.

| Prediction | Hits / 1024 | Red / 512 | Blue / 512 | Equal / 512 | Different / 512 | Strict / 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full vocabulary | 630 | 310 | 320 | 306 | 324 | 14 |
| Forced | 938 | 472 | 466 | 512 | 426 | 67 |

Only forced hits cleared the required 922. Full predictions missed
922 overall, 436 each for red, blue and differing codes, and 77
strict backgrounds. The model gave 678 candidate codes, 331 colors
and 15 other tokens. Mean NLL was 2.797 nats.

For differing codes, both answers across a selector flip were correct
on 85/256 full pairs and 170/256 forced pairs. With the selector first,
forced choices were correct on 49/128 questions targeting the first
payload and 128/128 targeting the second. All 79 failed forced pairs kept
the second code across the flip. With the selector last, forced choices
were correct on 123/128 and 126/128 respectively. The target-position
breakdown is descriptive. Different backgrounds occupied each layout.

The GB10 worker exited normally in 41.1 seconds with zero updates
and zero teacher calls. The screen stopped before validation. No 7B
run, reader alignment or latent composition test followed.

Report SHA256 `2030acfbec6a704932ae8dc28ab1774b76a04a66c473c472c7f0bfc2bfe8a68b`

### Stage 2 · Block 26 retained an edit advantage through 32 rows

The [single-fact comparison](adapter-stage2-single-fact.md) at `4990d39`
used the frozen 1.5B model on 256 new development histories. At each
load, the same eight queries addressed one explicit BF16 bank. L injected
after block 26 and KV after final RMSNorm. Both found the right slot
on all 2,048 queries at every load. Each edit rebuilt the causal values.

First strict requires correct answers at A and B on the edited key.
Full sequence requires A, B, C and the return to A. Counts are L / KV.
The last two columns give L minus KV in percentage points with the
one-sided lower bound in parentheses, adjusted across six comparisons.

| Rows | Original / 2048 | First strict / 256 | Full sequence / 256 | First difference | Full difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1536 / 1260 | 144 / 104 | 114 / 76 | +15.63 (+7.81) | +14.84 (+7.03) |
| 32 | 1517 / 1275 | 141 / 109 | 111 / 73 | +12.50 (+3.52) | +14.84 (+6.25) |
| 64 | 1364 / 1207 | 116 / 95 | 83 / 64 | +8.20 (−0.39) | +7.42 (−0.78) |

Both bounds cleared zero at 16 and 32. The 64-row lead remained
uncertain. From 16 to 64 rows, original accuracy fell 8.40 points for
L and 2.59 for KV. In a descriptive breakdown, L gained 74 correct
answers in the first write quarter and lost 117 in the last, each
out of 512. The larger bank also changed context and positions.

No earlier answer flipped. At 32 rows, among later questions both
readers initially got right, L and KV lost 10 and 8 of 483 from A to C.
From C back to A they lost 11 and 9 of 485 common C hits. Both
differences had descriptive paired 95% intervals spanning zero.
Every restored bank and batch logit digest matched A. The second
flag counts temporary gains that disappeared on return to A.
Across B or C, L lost 24 of its 646 initially correct later answers
at least once and KV lost 22 of 560.

Each reader stored 8, 16 and 32 KiB per history. Warm batch-one CUDA
median reads took 31.0, 30.0 and 34.6 ms for L versus 28.4, 26.2
and 29.8 ms for KV, including L's inline checks. Lookup alone took
about 0.06 ms. The GB10 worker exited normally in 258.4 seconds
with no updates or teacher calls and stopped for review.

Report SHA256 `18a73331522835b53536293735e98dcd05aa0c9fac7acfe0b31a719b3f091068`

### Stage 2 · The 64-row loss followed the retrieved value

The [value and position cross](adapter-stage2-value-position.md) at
`4b14ee9` paired 256 fresh development histories. The frozen 1.5B model
retrieved all 2,048 target slots at both loads without a tie. After
lookup we crossed each actual vector with the same isolated question
at each natural starting position. Each cell gives full-vocabulary
hits out of 2,048. V denotes the value source and P the question position.

| Reader | a V16 P16 | b V64 P16 | c V16 P64 | d V64 P64 |
| --- | ---: | ---: | ---: | ---: |
| L | 1,567 | 1,359 | 1,564 | 1,355 |
| KV | 1,294 | 1,217 | 1,291 | 1,206 |

Positive drops mean fewer hits at 64. V and P average over the other
factor. Q compares the last write quarter's natural drop with the
first's. Intervals use 100,000 paired background resamples adjusted
across twelve contrasts. All estimates are in percentage points.

| Contrast | L | KV |
| --- | ---: | ---: |
| Natural drop a − d | 10.35 [7.03, 13.82] | 4.30 [0.78, 7.76] |
| Value V | 10.18 [6.91, 13.55] | 3.96 [0.46, 7.42] |
| Position P | 0.17 [−0.27, 0.66] | 0.34 [−0.15, 0.83] |
| V − P | 10.01 [6.74, 13.33] | 3.61 [0.05, 7.13] |
| Interaction | −0.05 [−0.83, 0.73] | −0.39 [−1.37, 0.59] |
| Q | 33.59 [24.61, 42.58] | 15.82 [6.25, 25.20] |

The value contribution was larger for both readers, narrowly for KV.
Changing only position still flipped 28 and 33 L predictions and 46
and 35 KV predictions at V16 and V64 respectively. Neither interaction
was resolved. L gained 65 hits in the first write quarter and lost 107
in the last. KV gained 36 and lost 45. Mean vector cosine was 0.710
and mean relative L2 change was 0.782. The result localizes the larger
effect to the retrieved vector. Preceding content and the writer's
own position still varied together.

First-batch diagonal parity and zero versus bypass passed for both
readers. The GB10 worker exited normally in 86.23 seconds with zero
updates and teacher calls and stopped for review.

Report SHA256 `b8ab13075e70777d39f4529a547d74a394a474d73b3bfbc7391b76f65af93b42`

### Stage 2 · Neither two-fact format cleared the frozen text screen

The [text-only search](adapter-stage2-task-search.md) at `744aedc`
ran all four panels in order. Each used 96 fresh development backgrounds
with both presentations of every assignment. Path reversed the two
arrow tables. Compass reversed the two move lines. Each entry gives
forward / reversed hits. Full and forced used the same next-token logits.

| Model | Task | Rows per order | Full | Forced |
| --- | --- | ---: | ---: | ---: |
| 1.5B | Path | 864 | 334 / 121 | 562 / 384 |
| 1.5B | Compass | 384 | 130 / 77 | 202 / 169 |
| 3B | Path | 864 | 690 / 66 | 734 / 453 |
| 3B | Compass | 384 | 10 / 13 | 384 / 370 |

Only 3B compass cleared the forced gates, with 754/768 hits and 83/96
perfect backgrounds. Its 23 full-vocabulary hits were all northwest.
No panel had a perfect full-vocabulary background.

A post hoc check of the 745 other 3B compass predictions found 312
cardinal words, 327 single letters, 96 occurrences of ` nord` and ten
other tokens. Each intended answer appended as one token. All four
answers together received 5.17% mean probability mass. Only the first
token was scored, so partial strings cannot establish the completed
answer. Even a compass pass could reflect lexical concatenation.

On 3B path, reversal cost 631 previously correct answers and gained
seven. Of those losses, 361 became the correct first-hop word and 192
another intermediate. Across all reversed rows, 240 of 252 wrong
intermediates copied the first line of the name table. When that line
was not the requested start, its word appeared more often than the
actual first hop (240 versus 167 in 576 rows).

The GB10 worker exited normally in 75.79 seconds with zero updates or
teacher calls. No format was nominated. The panels were disjoint, so
differences across sizes are descriptive. No memory reader ran.

Report SHA256 `0790781a3a2b2a13ce75bd82a62305e20a424c6cb689e8f97500daf6be1e5c12`

### Stage 2 · Longer compass replies recovered some words but missed the benchmark

The [native continuation diagnostic](adapter-stage2-compass.md) at
`880f15c` scored six greedy IDs at most, including the stop. Each
frozen model saw 96 fresh backgrounds with four targets in both move
orders. The first-token columns use the same initial logits. Forced
ranking never selected a generated token. Each column counts rows
out of 768. Abbreviations were scored separately.

| Size | First full | First forced | Exact word | Abbreviation | Capped |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5B | 205 | 376 | 205 | 0 | 0 |
| 3B | 11 | 754 | 95 | 69 | 4 |

Both missed the 692-word benchmark. Neither got all eight words
right on any background. Vertical-first / horizontal-first exact
hits were 121 / 84 for 1.5B and 56 / 39 for 3B out of 384 per order.
All first-token hits survived. On 1.5B, 328 replies said `diagonal`.

On 3B, 84 of 389 literal off-list prefixes finished as exact words.
They started with ` north` (44/44) or ` south` (40/43). None of the
301 literal single-letter prefixes completed the required word.
Of 69 correct abbreviations, 66 meant northwest. The four capped
replies remain unresolved misses.

Some rejected strings tracked the target. All 105 `s-w` replies
targeted southwest and all 99 `eastnorth` replies targeted northeast.
These post hoc observations add no credit. The strong forced ranking
did not yield reliable native answers in the requested format.
Lexical concatenation remains possible. The panels were disjoint
and cannot isolate a model-size effect.

The GB10 worker exited normally in 225.76 seconds. It made no updates
or teacher calls, ran no memory readers and stopped for review.

Report SHA256 `a7b518e1c095938316a63777a459a0c145f423de3118617f59d7028e36f9930e`

### Stage 2 · Spacing and extra context both reduced the primary reader’s accuracy

The [writer diagnostic](adapter-stage2-writer-position.md) at
`8e1446b` changed the frozen 1.5B writer while keeping the same 16
stored records and the same lookup. A used short histories, B shifted
all positions together, C placed the short tokens at their positions
in the long history and D included all 64 records during writing.
The three readers shared each retrieved vector. All 2,048 lookups
were correct with no ties. Each cell below counts full-vocabulary
hits out of 2,048 across 256 fresh development backgrounds.

| Reader | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| L | 1,526 | 1,521 | 1,463 | 1,351 |
| H | 1,510 | 1,504 | 1,488 | 1,383 |
| KV | 1,253 | 1,262 | 1,206 | 1,193 |

Losses in percentage points with paired intervals adjusted across
21 contrasts follow. P measures A − C and X measures C − D.

| Reader | Total A − D | P | X | X − P |
| --- | ---: | ---: | ---: | ---: |
| L | 8.54 [5.32, 11.77] | 3.08 [0.68, 5.47] | 5.47 [2.39, 8.59] | 2.39 [−2.10, 6.93] |
| H | 6.20 [2.98, 9.38] | 1.07 [−1.22, 3.32] | 5.13 [2.05, 8.30] | 4.05 [−0.29, 8.59] |
| KV | 2.93 [−0.34, 6.20] | 2.29 [−0.44, 5.03] | 0.63 [−2.88, 4.05] | −1.66 [−6.98, 3.66] |

L lost accuracy on both steps. H was diagnostic. Neither reader
resolved which step cost more. KV did not replicate a total loss.
The uniform shift changed 36 L predictions with a net loss of 0.24
[−0.34, 0.88] points. Mean signal cosine was 0.910 for A to C and
0.663 for C to D. Added context includes filler, distractors and
attention normalization. This intervention order cannot isolate
their individual effects.

The average hides a reversal. For L, D gained 58 hits over A in the
first write quarter and lost 118 in the last, each out of 512.
Last minus first quarter loss was 34.38 [24.41, 44.34] points.
The GB10 worker exited normally in 95.04 seconds. Parity and bypass
passed. There were no updates or teacher calls. Stopped for review.

Report SHA256 `5c523607ce2619bc44213145bf00068929f5f03e73d61a0ea2016a05fa822ef4`

### Stage 2 · Independent writes lost recall with all three frozen readers

The [independent writer diagnostic](adapter-stage2-independent-writer.md)
at `e28ef29` held the store at 16 rows and kept retrieval fixed.
A and D wrote the same facts in 16- and 64-record histories. I wrote
each fact alone with the standard header and reset positions. All
2,048 lookups were exact, with no ties. Each hit count is out of 2,048
on 256 fresh development backgrounds. Differences are percentage points
with paired intervals adjusted across 24 contrasts.

| Reader | A | D | I | I − D | I − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 1,564 | 1,358 | 730 | −30.66 [−34.67, −26.71] | −40.72 [−44.24, −37.26] |
| H | 1,550 | 1,408 | 876 | −25.98 [−30.22, −21.78] | −32.91 [−36.62, −29.15] |
| KV | 1,264 | 1,180 | 845 | −16.36 [−20.41, −12.40] | −20.46 [−24.17, −16.60] |

Both first and last quarters lost accuracy against both baselines
for every reader. For L against D, first-quarter loss was 39.65 points
and last-quarter loss was 22.27. The gain changed by +17.38 [6.25,
28.52] points. The deficit narrowed but persisted. Against A the
deficit grew from 30.27 to 42.77 points. A and I had identical
first-row bank bits on every background. Both scored 50 of the 130
first-row questions with L.

Mean cosine on retrieved signals was 0.034 for I with D, 0.147 for
I with A and 0.715 for A with D. In an exploratory check across all
4,096 I rows, the nearest raw cosine neighbor from another background
with a different key had the same value 3,656 times. Restricting
neighbors to the opposite half of the shuffled backgrounds yielded
3,205 matches. These checks used repeated values and gave no extra
hits. Value information survived. The comparison measures compatibility
with frozen readers and leaves performance after refitting open.

The GB10 worker exited normally in 210.60 seconds. Parity, reverse
write order and bypass checks passed. Matched padding and 16 separate
passes made I expensive. There were no updates or teacher calls.
Stopped for review.

Report SHA256 `8a0cedd2c37bd178eeabaf773e2919fe7fde6689ea42912cf125bc7be11d2a1b`

### Stage 2 · A fixed mean correction recovered most of the primary reader’s loss

The [moment diagnostic](adapter-stage2-writer-moments.md) at `cbe7cc2`
used 1,024 unscored rows from 64 separate backgrounds. It sealed global
means and population standard deviations before scoring. Three stems
recurred across panels, with different values. No complete fact recurred.
The writer and readers stayed frozen. Each cell below counts full-vocabulary
hits out of 2,048 on 256 fresh development backgrounds. Retrieval was
exact throughout, with no ties.

A and D wrote the same 16 stored records in short and long histories.
I wrote each record alone. M shifted I to the calibration mean of A.
S also matched coordinate scales. Neither correction used the paired
contextual values from scored backgrounds.

| Reader | A | D | I | M | S |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 1,548 | 1,368 | 781 | 1,297 | 1,277 |
| H | 1,545 | 1,411 | 910 | 1,467 | 1,434 |
| KV | 1,289 | 1,241 | 869 | 944 | 1,247 |

Percentage-point gains with paired intervals adjusted across 96 contrasts
are conditional on this calibration panel.

| Reader | M − I | S − I | S − M |
| --- | ---: | ---: | ---: |
| L | 25.20 [20.95, 29.44] | 24.22 [19.97, 28.56] | −0.98 [−3.27, 1.37] |
| H | 27.20 [23.15, 31.25] | 25.59 [21.58, 29.49] | −1.61 [−3.96, 0.78] |
| KV | 3.66 [−0.68, 7.96] | 18.46 [14.55, 22.71] | 14.79 [11.82, 17.87] |

For L, M recovered 516 of the 767 net hits lost from A to I.
Both M and S cleared the majority-recovery rule overall and in the
first quarter. In the last quarter they gained 144 and 139 hits over
I out of 512, but neither established recovery of more than half the
loss. S remained 13.23 [9.04, 17.33] points below A overall.

H was diagnostic and cleared majority recovery on both corrections
overall and in both endpoint quarters. KV cleared it only with S.
The incremental effect of scaling remained unresolved for L and H.
Scaling changed both direction and magnitude for KV. The experiment
cannot separate those effects or establish parity with contextual writes.

The GB10 worker exited normally in 259.05 seconds. All controls passed.
No weights changed and no teacher ran. Stopped for review.

Report SHA256 `3aec2e3956d478c2325864a4b0d15dd32a2cd7313f8336a079f63879326a8124`

### Stage 2 · Neither frozen model passed the heading and turn screen

The [forced-choice screen](adapter-stage2-forced-choice.md) at `8d8d6b7`
asked each model to apply a turn to a heading and use a randomized
card to give the resulting direction as a letter. Both saw the same
6,144 prompts on 48 new development backgrounds. Heading came first
in order 0. Order 1 swapped only the two reports. A uniform guess
scores 25% in expectation.

| Model | Heading first /3,072 | Turn first /3,072 | Total /6,144 | Accuracy with 95% interval | Cells passed /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5B | 798 | 814 | 1,612 | 26.24% [25.54, 26.95] | 0 |
| 3B | 1,220 | 1,017 | 2,237 | 36.41% [35.09, 37.76] | 4 |

The paired 3B gain was 10.17 percentage points [8.50, 11.87].
Intervals are descriptive, using 100,000 paired draws of whole
backgrounds. Each model needed 5,530 total hits and at least 164/192
in every heading × turn cell in each order, among other checks.
Only north with straight cleared the cell threshold in both orders
for 3B. Neither model got a whole background right.

Swapping the reports changed 454 answers for 1.5B (136 gains, 120
losses) and 684 for 3B (105 gains, 308 losses). Matched hits in both
orders were 678 and 912 out of 3,072. Only 71 and 126 of 768 groups
were correct across all four card assignments and both orders.

An exploratory split helps explain the larger model’s advantage.
With north as the heading or straight as the turn, 3B got 1,827/2,688
right versus 713 for 1.5B. On the other nine combinations 3B got
410/3,456 right versus 899 for 1.5B. For example, 3B missed every
west plus back prompt in both orders. The aggregate gain gives no
evidence of reliable composition across the grid.

Both passes completed in 173.43 seconds total on the GB10. Both
first-batch replays matched. No updates or teacher calls occurred.
This screen tested forced choice only. Neither model qualified for
confirmation. Stopped for review.

Report SHA256 `fce162f4e4374f82fbedb8538dae20f535b5b7c9fcd1ab35ce280c3a418b63cc`

### Stage 2 · Card lookup and turn calculation both missed their thresholds

The [component diagnostic](adapter-stage2-decomposition.md) at `5619fb5`
tested the same 48 fresh development backgrounds at both sizes. Card
lookup (C) supplied the final heading and asked for its assigned letter.
Turn calculation (T) omitted the card and asked for a direction word.
Each task used forced choice among four tokens. Order 0 gave the
direction before the card for C and the heading before the turn for T.
Order 1 reversed the two inputs.

| Model | Task | Order 0 /768 | Order 1 /768 | Total /1,536 | Accuracy with 95% interval | Checks met /65 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1.5B | C | 520 | 657 | 1,177 | 76.63% [75.07, 78.19] | 18 |
| 1.5B | T | 389 | 365 | 754 | 49.09% [47.92, 50.26] | 12 |
| 3B | C | 745 | 593 | 1,338 | 87.11% [85.94, 88.22] | 39 |
| 3B | T | 583 | 615 | 1,198 | 77.99% [77.47, 78.52] | 34 |

Each task required 1,383 total hits and all 65 checks at that size.
The 3B gains were 10.48 percentage points [8.72, 12.24] for C and
28.91 [27.67, 30.21] for T. Descriptive intervals use 100,000 paired
draws of whole backgrounds.

For 3B, moving the card first cost 152 net hits. When the correct
mapping was on the first line, hits fell from 170 to 53 out of 192.
The smaller model gained 137 net hits with the card first.

On T, 3B scored 579/672 with north or straight and 619/864 otherwise.
It got all 768 straight and back turns right. It missed all 96 left
turns from south and all 96 from west. Neither order fixed either error.

The four lowercase direction tokens received 36.91% of next-token
probability on average for 3B. All 1,099 unrestricted tops outside
that set were capitalized direction words. An exploratory check ignoring
case raised unrestricted first-token hits from 308 to 1,210 out of
1,536. No sequences were generated and the forced scores stand.

Neither component cleared the screen at either size. The earlier
combined task used different prompts and backgrounds. Multiplying
the isolated accuracies cannot measure the cost of combining the tasks.

The GB10 worker exited normally in 85.37 seconds total. Both replays
matched. No updates or teacher calls occurred. Stopped for review.

Report SHA256 `97ff252e87b6da2d48fb5e78fd68a8790605ee956c538fa8118ca7d64db8731d`

### Stage 2 · Fitting the readout to independent writes helped, with a cost on contextual writes

The [registered comparison](adapter-stage2-readout-fit.md) at `e22cba6`
ran at `3cc8674` on Qwen2.5-1.5B-Instruct. Each reader kept its frozen
projection (F). Two copies learned from contextual writes (A) or
independent writes (I) for 64 steps each. M shifted I by the difference
between training means. The training and development panels each had
256 fresh backgrounds with disjoint name pools.

Cells give projection/input and count full-vocabulary hits out of
2,048 development questions. L was primary.

| Reader | F/A | F/I | F/M | A/A | A/I | A/M | I/A | I/I | I/M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 1,541 | 752 | 1,215 | 1,627 | 832 | 1,307 | 879 | 1,712 | 929 |
| H | 1,527 | 872 | 1,414 | 1,542 | 724 | 1,442 | 1,309 | 1,624 | 1,425 |
| KV | 1,264 | 808 | 904 | 1,361 | 681 | 1,096 | 1,174 | 1,527 | 1,031 |

L reached 83.59% with I/I versus 59.33% with F/M. The primary gain
was 24.27 percentage points [20.21, 28.37], with 587 gains and 90
losses. I/I beat F/I, F/M and A/I at all three sites overall and
in both the first and last quarters. All nine corresponding interactions
were positive. Against A/A, the overall I/I gain was 4.15 points
[0.44, 8.01] for L, 4.00 [−0.15, 8.06] for H and 8.11 [3.86, 12.41]
for KV. Intervals use 100,000 paired whole-background draws adjusted
for 120 contrasts. They condition on one training panel and seed.

Using the I fit on contextual writes hurt all three readers overall
and in the last quarter. L lost 36.52 points overall [−40.72, −32.12]
and 50.20 in the last quarter [−59.18, −40.82] relative to A/A.
The first-quarter difference was unresolved. An exploratory breakdown
found 54 net gains at slot zero, where both inputs were identical,
and 42 net losses across slots 1–3. A single projection serving both
inputs still needs a direct test of retention on each.

All 4,096 lookups were correct without ties. The six fits took 11.82
seconds in total. The GB10 worker exited normally and the run took
210.78 seconds. No teacher calls occurred. Stopped for review.

Report SHA256 `3dc3a9758957e09af91db4af52bd49d6d5d0cce2c5e24247664d68b41a1fbf54`

### Stage 2 · One readout for both writers missed two retention checks

The [joint readout comparison](adapter-stage2-joint-readout.md) at
`bcbd43c` tested one matrix J without a writer tag against fresh
contextual (A) and independent (I) specialists. Each fit started from
the same frozen projection within its site. Each took 64 steps on
256 fresh training backgrounds. J saw each question twice per writer.
Each specialist saw it four times with its own writer.

L decided the result on 512 fresh development backgrounds. Each row
compares J with the specialist on the same input. Differences, lower
bounds and margins are in percentage points. The one-sided bounds use
100,000 paired whole-background draws with a tail of 0.05/3.

| Input | Questions | Specialist hits | J hits | Difference | Lower bound | Required | Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Contextual | 4,096 | 3,191 | 3,136 | −1.34 | −2.59 | > −3 | Yes |
| Independent | 4,096 | 3,363 | 3,276 | −2.12 | −3.30 | > −3 | No |
| Contextual slots 12–15 | 1,024 | 829 | 750 | −7.71 | −10.16 | > −5 | No |

Both overall checks were required. J missed the independent bound by
0.30 points. On contextual input J gained 112 net hits at slot zero,
where A and I supplied identical signals, and lost 167 across the other
slots. In the last quarter J gained 36 hits and lost 115. On the same
questions scored under both writers, J got 2,706 right both ways versus
2,789 with separate specialists. In the last quarter it got 628 versus
734 right both ways.

L's decision was sealed before H and KV were admitted. Their results
were descriptive. Each overall column counts hits out of 4,096. The
last column counts hits on the 1,024 questions targeting slots 12–15.

| Site | A on A | J on A | I on I | J on I | Both, specialists → J | Late A, specialist → J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H | 3,137 | 3,128 | 3,132 | 3,055 | 2,582 → 2,572 | 829 → 773 |
| KV | 2,734 | 2,735 | 3,006 | 2,759 | 2,279 → 2,133 | 734 → 702 |

Keep the specialists as the reference. This comparison did not establish
retention at the registered margins. J had half the training exposure per
writer, so the result leaves open whether more exposure would recover
the loss. The intervals condition on one training panel and seed.

All 6,144 lookups were correct without ties. The GB10 run completed all
576 updates and 98,304 predictions in 259.46 seconds with no teacher
calls. The worker and launcher exited normally. Stopped for review.

Report SHA256 `b4373f97e8f91055bd12cbc6e46f314e851a669a3407fd9779ff9b898565a579`

### Stage 2 · Paired training retained both overall accuracies and missed the late contextual bound

The [paired readout comparison](adapter-stage2-paired-readout.md) at
`190f9be` trained four L projections from the same frozen start on
256 fresh backgrounds. The contextual (A) and independent (I)
specialists each used one writer. Balanced J used one writer per
question, twice each over four passes. Paired P used both writers
on every question and averaged their losses before one update.
Every fit took 64 steps. P saw 16,384 labels and each other fit
saw 8,192. J and P each used one matrix without a writer tag.

On 512 fresh development backgrounds, P passed both overall checks.
It missed the additional protection for contextual slots 12–15.
Differences are P minus the corresponding specialist in percentage
points. One-sided lower bounds use 100,000 paired whole-background
draws with tail probability 0.05/3.

| Input | Questions | Specialist hits | P hits | Difference | Lower bound | Required | Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Contextual | 4,096 | 3,180 | 3,244 | +1.56 | +0.44 | > −3 | Yes |
| Independent | 4,096 | 3,379 | 3,497 | +2.88 | +1.86 | > −3 | Yes |
| Contextual slots 12–15 | 1,024 | 841 | 791 | −4.88 | −7.13 | > −5 | No |

The contextual gain of 64 hits came from 139 extra hits at slot
zero and 75 fewer across slots 1–15. The writers supplied identical
signals on all 267 slot-zero questions. P gained 33 hits and lost 83
in the last quarter. Its lower bound missed the margin by 2.13 points.
The data leave open whether the true loss exceeds five points.

P and J also faced the same questions on this panel. The last row
counts questions answered correctly under both inputs. All four
comparisons remain descriptive because the late check failed.
The adjusted intervals use tail probability 0.05/8 on each side.

| Measure | J hits | P hits | P − J (pp) | Adjusted interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Contextual | 3,158 | 3,244 | +2.10 | [+1.22, +2.98] |
| Independent | 3,313 | 3,497 | +4.49 | [+3.37, +5.64] |
| Contextual slots 12–15 | 766 | 791 | +2.44 | [+0.78, +4.20] |
| Both inputs correct | 2,775 | 2,952 | +4.32 | [+3.27, +5.40] |

Keep P as the shared candidate and the specialists as references.
P changed both exposure and gradient averaging, so this comparison
cannot isolate their effects. The intervals condition on one training
panel, seed and assignment schedule.

All 6,144 lookups were correct without ties. The GB10 run completed
256 updates, 40,960 label presentations and 32,768 predictions in
221.35 seconds with no teacher calls. L sealed at 220.62 seconds.
Both worker and launcher exited normally. Stopped for review.

Report SHA256 `26cd0309488485b76ce8672dad1761aae29e421de811031c6f16d4737b4d04cc`

### Stage 2 · Two-to-one contextual weighting passed all three retention checks

The [weighted readout comparison](adapter-stage2-weighted-readout.md)
at `154951f` trained four L projections from the same frozen start on
256 fresh backgrounds. A and I were the contextual and independent
specialists. Equal P and weighted W each used a single matrix for both
writers. They saw identical inputs and labels at all 64 updates.
P averaged the two losses equally. W gave contextual loss two thirds
of the weight and independent loss one third.

W was the first shared projection in this series to clear all three
registered margins on a development panel. The 512 fresh backgrounds
supplied eight questions each. Differences are W minus the specialist
in percentage points. The one-sided lower bounds use 100,000 paired
whole-background draws with tail probability 0.05/3.

| Input | Questions | Specialist hits | W hits | Difference | Lower bound | Required |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contextual | 4,096 | 3,236 | 3,303 | +1.64 | +0.56 | > −3 |
| Independent | 4,096 | 3,345 | 3,416 | +1.73 | +0.68 | > −3 |
| Contextual slots 12–15 | 1,024 | 843 | 825 | −1.76 | −3.52 | > −5 |

The late check had the smallest clearance, 1.48 points. W answered
18 fewer late contextual questions correctly than A. Passing this
check establishes retention within the registered margin.

With all three checks met, the four direct comparisons against P
use adjusted intervals with probability 0.05/8 in each tail. The
last row counts questions answered correctly under both inputs.

| Measure | P hits | W hits | W − P (pp) | Adjusted interval (pp) | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Contextual | 3,228 | 3,303 | +1.83 | [+1.07, +2.59] | Gain |
| Independent | 3,470 | 3,416 | −1.32 | [−2.03, −0.61] | Loss |
| Contextual slots 12–15 | 794 | 825 | +3.03 | [+1.37, +4.79] | Gain |
| Both inputs correct | 2,928 | 2,949 | +0.51 | [−0.39, +1.39] | Unresolved |

The contextual advantage over A depended on slot zero. There the
writers supplied identical signals and W got 219 of 249 right versus
102 for A. Those 117 extra hits offset 50 fewer across slots 1–15.
On these 3,847 nonzero questions W recovered 76 hits relative to P
and still trailed A by 1.30 points (descriptive 95% interval
[−2.21, −0.39]). Lower negative log-likelihood (NLL) is better.

| Contextual slots 1–15 | Hits | Accuracy | Mean NLL (nats) |
| --- | ---: | ---: | ---: |
| A | 3,134 | 81.47% | 0.9389 |
| P | 3,008 | 78.19% | 1.1454 |
| W | 3,084 | 80.17% | 1.0377 |

The intervals condition on one training panel and seed. All 6,144
lookups were correct without ties. The GB10 run completed 256 updates,
49,152 label presentations and 32,768 predictions in 225.74 seconds
with no teacher calls. L sealed at 225.08 seconds. Both worker and
launcher exited normally. Shared-readout optimization paused here.

Report SHA256 `84305eccd5d6d5498c891246df255120aeafa45d668a1d55293f35edbdccb5e3`

### Stage 2 · Batched writes matched exactly, but single writes failed parity

The [batched writer comparison](adapter-stage2-batched-writer.md)
at `a98ebe2` replaced 16 history-width value passes with one pass
over 256 independent records padded to the longest record. Keys
kept their separate pass and each bank's address start. The live
reference reproduced the original independent writer and both
readout-fit panels. All 12,288 batched keys and values matched the
reference bit for bit. All 6,144 lookups were correct and untied,
with identical scores, selections and gathered values.

The registered result was **FAIL**. Each row had to meet all three
limits, relative L2 error at most 1%, cosine at least 0.99995 and
maximum absolute component error at most 2% of the largest absolute
reference component. The controls below overlap. Counts are rows
outside one or more limits.

| Comparison | Key failures | Value failures |
| --- | ---: | ---: |
| One 16-record bank vs bulk | 0/768 | 0/768 |
| Ragged banks of 1, 3, 7 and 16 vs bulk | 0/81 | 0/81 |
| Individual writes vs bulk on the first batch of each panel | 768/768 | 185/768 |
| Slot 8 written alone vs bulk in each batch | 48/48 | 11/48 |
| One 17-record bank vs individual writes | 51/51 | 9/51 |

The banks assembled from individual writes kept all 384 selections
correct and untied, yet 90 gathered values exceeded the limits.
Replacing slot 8 left all other rows unchanged and reproduced a
fresh single write exactly. Its key still failed against the original
key in every batch despite an unchanged stem and address start.

Both bulk baselines were compared with the same individual writes.
There was no separate legacy single-record measurement. In 26
slot-8 comparisons the bank and single write had identical input
widths. All 26 bank keys matched bulk bits and all 26 single keys
failed. This points to a dependence on execution shape. The first
operation responsible remained unresolved.

On one GB10 the candidate reduced value and full-write wall time
in all 48 alternating-order pairs. The table gives synchronized
microseconds per record and ratios of summed times, excluding warm-ups.

| Phase | Reference | Batched | Ratio |
| --- | ---: | ---: | ---: |
| Keys | 856.06 | 854.80 | 1.001× |
| Values | 16,245.63 | 1,175.01 | 13.83× |
| Complete write | 17,102.65 | 2,030.73 | 8.42× |

Mean latency per call was 36.515 ms for a 16-record bank, 21.087 ms
for one record and 21.895 ms for a replacement. These timings include
input shape hooks and cover writing only. The run finished in 288.02
seconds with no updates, teacher calls or predictions. Worker and
launcher both exited normally. Stopped for review with gates unchanged.

Report SHA256 `fd046054072b37093dccd72179e5730993c438d96d5e1cd0ec7c9a4fdfdb528e`

### Stage 2 · Fixed tiles restored single-write parity at a cost

The [tiled writer](adapter-stage2-tiled-writer.md) at `ec2b972`
passed both the numerical and exact gates on the GB10. It ran the
decoder linear maps in 512-row tiles and the final maps in 256-row
tiles. The original batched writer's failure stands.

The IW1 screen at address start 773, slot 8 passed with key/value
widths 25/37 in bulk and 24/36 for bank and single writes. The saved
attention comparisons found no differences at the six observed
boundaries in any of 14 blocks. This one case leaves other padding
patterns and attention kernels open.

Across three panels all 12,288 keys and values matched the live
reference bit for bit. All 6,144 lookups were correct and untied,
with identical scores and gathered values. All 36 exact checks had
zero mismatches, including reversed, ragged and wide calls,
replacements, edits and repeats. Individual writes covered the first
batch of each panel (768 records, 384 reassembled lookups), plus a
slot-8 check in each of 48 batches. These checks overlap.

**Keys took 40.5% longer.** The tiled key phase lost every pair.
Values and complete writes were faster in all 48 alternating-order
pairs. Times below are synchronized microseconds per record excluding
warm-ups. Ratios divide summed reference time by summed tiled time.

| Phase | Reference | Tiled | Ratio |
| --- | ---: | ---: | ---: |
| Keys | 855.19 | 1,201.30 | 0.712× |
| Values | 16,291.84 | 1,717.76 | 9.48× |
| Complete write | 17,147.91 | 2,919.86 | 5.87× |

The earlier batched run reached 13.83× for values and 8.42× overall
against its own reference. That comparison is descriptive across
runs. Tiled mean latency was 57.411 ms per 16-record bank, 30.985 ms
per single write and 32.021 ms per replacement. Timings include
instrumentation and cover writing only. The run stopped for review
after 316.39 seconds with no updates, teacher calls or predictions.

Report SHA256 `ee3246944c1d0f88f2f6f5fed29fb6427dba849c50d453472421952e15ca5dc2`

### Stage 2 · V1: Block-26 linear readout L fails on held-out value words

The [V1 held-out value-word check](adapter-stage2-heldout-values.md)
at `17913aa` split the 512 single-token words in `values.txt` into
384 `V_seen` and 128 `V_unseen` (seed 150) and drew 512 fresh train
and 512 fresh dev backgrounds disjoint from the 19,792-set ledger
through `wr1` (20,816 distinct sets). Each dev background had four
`V_seen` and four `V_unseen` queries, one of each per physical
quarter (`2,048` each). Every arm started fresh from `Relative(model, RATIO)`
with zero prior value-word exposure and trained 256 steps (32,768
labels) on independent bulk writes (`I`). `OPEN` train drew all 16
fact slots from `V_seen` only; `CLOSED` drew from all 512 words.
`STOCK` reused the same cached layer-14 post-layernorm features with
zero extra backbone forward passes, projecting via untrained
`layer14.self_attn.v_proj[:128]` minus each arm's split-local train mean.

All six validity preconditions passed (`rc 0`, 185.34 s on GB10):
4,096/4,096 exact untied lookups on train and dev, exact zero bypass
on all four arms, bitwise bulk-vs-`write_alone` parity on dev batch 0
(256/256 rows, max rel L2 `0.0`), shuffled-value collapse (0.05–0.10%),
and `COMMON-CLOSED` competence on `V_unseen` (81.30%).

| Arm | `V_seen` / 2,048 | `V_seen` NLL | `V_unseen` / 2,048 | `V_unseen` NLL | Shuffled / 4,096 | `V_unseen` err in `V_seen` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `COMMON-OPEN` | 1,803 (88.04%) | 0.468 | 61 (2.98%) | 6.178 | 4 (0.10%) | 1,942 / 1,987 (97.7%) |
| `COMMON-CLOSED` | 1,629 (79.54%) | 0.750 | 1,665 (81.30%) | 0.707 | 4 (0.10%) | 262 / 383 (68.4%) |
| `STOCK-OPEN` | 1,976 (96.48%) | 0.283 | 34 (1.66%) | 5.620 | 2 (0.05%) | 1,353 / 2,014 (67.2%) |
| `STOCK-CLOSED` | 1,942 (94.82%) | 0.434 | 1,955 (95.46%) | 0.391 | 4 (0.10%) | 45 / 93 (48.4%) |

The registered result was **FAIL**. Using 100,000 paired whole-background
bootstrap draws (seed 154, linear quantiles, `α = 0.05/2`), `COMMON-OPEN`
scored **2.98%** `[2.25, 3.76]` on `V_unseen` (lower bound 2.25% against
the 30% FAIL cutoff and 60% PASS cutoff), with `Δ_unseen = OPEN − CLOSED`
of **−78.32 pp** `[−80.08, −76.56]` (NLL `+5.470`) and Difference-in-Differences
of **−86.82 pp** `[−89.36, −84.28]`. On `V_seen`, `COMMON-OPEN` gained
**+8.50 pp** `[+6.74, +10.30]` over `COMMON-CLOSED`, and **97.7%**
(1,942/1,987) of its `V_unseen` errors landed inside `V_seen` (only 2
landed on other `V_unseen` words). Per-quarter `COMMON-OPEN` unseen
accuracy stayed flat at 2.54%, 2.93%, 3.91% and 2.54%.

The zero-exposure `STOCK` diagnostic ruled out Stage-1 `COMMON.value`
leakage and showed an even sharper collapse (`1.66%` vs `95.46%`,
`Δ_unseen = −93.80 pp`, `DiD = −95.46 pp`), while untrained `v_proj[:128]`
exceeded `COMMON` by +14–15 pp on closed-set recall. The cross-entropy-trained
block-26 linear readout `W` therefore learned a closed-set classifier onto
its training vocabulary rather than a general open-vocabulary latent
decoder. Per the registered rule: **stop scaling the `L` linear readout
and report**; next direction awaits review.

Report SHA256 `4f045d8ba06b62758c845df857ac45ed1a936e532a22be1fef8787934af53a7e`

### Stage 2 · S1 stopped at the spelling questions

The [word-slot experiment](adapter-stage2-slot-patch.md) at
`141f4c8` stopped at its text screen. Frozen Qwen2.5-1.5B-Instruct
saw 256 distinct single-token words, each under both instructions.
The first-letter question passed. The last-letter and joint checks
missed their floors.

| Text check | Correct | Rate | Lower bound | Floor |
| --- | ---: | ---: | ---: | ---: |
| First letter | 256/256 | 100% | 100% | 80% |
| Last letter | 67/256 | 26.17% | 19.14% | 80% |
| All four answers in a record | 8/128 | 6.25% | 1.56% | 50% |

Both gains over the neutral receiver passed, with lower bounds of
100 and 17.58 percentage points respectively. All five bounds used
100,000 paired resamples of whole records and the registered
one-sided tail of 0.05/15.

All 512 top predictions were letters. Restricting the answers to
the 26 letters recovered no misses. On 77 last-letter questions
the model returned the first letter. Last-letter hits by length
were 41/112, 18/84 and 8/60 for four, five and six letters.
These are descriptive splits on this panel.

The run stopped for review with no updates or teacher calls.
Neither P14 nor P26 ran. Whether a patched word position can
support a later instruction remains untested.

Report SHA256 `c4faf058d113066ac6ea9eb3fb9b69146ff477f3b994c8ca70ff92b1f2feb145`

### Stage 2 · Native latent communication step 1: full-width slot transfer

The [semantic-slot experiment](adapter-stage2-semantic-slot.md) at
`51cdc53` asked whether one full-width residual at the noun position
of a frozen Qwen2.5-1.5B-Instruct prompt carries both the word and
its meaning. The instruction (copy the noun, or pick its category from
four options) follows the slot. There was no training, projection or
compression. 120 nouns in 60 cross-class pairs gave 960 rows.

The text screen passed: copy 480/480, category 470/480 (all ten misses
vehicles), all four answers 230/240 with lower bound 88.33%.

Swaps after blocks 2, 6 and 10 passed for every donor kind. Swaps from
block 14 on missed. Counts are category of 480 and joint of 240; the
lower bounds use 200,000 resamples of whole noun pairs with one-sided
tail 0.05/180.

| Block | M same prompt | C independent record | D displaced | U neutral receiver |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 469 · 229 | 470 · 230 | 470 · 230 | 470 · 230 |
| 6 | 467 · 227 | 460 · 221 | 469 · 229 | 473 · 233 |
| 10 | 439 · 200 | 439 · 199 | 441 · 202 | 462 · 223 |
| 14 | 224 · 35 | 183 · 17 | 223 · 35 | 414 · 176 |
| 18 | 162 · 15 | 139 · 10 | 143 · 11 | 419 · 180 |

Copy stayed at 480/480 through block 18 and fell after that. The
independent record C stayed close to the matched donor M wherever both
passed: −2.50 pp joint at block 6 [−5.00, 0.00], and −0.42 pp at
block 10 [−5.00, +4.58]. These are paired 95% intervals, not
equivalence tests. Displacing the donor by eight tokens (D) cost
nothing measurable at the passing depths.

From block 14 the competing receiver dominates. With identical donor
bytes, the neutral receiver U beat M by 39.58 and 53.54 category
points at blocks 14 and 18. M returned the competing noun's category
198 and 269 times there, against 2 each for U. Both U cells still
missed the 80% category floor (lower bounds 78.75% and 79.58%).
Shifting position IDs alone (G) cost 17–18 category points against
D at those depths, descriptively.

This establishes a frozen full-width route at blocks 2–10 for these
two tasks only. Block 2 is close to a token swap, so block 10 carries
the evidence. The run tested no learned interface, no short standalone
record, no independent donor into a neutral receiver, no K/V injection
and no compression. It used 234 s of the 600 s cap, with no updates
or teacher calls.

Report SHA256 `737b61d0bade33a25240e7eaec33f0e1c287d6c40c5c15b1cc70908248a1f395`

### Stage 2 · Native latent communication step 2: activation reconstruction (Residual vs. K/V vs. CE)

The [activation-reconstruction experiment](adapter-stage2-native-recon.md)
(registered at `3954c11`, implemented at `1518491`, `source_sha256`
`fc6ce492d9822c4329cf00825f23fd34e0333de9252af14733bdaee14b74815a`) tested
whether a frozen-backbone native interface—zero-parameter or learned strictly
by vocabulary-agnostic activation reconstruction (`norm-MSE + (1 − cos)`, zero
`lm_head` cross-entropy)—can transfer a short 9-token standalone SLRN record
(`Entry {number}\nTerm: {noun}`, noun at index 8) into Step 1's neutral `U`
receiver (slot 44) across Step 1's 120 reserved unseen nouns (`960` rows, `60`
cross-class pairs). All learned fits used `256` strictly disjoint unlabelled
nouns (`N_train` × 4 record numbers `200..203` = `1,024` pairs; `0` noun or
token overlap with `N_eval`, labels or `unknown`).

The GB10 run (`rc=0`, `116.64 s` of the `600 s` cap, peak `4.57 GB`
allocated / `5.88 GB` reserved, `0` backbone updates, `0` teacher calls,
`49/49` sealed files verified, independent recount `max float diff = 0.000e+00`)
returned **`PASS`**, with both **`RES-DIRECT`** (0 params) and **`RES-RECON`**
(198,144 CE-free params, 0.77 s fit) clearing all five pre-registered one-sided
`α = 0.05/4` whole-pair bootstrap gates (`200,000` draws, seed `192`).

All five validity preconditions passed:
- Disjoint `N_train` / `N_eval` (`0` overlap) and index-8 short-donor layout
  verified across all `376` nouns.
- `T` text gate: category `470/480` (`97.92%`), copy `480/480` (`100.00%`),
  all-four `230/240` (`95.83%`); neutral `N` scored `120/480` (`25.00%`)
  category and `0/480` copy.
- `ORACLE-U` at block 10: all-four `223/240` (`92.92%`, lower bound `87.50%`
  ≥ `70%`).
- Self-patch identity replay (`N` into `N`): bit-exact on all `15/15` batches
  across `res_10`, `res_14`, `kv_10`, `kv_14`, and `CE-BASELINE` zero bypass.
- Wrong-donor swap controls: `0/240` (`0.00%`) target-gold all-four and
  `0/480` copy on all four primary native arms (`WRONG-RES-DIRECT` category
  `7/480` `1.46%`, `WRONG-RES-RECON` `5/480` `1.04%`, `WRONG-KV-DIRECT-ROPE`
  `14/480` `2.92%`, `WRONG-KV-RECON` `16/480` `3.33%`).

`KV-ORACLE-U` and `ORACLE-U` agreed with `max |diff| = 0.000000` on archived
candidate-only logits (`120` copy / `4` category candidates) as well as
`top_logit`, `lse`, `nll`, and `960/960` `top` and `forced` decisions at both
block 10 and block 14, confirming the layer-index alignment between residual
entry at `L` and pre-RoPE K/V at layers `L..27`.

Primary results at block 10 (`N_eval = 120` unseen nouns; category first, then
copy and all-four; one-sided `α = 0.05/4` lower bounds in parentheses for
primary arms):

| Arm (`L* = 10`) | Params | Category (/480) | Copy (/480) | All-four (/240) | `vs ORACLE-U` (lb) | Fidelity (`cos` / `rel_l2`) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ORACLE-U` / `KV-ORACLE-U` | 0 | 462 (96.25%) | 480 (100.00%) | 223 (92.92%) | — | 1.0000 / 0.0000 | ceiling |
| `RES-DIRECT-44` (desc.) | 0 | 460 (95.83%) | 480 (100.00%) | 220 (91.67%) | −1.25 pp | 0.9702 / 0.2814 | descriptive |
| **`RES-RECON`** | 198,144 | 454 (94.58%, lb 92.08%) | 480 (100.00%, lb 100.00%) | 215 (89.58%, lb 84.58%) | −3.33 pp (−8.33) | 0.9661 / 0.2813 | **PASS** |
| **`RES-DIRECT`** | 0 | 442 (92.08%, lb 88.96%) | 480 (100.00%, lb 100.00%) | 203 (84.58%, lb 78.33%) | −8.33 pp (−12.92) | 0.9619 / 0.3035 | **PASS** |
| `KV-RECON` | 193,536 | 426 (88.75%, lb 85.83%) | 439 (91.46%, lb 88.12%) | 159 (66.25%, lb 58.75%) | −26.67 pp (−35.00) | 0.9401 / 0.3292 | partial |
| `KV-DIRECT-ROPE` | 0 | 419 (87.29%, lb 83.96%) | 433 (90.21%, lb 85.42%) | 148 (61.67%, lb 53.33%) | −31.25 pp (−40.83) | 0.9198 / 0.3810 | partial |
| `CE-BASELINE` (block 26) | 196,608 | 46 (9.58%) | 3 (0.63%) | 0 (0.00%) | −92.92 pp | — | neg. ctrl |

Key paired descriptive 95% intervals at block 10:
- `RES-RECON − CE-BASELINE`: `+89.58 pp [+85.42, +93.33]` all-four (train CE
  dropped `12.3300 → 0.0119` on `N_train`, yet `CE-BASELINE` collapsed to `0.00%`
  all-four and `0.63%` copy on unseen nouns, confirming the closed-set V1
  failure while native block-10 injection clears open-vocabulary transfer).
- `RES-DIRECT − RES-DIRECT-44`: `−7.08 pp [−10.83, −3.75]` all-four (`−3.75 pp`
  category, `0.00 pp` copy), isolating the short-record position/prefix shift;
  `RES-RECON` recovered most of that gap (`−3.33 pp [−7.92, +1.67]` vs. `ORACLE-U`).
- `KV-RECON − RES-RECON`: `−23.33 pp [−30.00, −16.67]` all-four (`−5.83 pp`
  category, `−8.54 pp` copy), despite bit-exact `KV-ORACLE-U == ORACLE-U`
  parity. Whether residual injection wins because blocks `10..27`
  re-contextualize the slot in the receiver's prefix (whereas record-side K/V
  freezes short-record context) remains a hypothesis pending a matched-prefix
  K/V control.

Descriptive block-14 results (`ORACLE-U-14` / `KV-ORACLE-U-14` `86.25%` /
`100.00%` / `73.33%`, `176/240`): `RES-DIRECT-44-14` `67.50%` (`162/240`),
`RES-RECON-14` `49.58%` (`119/240`, `cos 0.9348`, `rel_l2 0.3742`),
`RES-DIRECT-14` `47.08%` (`113/240`, `−20.42 pp [−27.08, −13.75]` vs.
`RES-DIRECT-44-14`), `KV-RECON-14` `32.08%` (`77/240`, `cos 0.9364`,
`rel_l2 0.3386`), and `KV-DIRECT-ROPE-14` `27.50%` (`66/240`). Notably,
`KV-RECON-14` achieved higher activation cosine and lower relative L2 than
`RES-RECON-14` while scoring `−17.50 pp [−26.67, −8.33]` lower on all-four
(`−24.17 pp` copy), underscoring that functional swap-following—not cosine—must
gate native interfaces.

Run-order audit note: `progress.jsonl` records training extraction and all five
fits (lines 10–20, sealed in `fit-seal.json`) before `eval_text_T`/`N` scoring
(line 27+), a documented deviation from Step 1's pre-fit text seal; all fits
consumed strictly disjoint `N_train` data and left the frozen backbone
unchanged (`f148f39a...`). Next steps await review (parametric-knowledge
override probe, next-address / two-hop latent foldback, and multi-slot Step 3).

Report SHA256 `031fad9b95ae658100a5f5e05c8fc9a3b3bc64bb04339890c0800f72d6c36d6c` (`completed.json` `dbebda86edebf32a87797189245e8f20664a4129f7c5289d61fac7e50a6d5b81`)

### Stage 2 · Native communication at block 10: override and a second lookup

The [override and routing screens](adapter-stage2-override-routing.md)
ran at `8e5c28d` on frozen Qwen2.5-1.5B-Instruct, each in one offline
GB10 invocation under its own 600 s cap. No updates or teacher calls.

**Screen A stopped at its text gate.** All 36 subjects gave their real
capital on every plain and neutral query (144/144). With the written
update `Update for {country}: {city}.` and a system message telling
the model to follow it, the real capital stayed on top in 144/144 rows
without ties. Eligible subjects 0/36, groups 0/12, verdict inconclusive.
The latent override stage, the neutral-system contrast and the clearing
checks did not run. Candidate logits show that the update narrowed the
real capital's lead over the named city in 131/144 rows, by a median of
2.97 logits, while the lead stayed at a median of 15.56 and a minimum of
8.63. This rules out greedy switching for this wording only. A clearer
relational sentence and invented countries are the follow-up.

Report SHA256 `6d1f49aaf08b33006122263175dd135b2ffa18c12dbcff2bbfa57b7658222ca4`

**Screen B passed.** The frozen model read a noun and a four-color key,
and a 32-example centroid decoder read the final-colon residual to pick
one of four addresses in a randomized bank. A fresh neutral pass then
received only the selected record and had to copy or categorize it.
The 20 test rules never appeared in calibration. Text gates passed:
colors 506/512, second-record copy 256/256, category 253/256.

| Route for the source noun | Address (/512) | Strict quartets (/256) |
| --- | ---: | ---: |
| True address (oracle) | 512 | 234 |
| Text source, final-colon tap | 500 | 223 |
| Injected source (RES-DIRECT), final-colon tap | 438 | 163 |
| Injected source, block 22 | 311 | 77 |
| Injected source, block 18 | 158 | 16 |
| Pre-key slot tap | 128 | 15 |

Lower bounds at the registered one-sided tail 0.05/3 over 64 families
were 81.05% address, 54.30% strict and a 48.44-point strict gain over
the pre-key tap. Wrong, clamped and forced-swap routes gave zero strict
quartets. Of the 93 missed injected quartets, 71 failed at routing only,
19 downstream only and 3 both. Text and injected sources share the same
second-record table, so the −23.44-point paired strict gap reflects the
change of source alone. The rise between blocks 18 and 28 shows when the
address becomes decodable with this centroid rule, not when the model
computes it.

The K/V diagnostic used the true addresses. Short-record K/V reached 189
strict quartets against 234 for the direct residual (−17.58 points,
95% interval −23.83 to −11.72). Replaying the slot K/V that the direct
residual produced inside the receiver matched the direct residual on all
512 full-logit hashes, and matched-prefix K/V matched the matched residual
the same way. The residual's advantage over short K/V is consistent with
sensitivity to the context and positions in which the K/V forms. The two
cannot be separated here.

A pass supports bounded, rule-sensitive routing through a native record on
this panel. It does not establish a learned writer, open retrieval or
general reasoning.

Report SHA256 `8e98e778316949511d4e73624302ac6c1a1cfc106c4fa852e3b3777dd08e2a39`

### Stage 2 · A2: explicit capital assignments, familiar and fictional

The [explicit-override screen](adapter-stage2-explicit-override.md) ran at
`18b00e5` on frozen Qwen2.5-1.5B-Instruct in one offline GB10 invocation
(19 s of the 600 s cap, no updates or teacher calls). The update now named
the relation: `In this scenario the capital of {country} is {city}.` Two
panels were gated and decided separately.

**Familiar capitals: inconclusive at the text gate.** All 36 subjects were
stable, and the true capital stayed on top in 144/144 explicit text rows.
The median lead of the real capital over the supplied city fell from 18.48
logits without an update to 16.16 with it, narrowing on 116/144 pairs.
No subject qualified, so the latent stage did not run. On this model,
neither the terse update of Screen A nor an explicit relational sentence
moves a well-known capital in text.

**Fictional countries: pass, without evidence of subject binding.** Nine
tied baseline rows excluded eight of 36 invented one-token country labels,
leaving 28 eligible. Text compliance was 72/72 and 70/72 by update, with
27 of the 28 in the frozen set E. The raw block-10 residual of a nine-token
record holding only an entry number and the city reached 144/144 answers
and 36/36 strict subjects (27/27 in E), with cross-scored strict 0. All
432 clears restored the receiver's own full logits bitwise. The matched
T-slot ceiling scored 71/72 and 70/72.

The unrelated-subject control limits the claim. With the update naming
the next country in the triple and the question asking about the original,
the injected city was still returned 70/72 and 66/72 (53/54 and 51/54 in E,
strict 23/27). The record carries no subject, and the receiver supplies
one. The pass shows reversible use of a supplied city where no competing
target was demonstrated. It does not show that the model checks which
subject the record belongs to, and it cannot certify the absence of a
prior. A binding test needs two fixed assignments, a switch of only the
queried subject, and record order and city assignment crossed
independently, with a two-record text gate first.

Report SHA256 `78973a3cf3ea6d642d81dc279cebd7f2634492c0287ee6e37ad89c38e69f4818`

### Stage 2 · A3: which subject owns each city?

The [subject-binding screen](adapter-stage2-subject-binding.md) ran at
`5431d3f` on frozen Qwen2.5-1.5B-Instruct in one offline GB10 invocation
(72 s of the 600 s cap, no updates or teacher calls). Each prompt held two
assignment lines for two fictional countries from A2, then one question
about one of them. Record order, city assignment, question phrasing and
queried subject were crossed, giving 16 answers per pair and 576 rows
over 36 pairs.

Text passed on 30 of 36 pairs across 11 of 12 triples (566/576 rows).
Excluded pairs were 11, 13 and 30–33. The neutral receiver never returned
either city (0/288).

In the latent arm, two nine-token records holding only an entry number
and a city were injected at the two city slots after ten blocks. The
country names stayed in the receiver's text.

| Arm | Rows (all) | Strict pairs (all) | Rows in E | Strict pairs in E |
| --- | ---: | ---: | ---: | ---: |
| Text T | 566/576 | 30/36 | 480/480 | 30/30 |
| Direct (primary) | 557/576 | 29/36 | 474/480 | 28/30 |
| Matched sources | 558/576 | 28/36 | 475/480 | 26/30 |
| Repeated name (integrity) | 283/576 | 0/36 | 235/480 | 0/30 |

Direct passed with 93.33% strict in E, no reversed strict pair, a paired
gain of 93.33 points and a leave-one-triple-out range of 92.59–96.43%.
On the 240 E edges per contrast, changing only the query, only the
assignment, or names and assignment jointly with the physical city
vectors held fixed switched the answer correctly on 234 edges each.
Reversing the order alone changed 6 answers and left 234 correct.
All six direct errors in E picked the first city when the second was
asked for. They came from two pairs. The repeated-name arm gave
identical full logits on all 288 joint-flip pairs and no strict pair,
as required. All 1,728 clears and 576 text replays matched bitwise.

The result supports query-sensitive selection between two supplied city
vectors, using the subject labels written next to each slot in the
receiver. The records carry no subject. Exact name matching could
suffice, so this does not show that the vectors encode ownership.
A2 and A3 differ in more than the number of records, so the pair cannot
isolate record count as the reason A2's unrelated control copied the city.

Report SHA256 `f80ba04135a7452cf298a98d12b55c64ffec4c0aa4208ff23f1edd55cefa9d1f`

### Stage 2 · Native latent communication step 3a & 3b: multi-slot text-gate stops (`ms1`, `ms2r`)

Two pre-patch text screens preceded Step 3c and stopped cleanly at
`screen.json` before any latent patching ran:

- **Step 3a (`s2-ms1`, `65fbf83`, `30.74 s`, `rc=0`, `63/63` seals OK,
  independent recount `max float diff = 0.000e+00`):** Used 32 unused
  nouns from `values.txt` across 4 brand-new categories (`body`, `place`,
  `person`, `time`; 48 `K = 4` clusters) under a shortened generic
  system prompt. Initial `K = 4` text `copy` passed at `96/96`
  (`100.0%`), but core `category` missed at `53/96` (`55.2%` greedy,
  `lb 45.8% < 80%`) despite `84/96` (`87.5%`) forced-choice accuracy
  (`170/192 = 88.5%` forced at `K = 8`). Of the 43 initial `category`
  errors, 37 returned a slot noun (36 queried-noun copies + 1 other-slot
  noun, Record 533 `hand → barn`) and only 6 were wrong labels
  (`body→person` ×3 all `head`, `body→place` ×1, `person→body` ×1,
  `place→time` ×1). Unseen `find_by_category` scored `64/96` (`66.7%`,
  strong Slot-A bias `gold=A` `22/24` vs `B/C/D → A` `24/72`), and
  `same_category` scored `12/48` (`25.0%` greedy, `24/48` forced: `30`
  `" no"`, `18` capitalized `" No"` ID `2308`, `0` `" yes"`). Report
  SHA256 `0df23ae7ed870ab6bb15f467f959a94de63378497e5522ae2738efba3c43e0a5`.
- **Step 3b (`s2-ms2r`, `3e7d087`, `42.36 s`, `rc=0`, `67/67` seals OK,
  independent recount `max float diff = 0.000e+00`; prior `s2-ms2` at
  `4bff3f5` exited `rc=1` in 5 s during `digest(clusters)` mixed
  `int`/`str` key sorting before scoring):** Restored Step 1's explicit
  task-routing system prompt, crossed `slot × rotation` orthogonally,
  switched primary blocks to Step 1's 120 nouns/4 categories (strictly
  evaluation material, 0 overlap with Step 2 `N_train`), added
  `Categories:` + lowercase `yes`/`no` to `same_category`, and retained
  the 32 `body/place/person/time` nouns as Block D. Initial primary text
  `copy` was `100.0%` across all capacities (`K = 2` `56/56`, `K = 4`
  `96/96`, `K = 8` `192/192`; post-substitution `K = 8` text `copy`
  `190/192` with 2 collateral flips in plain text: Record 577 F
  `mechanic → shark` and Record 594 E `cheese → salad`). Primary `K = 2`
  text `category` hit `53/56` (`94.6%`), while `K = 4` core `category`
  missed at `72/96` (`75.0%` greedy, `lb 67.7% < 80%`; `82/96 = 85.4%`
  forced; 12 queried-noun copies + 12 wrong labels, 7
  `occupation→animal`). `find_by_category` scored `66/96` (`83/96`
  forced; of 21 non-letter outputs, 19 copied the matching slot's noun
  plus Record 536 `" a"` ID `264` and Record 540 `" animal"` ID `9864`).
  `same_category` scored `18/48` (`40` `"no"`, `0` `"yes"`). Block D
  improved to `62/64` `copy` and `48/64` (`75.0%` greedy, `57/64 = 89.1%`
  forced) `category`. Because prompt format and sampling changed
  relative to Step 1, the gap vs. Step 1 single-slot text `category` is
  not attributed to slot count alone. Report SHA256
  `9236bfbd7fd8513adbab8eeb1e3e98d5f697e8de9c17d01fe4c21ce70868b578`.

### Stage 2 · Native latent communication step 3c: multi-slot storage, permutation, substitution and conditional semantics

The [multi-slot step 3c experiment](adapter-stage2-multi-slot-v3.md)
(registered at `8f05c65`, implemented at `60fd884`, `source_sha256`
`7b56684fc4b48e782ea5ad788694da31d22cc1b537168ce2842bfdd76c256826`,
pinned Step 2 `RES-RECON.safetensors`
`42a8b17e9ee18b33aae40854d42bf98e9290354796fc7154965c4d81fc66a60b`, zero
Step-3c training or backbone updates) gated on multi-slot `copy` at
block 10 across **72 independent `K = 4` banks** (all 4 slots queried
before and after surgical single-slot substitution — a fresh pass with
one donor replaced, not an in-place cache update — plus cyclic `+1 mod 4`
within-bank payload permutation with fixed slot labels and fixed entry
numbers), alongside `K = 2, 8` capacity curves and descriptive semantic
arms evaluated both overall and on the frozen `T`-correct mask.

The GB10 run (`rc=0`, `207.54 s` of the `600 s` cap, peak `4.03 GB`
allocated / `5.12 GB` reserved, frozen backbone `f148f39a...`, `187/187`
sealed files verified, `screen.json` sealed at `progress.jsonl` L235
strictly before donor extraction/patching at L236, independent recount
`max float diff = 0.000e+00`) returned **`PASS`**, predeclared winner
**`RES-RECON-FROZEN`**.

All pre-patch and post-patch preconditions passed:
- `T` text gate (`K = 4`, 72 banks): `init_copy` `288/288` (`100%`),
  strict `sub_target_switch` `72/72` (`100%`), `perm_copy` `288/288`
  (`100%`), `0/72` collateral flips; neutral `N` `0/288`.
- Bit-exact multi-slot self-patch identity (`N` into `N`) across all
  `45/45` batches; pinned `RES-RECON.safetensors` exact match;
  wrong-donor controls `0/288` (`0.00%`) on both primary arms; `ORACLE-U`
  cleared all three `copy` gates.

Primary `K = 4` `copy` results across 72 independent banks (`α = 0.05/2`,
200,000 whole-bank bootstrap draws for accuracy lower bounds; exact
one-sided 97.5% Clopper-Pearson upper bound for `bank_any_flip` across
all 3 untouched slots per bank):

| Arm (`K = 4`, 72 banks) | `init_copy` (/288) | `sub_target_switch` (/72) | `perm_copy` (/288) | `bank_any_flip` (/72, exact ub) | `slot_any` / `c2w` (/216) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `T` (text) | 288 (100.00%) | 72 (100.00%) | 288 (100.00%) | 0 (4.994%) | 0 / 0 | text gate |
| `ORACLE-U` | 285 (98.96%) | 71 (98.61%) | 287 (99.65%) | 1 (7.497%) | 1 / 0 | ceiling |
| **`RES-RECON-FROZEN`** | **284 (98.61%, lb 97.22%)** | **68 (94.44%, lb 88.89%)** | **285 (98.96%, lb 97.57%)** | **0 (4.994%)** | **0 / 0** | **PASS (winner)** |
| `RES-DIRECT` (0 params) | 285 (98.96%, lb 97.57%) | 68 (94.44%, lb 88.89%) | 286 (99.31%, lb 98.26%) | 1 (7.497%) | 1 / 1 (Slot D) | PARTIAL |
| `WRONG-*` (both arms) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 72 | 212 / 0 | control |

Paired `RES-RECON-FROZEN − RES-DIRECT` 95% CIs crossed zero on every
metric (`init_copy` `−0.35 pp [−1.04, 0.00]`, `sub_target_switch`
`0.00 pp [−4.17, +4.17]`, `perm_copy` `−0.35 pp [−1.04, 0.00]`,
`bank_any_flip` `−1.39 pp [−4.17, 0.00]`); practically the two arms
tied, separated by a single untouched-slot flip on `RES-DIRECT` (Slot D).
Per-slot accuracy at `K = 4` was `72/72` (`100%`) on Slots B, C and D
for `ORACLE-U`, `RES-DIRECT` and `RES-RECON-FROZEN`, with all init
misses concentrated in Slot A (`69/72`, `69/72`, `68/72`), matching
`ORACLE-U`.

Descriptive capacity scaling (`K = 2` and `K = 8`, 24 banks each):
- **`K = 2`:** `RES-DIRECT` `45/48` (`93.75%`) init, `23/24` switch,
  `47/48` perm, `0/24` bank flips; `RES-RECON-FROZEN` `46/48` (`95.83%`)
  init, `23/24` switch, `47/48` perm, `4/24` bank flips (`ORACLE-U`
  `47/48`, `23/24`, `48/48`, `0/24`).
- **`K = 8`:** `T` `190/192` init, `23/24` switch, `192/192` perm;
  `ORACLE-U` `188/192` (`97.92%`), `22/24`, `191/192`, `3/24` bank flips
  (`2/168` `c2w`); `RES-DIRECT` `177/192` (`92.19%`), `20/24`, `184/192`
  (`95.83%`), `4/24` bank flips (`5/168` slot flips, `1/168` `c2w`);
  `RES-RECON-FROZEN` `180/192` (`93.75%`), `20/24`, `183/192` (`95.31%`),
  `6/24` bank flips (`6/168`, `2/168` `c2w`). Per-slot `K = 8` init
  accuracy was `24/24` on Slots A–D and `22–23/24` on E–F, dipping at
  penultimate Slot G (`15/24` direct, `17/24` recon; `ORACLE-U`'s 3
  flips also fell in Slot G) before recovering on Slot H (`21–22/24`).

Descriptive semantic arms (overall and on the frozen `T`-correct mask):
- **`K = 4` `category` (`T` `77/96`, 47/48 clusters):** `RES-RECON-FROZEN`
  retained `53/77` (`68.8%`; `58/96` overall, `5/19` recoveries on `T`
  misses) and `RES-DIRECT` `50/77` (`64.9%`; `56/96` overall), matching
  or exceeding `ORACLE-U` (`49/77 = 63.6%`; `52/96` overall; `N` `23/77`).
  On both-endpoints-`T`-correct edit pairs (`58/96`), `RES-RECON-FROZEN`
  and `ORACLE-U` both retained `34/58` (`58.6%`; `RES-DIRECT` `32/58`).
- **`K = 2` `category` (`T` `41/48`):** `RES-RECON-FROZEN` `42/48`
  overall (`38/41 = 92.7%` on `T` hits) and `RES-DIRECT` `40/48`
  (`37/41 = 90.2%`) both exceeded `ORACLE-U` (`38/48`, `36/41 = 87.8%`).
- **`K = 8` `category` (`T` `93/192`):** `RES-DIRECT` (`109/192`,
  `77/93 = 82.8%` on `T` hits + `32/99` recoveries) and `RES-RECON-FROZEN`
  (`106/192`, `77/93 = 82.8%`) exceeded `ORACLE-U` (`73/192`, `66/93 = 71.0%`),
  with both-endpoints edit retention `61/74` (`82.4%`) recon / `58/74`
  direct vs `52/74` `ORACLE-U`.
- **`K = 4` `find_by_category` (`T` `64/96`):** `RES-DIRECT` and
  `RES-RECON-FROZEN` both retained `26/64` (`40.6%`) on `T` hits,
  matching `ORACLE-U` (`27/64 = 42.2%`; `N` `9/64`). `same_category`
  remained near chance (`T` `23/48`, `0/48` both-endpoints-`T`-correct,
  conditional switching undefined).
- **Block D (`body/place/person/time`, 32 nouns previously text-screened
  in `ms1`/`ms2r` with zero patching, strictly held-out from Step 2
  `N_train`):** `copy` retained `60/63` (`95.2%`) on both native arms
  (`ORACLE-U` `61/63`); `category` (`T` `57/64`) retained `43/57`
  (`75.4%`) on both `RES-DIRECT` and `RES-RECON-FROZEN` (`ORACLE-U`
  `47/57 = 82.5%`, `N` `18/57 = 31.6%`).

Report SHA256 `b771b4eec2b9ac2c9ad94e157608c1c28ea9e50738d9666694190f885c9e9bf8` (`completed.json` `2a11960aaa8bf3851b82df60a48e96febc4e560482c9a6a320730b8677124e26`)

Independent recount notes. Every `K = 4` initial and permutation miss on
`ORACLE-U`, `RES-DIRECT` and `RES-RECON-FROZEN` was token 220 (a lone
space) at Slot A, with the correct noun winning under restricted
scoring. Slot label A and first position are confounded, so this points
to output format or position sensitivity rather than to the records.
`RES-DIRECT`'s single collateral flip was Record 501 Slot D
`spider → peach` after Slot B `sedan → burger` (spider margin `−0.375`
direct vs `+0.25` frozen). `RES-RECON-FROZEN` kept all 216 untouched
predictions stable, including two stable errors. The stability result is
scoped to `K = 4`; at `K = 2` and `K = 8` the native arms flipped 0/4
and 4/6 of 24 banks.
### Stage 2 · Native latent communication step 4a: late-to-early latent foldback (`slrn-s2-fb1`)

- **What:** Tested end-to-end zero-text late-to-early latent foldback
  (`LATENT-H1` at `L_out = 28` pre-final-RMSNorm `Answer:` colon → Hop 2
  slot 44 at `L_in = 10`) on frozen `Qwen2.5-1.5B-Instruct` across 30
  disjoint complementary 4-slot banks (`700..729`, 120 unseen eval nouns,
  960 Hop-2 rows, 240 quartets, whole-bank bootstrap `200,000 × 30` at
  `α = 0.05/2 = 0.025`), using pinned Step 2 `RES-RECON.safetensors`
  (`42a8b17e...`) to inject the 4 standalone 9-token short records into
  Hop 1 with zero `lm_head` decoding anywhere on the foldback path.
  Primary 2-arm family: calibrated zero-parameter `FOLD-DIRECT-28`
  (per-vector FP32 norm-matched to the locked `N_train` mean block-10
  target norm `52.0766`) and pre-declared closed-form CPU FP64 ridge
  fallback `FOLD-RIDGE-28` (`N_train` 256 disjoint nouns = 4 × 64-noun
  folds, 1,024 examples, `λ ∈ {1e-2..1e3}`). Commits `050d37f` (initial
  registration), `6b2a255` (amended registration `dc1d2c18...`), and
  `4e18686` (implementation, `--source-sha256 c77fc5f8...`).
- **Implementation & reproducibility disclosures (`#4772`/`#4779`):**
  Real 1.5 tokenizer H1 geometry verified at width `66`, zero-based noun
  slots `[36, 41, 46, 51]`, query `57`, `Answer:` colon `65` (all 381
  answer boundaries, neutral numbers `700–729` and `760–763`, `9/8` short
  donors, and `46/44` target prefixes verified). The 4-fold `N_train` OOF
  CV is conditional on the frozen Step 2 `RES-RECON` adapter (which
  trained on all 256 `N_train` nouns), while the 120 `N_eval` nouns remain
  strictly disjoint from both. Ridge CV selects `λ*` by lowest mean OOF
  `norm_mse + (1 − centered_cos)` with
  `norm_mse = sum((pred − target)^2) / sum((target − mu_target)^2)` and
  ties broken toward larger `λ` within `1e-12`. Descriptive depth-curve
  ridge fits (`18, 22, 26`) are separate per-tap `N_train` ridge fits
  measuring per-depth linear mappability (outside the decision), whereas
  frozen `W_28` is the sole ridge map for primary `LATENT-H1`, `TEXT-H1`,
  and `FOLD-SINGLE`.
- **Result (`slrn-s2-fb1`, `rc=0`, `91.57 s`, peak `4.07 GB` alloc /
  `4.87 GB` res, frozen `f148f39a...`, `42/42` seals verified,
  `screen.json` sealed at `progress.jsonl` L72 strictly before donor
  extraction L73 / ridge seal L89 / Hop-2 patching L90, independent
  recount `max float diff = 0.000e+00`):** **`FAIL`** under the registered
  ordered decision rule (`FOLD-DIRECT-28` failed; `FOLD-RIDGE-28`
  triggered `ridge_overfit = True` on `N_train` OOF and was marked
  ineligible with its H2 patches left unrun).
  - **Stage 1 pre-patch text/chain & shared preconditions (9/9 passed):**
    `TEXT-H1` copy `120/120` (`100.0%`, `lb 100.0%`); actual decoded
    `TEXT-CHAIN` equaled `GOLD-H2` (`0` H1 misses: `category 470/480`,
    `copy 480/480`, `all_four 230/240 = 95.83%`, `lb 92.50%`); neutral `N`
    `category 120/480` (`25.0%`), `copy 0/480`, `all_four 0/240`;
    `ORACLE-U` `category 462/480`, `copy 480/480`, `all_four 223/240`
    (`92.92%`, `lb 88.33%`). Bit-exact self-patch identity held on Hop 1
    and Hop 2, 120-vector reuse hashes matched, and `WRONG-Q` exact
    tensor/row/metric reorder identity held.
  - **Direct zero-parameter foldback (`FOLD-DIRECT-28` and diagnostics):**

| Arm | `category` (/480) | `copy` (/480) | `all_four` (/240) | Forced `copy` (/480) |
| --- | ---: | ---: | ---: | ---: |
| `TEXT-CHAIN` (`= GOLD-H2`) | 470 (97.9%) | 480 (100.0%) | 230 (95.8%) | 480 |
| `ORACLE-U` | 462 (96.2%) | 480 (100.0%) | 223 (92.9%) | 480 |
| **`FOLD-DIRECT-28` (primary)** | **140 (29.2%, lb 26.5%)** | **0 (0.0%)** | **0 (0.0%)** | **4** |
| `PERM-FOLD-DIRECT-28` | 115 (24.0%) | 0 (0.0%) | 0 (0.0%) | — |
| `FOLD-DIRECT-28-RAW` | 152 (31.7%) | 0 (0.0%) | 0 (0.0%) | 3 |
| `TEXTH1-FOLD-DIRECT-28` | 136 (28.3%) | 0 (0.0%) | 0 (0.0%) | 2 |
| `SINGLE-FOLD-DIRECT-28` | 134 (27.9%) | 0 (0.0%) | 0 (0.0%) | 3 |
| `FOLD-DIRECT-26 / 22 / 18` | 171 / 135 / 125 | 0 / 0 / 0 | 0 / 0 / 0 | 5 / 4 / 4 |

  - **Mechanistic diagnosis (logit lens, coordinate basis & ridge OOF):**
    The selected unseen noun is present at `L_out = 28` and `26`
    (`raw_lat_h1_28` offline logit-lens top-1 `119/120 = 99.2%`, top-5
    `120/120`, margin `+6.40`; `raw_lat_h1_26` top-1 `114/120 = 95.0%`,
    top-5 `120/120`, margin `+3.40`; `raw_lat_h1_22` `10/120`;
    `raw_lat_h1_18` `0/120`), confirming Hop 1 latent selection succeeded.
    However, raw late residuals sit in a rotated output basis nearly
    orthogonal to Hop 2 block-10 slot 44 (`centered_cos 0.0437` raw /
    `0.0160` norm-matched; `norm_ratio = 212.27 / 52.08 = 4.0762`; top
    outlier dim `609` at 28 with `12.6%` energy vs dim `1421` at 10 with
    `24.4%` energy). Closed-form ridge raised `N_train` OOF centered
    cosine from `0.04` to **`0.6429`** at tap 28 (`raw_cos 0.8502`,
    `rel_l2 0.5312`, vs train `0.9725`, gap `0.3296 > 0.15`, `λ* = 1000`
    at upper grid edge, effective rank `389.7`) and **`0.7012`** at tap 26
    (`raw_cos 0.8743`, `rel_l2 0.4856`, vs train `0.9617`, gap `0.2605`,
    `λ* = 1000` at upper grid edge, effective rank `271.6`; tap 22
    `0.5849` at `λ=100`; tap 18 `0.4151` at `λ=10`). All four taps
    triggered `ridge_overfit = True`. The 1,024 rows held only 256 unique
    nouns (about 192 per fold) for a `1,536 × 1,536` map, and `λ*` sat at
    the upper grid edge at taps 28 and 26. These are recorded as facts;
    the run does not establish them as the cause of ineligibility.
  - **Independent recount notes.** Every `FOLD-DIRECT-28` copy
    prediction was a category label (369) or `Record`/`record` (111):
    zero noun outputs, with no gold ties. Whether the folded vector keeps
    noun identity that a different readout could recover remains open.
    The logit-lens and geometry figures are sealed summaries; raw
    activations, per-fold predictions and full lens logits were not
    kept. Ridge H2 performance is unmeasured, not negative.
- **Consequence:** A clean negative for zero-parameter single-vector
  late-to-early foldback on frozen `Qwen2.5-1.5B-Instruct`, with norm
  matching, single-word Hop 1 and text-sourced Hop 1 alike. The
  registered stop rule applies: the tested single-vector routes stop
  here. A proposed follow-up with more training words (`4a2`) was
  withdrawn before registration. `values.txt` holds only 436 eligible
  words, and a corpus chosen after the failure would change the rules
  post hoc. The next step is one of the stop rule's exits: a multi-token
  or K/V workspace that Hop 2 attends to, or a small trained in-backbone
  adapter.

Report SHA256 `8459543092d63c33547cb66ef166510cb454801489623e7a96f12aeeca81c8f9` (`completed.json` `2e6f1284308dc6c00be08c33261303a00819cfc5e4ea1f46b756326fce7e9011`).

### Stage 2 · Native latent communication step 4b: frozen K/V workspace isolation (`slrn-s2-kvw1`, `slrn-s2-kvw2`)

- **What:** Registered and implemented **Exit 1** (`stage2_kv_workspace`,
  `docs/adapter-stage2-kv-workspace.md`) on frozen `Qwen2.5-1.5B-Instruct`
  reusing Step 4a's 30 disjoint 4-slot banks (`700..729`) grouped into **15
  reciprocal decoy clusters (`b ^ 1`, effective `n = 15`)** with pinned
  whole-cluster bootstrap draws (`PCG64(252)`, `200,000 × 15`, SHA256
  `68ff72c5...`, `α = 0.05/2 = 0.025`). Designed to test isolated Hop-1 K/V
  carrier sufficiency without external access to the original bank
  (`KV-ANSWER-1B` and `KV-DECOY-MULTI`), gated pre-patch by Stage 1A pure-text
  ceilings (`TEXT-H1`, `TEXT-CHAIN-2TURN`, `TEXT-CHAIN-MASKED-1B`,
  `TEXT-NULL-CHECK`) and `#4835` equal-shape exact K/V replay & provenance
  invariants.
- **Unscored implementation stop (`slrn-s2-kvw1`, commit `995b690`, `rc=1`,
  `15 s`):** Produced `TEXT-H1` scores before raising at `experiment.py:325`,
  with **no completed Turn-2 score, latent patch, or scientific verdict**, on
  two BF16 kernel-shape strictness checks: (1) `masked_vs_sliced`
  (`KV_len = 120` vs `79`) differed by `1.75` max logit (while
  `full_vs_kv_exact = True`, `0.0`), and (2) `KV_sys_ref` (`batch=1, len=51`)
  differed from `TEXT-CHAIN-2TURN` (`batch=64, len=94`) under BF16 GEMM/SDPA
  tiling. Fixed via docs amendment `08d0abf` (rewritten to house identity
  `31a5451`, identical tree, `PLAN` `3f7baa3a...`) and implementation
  `ce57eaf` (rewritten to `5280cf8`, identical tree, `--source-sha256
  710561ac...`, `plan.json` records `08d0abf` per `#4840`), matching reference
  extraction shapes and replacing `masked_vs_sliced` with four equal-shape
  exact replay gates (`full_vs_kv`, `retained_kv` + `mask_and_positions`,
  `masked_vs_poisoned` with dropped columns poisoned, `compact_vs_gather`)
  plus non-gating unequal-width diagnostics.
- **Result (`slrn-s2-kvw2`, commit `5280cf8`, `rc=0`, `25.26 s`, peak
  `4.66 GB` alloc / `5.04 GB` res, frozen `f148f39a...`, `15/15` seals
  verified, independent recount `max float diff = 0.000e+00`, zero latent
  patching):** **`text_miss`** (clean Stage 1A stop; no latent results).
  - **Integrity gates (all passed):** All four `#4835` exact replay gates
    passed (`full_vs_kv_exact = True` `0.0`, `retained_kv_exact = True`,
    `mask_and_positions_exact = True`, `masked_vs_poisoned_exact = True`,
    `compact_vs_gather_exact = True`). Unequal-width diagnostics recorded
    `layer0_attention_max_diff = 0.001953125` at layer 0 under both `default`
    (`1.75`) and `math` (`1.8125`) SDPA. `TEXT-NULL-CHECK` passed (`0/240`
    `all_four`, `0/60` `both_endpoints_correct`, bit-exact equal opposing
    logits).
  - **Stage 1A text ceilings:**
    - `TEXT-H1`: copy `120/120` (`100.0%`, `lb 100.0%`, `0` invalid chain
      rows).
    - `TEXT-CHAIN-2TURN`: `category 323/480` (`67.3%`, `lb 63.54%`), `copy
      290/480` (`60.4%`, `lb 56.88%`), `all_four 58/240` (`24.2%`, `lb
      19.58%`), `both_endpoints_correct 0/60` (pairs passing `0/1/2/3/4`
      rotations: `24/17/16/3/0`). On `copy`, `186/190` misses were another
      noun from the same bank (`60` opposing endpoint, `126` other slots;
      `124/186` matching the first listed category `opt_0`; only `4` category
      labels), with option-position skew on both `copy` (`[102, 69, 57, 62]` /
      120) and `category` (`[114, 78, 66, 65]` / 120). On fixed H1 selections,
      changing option order changed `copy` predictions for `84/120` in `2TURN`
      and `89/120` in `MASKED-1B`.
    - `TEXT-CHAIN-MASKED-1B`: `category 320/480` (`66.7%`, `lb 63.13%`), `copy
      211/480` (`44.0%`, `lb 38.54%`, forced `366/480`), `all_four 25/240`
      (`10.4%`, `lb 5.83%`), `both_endpoints_correct 1/60` (`43/13/1/2/1`).
      `copy` misses were `189` category labels, `43` `<|im_end|>`, `35`
      `task`/`Task`, and `2` `copy` (zero bank-noun misses).
- **Consequence:** No latent patch ran and no Exit-2 inference is drawn.
  Category-list interference on `copy` rows, Turn-2 prompt wording, and
  removing Turn-1 context on `MASKED-1B` (which strips the bank, query,
  delimiter, and assistant header together; neither `kvw2` nor a
  `PASS_2TURN_ONLY` isolates the header alone) are recorded as hypotheses.
  `kvw2` is retained as development evidence; next step is **Step 4b-F**, a
  registered text-only format check.

Report SHA256 `20c7c3b4b74d77a42f2df5b5cea27ea6bd453c9b73dbac8462b8435bb6cbfd29` (`completed.json` `1d078c44932271c89e045712876d0d8da37f4bbc6f0df851a0fab5c0f0d80c10`).

### Stage 2 · Native latent communication step 4b-F: two-turn text-only format check (`slrn-s2-kvf1`, `slrn-s2-kvf2`)

- **What:** Registered and implemented a text-only two-turn format check
  (`stage2_kv_format`, `docs/adapter-stage2-kv-format.md`, zero latent
  patching) updating the shared system prompt and Turn-2 wording, removing
  `Categories:` from `copy` rows (120 unique `copy` contexts, `position = N/A`,
  explicit `opp_h1_id` joins; 480 rotated `category` rows joined by
  `(pair_idx, rotation)`), and retaining exact Step 4b `effective_n = 15`
  bootstrap thresholds (`PCG64(252)`, `68ff72c5...`).
- **Unscored implementation stop (`slrn-s2-kvf1`, commit `41fb2a6`, `rc=1`,
  `13.57 s` parent elapsed):** Executed `TEXT-H1` (`120/120`) and stopped
  fail-closed at the replay gate (`experiment.py:224`, zero Turn-2 scores or
  verdict): `category` width `36` passed all four gates (`full_vs_kv = 0.0`),
  while `copy` width `23` passed equal-shape gates 2–4 bit-exact (`0.0`) but
  differed on unequal-shape monolithic (`118`) vs split (`95 + 23`) forward
  (`max_diff = 0.638671875`). Amended in `f2fee23 -> ba8b898` (`PLAN`
  `ab83654f...`, `--source-sha256 c98a8d28...`) replacing Gate 1 with
  equal-shape `native_split_vs_restored_exact` (independent HF `model.model`
  two-call live `DynamicCache`, testing live-cache fidelity through export and
  restore rather than monolithic equality, with monolithic diff logged
  non-gating) plus `#4864` `chain_invalid` and masked `forced` recount
  hardening.
- **Result (`slrn-s2-kvf2`, commit `ba8b898`, `rc=0`, `27.19 s`, peak
  `3.95 GB` alloc / `4.58 GB` res, frozen `f148f39a...`, `21/21` seals
  verified, independent recounts `max float diff = 0.000e+00`, zero latent
  patching):** **`FAIL_FORMAT`** (stop this two-turn layout; no threshold
  change).
  - **Integrity gates (all passed):** Gate 1 `native_split_vs_restored_exact`
    (`0.0`) and Gates 2–4 passed on both widths (`23` and `36`); provenance
    verified on all 6 arms; `TEXT-NULL-CHECK` passed (`0/240` `all_four`,
    `0/60` `both_endpoints_correct`, equal opposing logits; full-logit/KV
    equality verified via runtime receipts). Non-gating monolithic `copy`
    diagnostic `max_diff = 0.638671875` with `0` argmax disagreements.
  - **Text ceilings (`TEXT-H1` `120/120`, `lb 100.0%`):**
    - `TEXT-CHAIN-2TURN`: `category 384/480` (`80.0%`, `lb 78.125%`, forced
      `386`, `by_position [116, 87, 91, 90]`), `copy 120/120` (`100.0%`,
      `lb 100.0%`), `all_four 163/240` (`67.9%`, `lb 64.167%`),
      `both_endpoints_correct 7/60`. Of the `96` category misses, greedy
      predictions were `occupation` (`70`, including `65` when `occupation`
      was at option `0`), `animal` (`12`), `food` (`10`), `vehicle` (`2`),
      and `vegetable` (`2`: `carrot`, `onion`); gold labels were
      `vehicle/animal/food/occupation = 47/25/21/3`; `78/96` errors selected
      option `0`.
    - `TEXT-CHAIN-MASKED-1B`: `category 405/480` (`84.4%`, `lb 81.042%`,
      forced `405`, `by_position [100, 98, 106, 101]`), `copy 115/120`
      (`95.8%`, `lb 92.50%`, forced `120/120`), `all_four 158/240` (`65.8%`,
      `lb 58.75%`), `both_endpoints_correct 17/60`. Option-0 errors fell from
      `78/96` to `32/75` (masking fixed `54` category rows and broke `33`;
      masked category alone gave `172` paired hits, with `5` copy misses
      costing `14` quartets).
- **Consequence:** `FAIL_FORMAT` closes this two-turn chat layout. Step 4a's
  single-turn `TEXT-CHAIN` (`470/480` category, `480/480` copy, `230/240`
  `all_four` on the same 120 nouns and frozen model; `88/96` `kvf2` intact
  misses were correct in Step 4a) rules out an 80% 1.5B category ceiling.
  Whether the gap stems from two-turn wording indirection, Turn-1 bank
  visibility, or residual attention history remains a hypothesis (masking
  changes visible query and header together). Next step is **Step 4c**,
  holding Step 4a's single-turn receiver fixed and transplanting only word
  slot `44`'s K/V.

Report SHA256 `a78d798e891d583e6436a3e8f74853adc5b05afb151ef13235510cb2fdaec168` (`completed.json` `f70f4bbff918d979e536e148e8903e451af904deb6a233447e8d586c6ab4c994`).

### Stage 2 · Native latent communication step 4c: single-turn frozen K/V word-slot transplant (`slrn-s2-kvt1`)

- **What:** Registered (`2ab448d -> 4e824d5`, `PLAN e9640110...`) and
  implemented (`0a7feca`, `--source-sha256 de587b78...`, pre-merge hardening
  `c65d5b2` per `#4923`) a single-turn frozen K/V word-slot transplant test
  (`stage2_kv_transplant`, `docs/adapter-stage2-kv-transplant.md`) holding
  Step 4a's 67-token single-turn receiver literally fixed (`44`-token
  query-free prefix + `1`-token word slot at physical index `44` + `22`-token
  fresh suffix, `480 copy + 480 category = 960` rows, `effective_n = 30`
  whole-bank bootstrap `PCG64(242)` `32376e0f...`, reused dev banks) and
  separating contiguous physical cache indices (`0..44`, `45..66`) from
  shifted RoPE `position_ids`:
  - Offset `0`: `KV-SELF-NATIVE` (Step 4a literal export/restore positive
    control).
  - Offset `21`: `KV-SELF-OFFSET-21` (position-alignment control), primary
    **`KV-TRANSPLANT-LATENT`** (`LATENT-H1` neutral bank + 4 short-record
    donors injected at block 10 via pinned `RES-RECON` `42a8b17e...`,
    all-28-layer colon K/V at `pos 65`, zero `lm_head` / decoded token), and
    descriptive `KV-TRANSPLANT-TEXT-COLON` (literal `TEXT-H1` colon K/V at
    `pos 65`, unmasked, cannot rescue primary).
  - Offset `22`: `KV-SELF-OFFSET-22` (position-alignment control) and
    token-backed diagnostic `KV-TRANSPLANT-TEXT` (literal `TEXT-H1 + m_hat`
    K/V at `pos 66`, noun ID never reinserted into receiver).
  - Each carrier arm carried its own identical-carrier `0/240` null,
    opposite-donor swap (`WRONG-Q` vs `original[opponent_row]`), and
    fixed-query cyclic bank permutation (`PERM-H1` freezing original row
    receivers across all `624/960` cross-pair rows).
- **Result (`slrn-s2-kvt1`, commit `0a7feca`, `rc=0`, `75.16 s`, peak
  `3.45 GB` alloc / `3.87 GB` res, frozen `f148f39a...`, `43/43` seals
  verified, independent recounts `max float diff = 0.000e+00`):**
  **`FAIL_BOTH_CARRIERS`** (`exit2_trigger = False`, stop for review).
  - **Stage-1 integrity & positive controls (17/17 passed):** Gate 1
    `native_split_vs_restored_exact` exact (`0.0`) at offsets `0`, `21`, and
    `22` (non-gating monolithic offset `0` diagnostic `max_diff = 0.5625`
    with `1` argmax difference); `h1_self_patch` exact; independent 45-token
    query-free prefix `0..43` matched bytewise against `KV-SELF-OFFSET` and
    opposing pairs; all 3 nulls `0/240` (`0/60`) with equal opposing logits;
    all 3 `WRONG-Q` reorders exact (`0/240` old-gold); `TEXT-H1` and
    `PERM-TEXT-H1` both `120/120`.
    - `KV-SELF-NATIVE`: `category 470/480` (`lb 96.04%`), `copy 480/480`
      (`lb 100.0%`), `all_four 230/240` (`lb 92.08%`), `both 53/60`.
    - `KV-SELF-OFFSET-21` and `KV-SELF-OFFSET-22`: both `category 471/480`
      (`lb 96.46%`), `copy 480/480` (`lb 100.0%`), `all_four 231/240` (`lb
      92.92%`), `both 54/60`.
  - **Transplant arms:**

| Arm | `category` (/480) | `copy` (/480) | Forced `copy` (/480) | `all_four` (/240) | `PERM-H1` `all_four` (/240) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `KV-SELF-OFFSET-21 / -22` | 471 (lb 96.5%) | 480 (lb 100.0%) | 480 | 231 (lb 92.9%) | — |
| **`KV-TRANSPLANT-LATENT` (primary)** | **112 (lb 21.0%)** | **0 (lb 0.0%)** | **3** | **0 (lb 0.0%)** | **0 (lb 0.0%)** |
| `KV-TRANSPLANT-TEXT-COLON` (desc) | 108 (lb 21.0%) | 0 (lb 0.0%) | 3 | 0 (lb 0.0%) | 0 (lb 0.0%) |
| `KV-TRANSPLANT-TEXT` (diag) | 437 (lb 89.0%) | 407 (lb 80.2%) | 474 | 147 (lb 53.8%) | 135 (lb 47.9%) |

  - **Forensics & interpretation limits (`#4934`–`#4936`):**
    - On `KV-TRANSPLANT-TEXT`, `both_endpoints = 14/60`, paired per-bank
      difference vs `KV-SELF-OFFSET-22` was `−35.0 pp` (`lb −42.08 pp`); of
      the `93` failed quartets, `55` missed `copy` alone, `25` `category`
      alone, and `13` both. Of the `73` greedy `copy` misses, `45` emitted
      option-0 category labels and `28` emitted `" Record"` (`0` other bank
      nouns), while `67/73` still ranked the gold noun first among the 120
      candidate nouns.
    - On both `KV-TRANSPLANT-LATENT` and `KV-TRANSPLANT-TEXT-COLON`, `forced`
      copy `3/480` is near the `4/480` uniform expectation (not literally
      equal), and `category` (`112/480`, `108/480`) was near the null
      controls (`130/480`, `123/480`).
    - **Scope & archive limits:** `kvt1` closes this single-slot frozen
      transplant carrier design only; it does not prove the colon contains no
      answer information. Full logits and pre-slice donor caches were not
      archived, so exact full-logit replay and donor column selection rely on
      runtime receipts and reviewed code (commit `c65d5b2` adds independent
      unsliced final-column donor hashing, `donor-sources.json`, and a
      planted 1-column shift regression test pre-merge).
- **Consequence:** Closes this single-slot frozen K/V transplant design; no
  automatic `TEXT_ONLY_EXIT2_TRIGGER` fired, and no further frozen K/V
  variants are queued. Following post-4c review, **Exit 2** (a small trained
  late-to-early foldback bridge `h_28 -> block-10 slot 44`,
  `docs/adapter-stage2-trained-foldback.md`, `393107d`, `0.5 GPU-h` cap,
  injector-unseen validation with terminal `val_miss` gate) was separately
  approved under the user's pre-authorization (`#4798`).

Report SHA256 `4d155d6267044842addbd43d5b334e7ae7bd701410b124c47dab0d95f60a642c` (`completed.json` `7a6172514d3eaabc62e52c180135fa0cfce1044017332ad17cd9cdf5fe08d59e`).

### Stage 2 · Native latent communication Exit 2: small trained late-to-early foldback bridge (`slrn-s2-tfb1`)

- **What:** Registered (`16c7a61 -> 393107d`, `PLAN 84036f22...`) and
  implemented (`3afbe42 -> 32fb1c2`, `--source-sha256 a395f1b7...`) **Exit 2**
  (`stage2_trained_foldback`, `docs/adapter-stage2-trained-foldback.md`) on
  frozen `Qwen2.5-1.5B-Instruct` (`STATES["1.5"]` unchanged) with pinned
  upstream `RES-RECON.safetensors` (`42a8b17e...`) in Hop 1 (`LATENT-H1`,
  pre-final-norm post-block-28 `h_28` at `pos 65`, zero `lm_head` readout).
  Trained a single frozen-spec rank-64 bottleneck MLP bridge
  (`LayerNorm -> 1536×64 -> GELU -> 64×1536 + b_out`, `201,280` FP32 params =
  `0.013%` of 1.5B) writing directly into Hop-2 block-10 `H2_SLOT = 44`, using
  `L = (1 - cos) + 1.0 * rel_mse + 0.25 * CE_frozen_copy` (AdamW `1e-3`,
  `30` epochs, cosine schedule, `1,800 s` hard whole-job parent deadline).
  Training and validation used a strict whole-word split of `400` words from
  the `436`-word filtered `values.txt` pool (`320` train words `a7473ae9...`
  over `2,560` contexts; `80` injector-unseen, bridge-unseen validation words
  `d9293a5d...` over `160` contexts, `0` Step-2 `RES-RECON`-seen words in
  validation, placeholder options `Categories: alpha, beta, gamma, delta.`, no
  bridge category supervision), with checkpoint selection strictly by lowest
  mean full-vocabulary validation copy CE, verified disk reload, non-eval
  self-patch receipts, and a terminal `val_miss` gate (`< 50%` copy or
  `>= 10%` within-bank derangement reversal) before any eval forward.
- **Result (`slrn-s2-tfb1`, commit `32fb1c2`, `rc=0`, `677.38 s`, peak
  `8.98 GB` alloc / `9.96 GB` res, frozen `f148f39a...`, `34/34` seals
  verified, independent recounts `max float diff = 0.000e+00`):** **`FAIL`**
  (misses both `PASS` and `PARTIAL` floors; stop for review).
  - **Integrity & Stage-1 references (11/11 passed):** Both non-eval
    self-patch identities (`h1-self-patch.json`, `h2-self-patch.json`),
    verified `adapter.safetensors` reload (`val_copy_ce = 1.461890` exact),
    live `RES-RECON` snapshot and file checks before/after eval, 8-row
    vector reuse hashes, `TEXT-H1` (`120/120`), `GOLD-H2` and `TEXT-CHAIN`
    (`category 470/480`, `copy 480/480`, `all_four 230/240`), `ORACLE-U`
    (`462/480/223`), neutral `N` (`120/0/0`), `NULL-H1` (`category 117/480`,
    `copy 23/480`, `all_four 0/240`, `both 0/60`, equal opposing logits), and
    `WRONG-Q` reorder identity all passed. Runtime reload, full-logit, and
    live-state identities rely on runtime receipts and reviewed code.
  - **Validation (injector-unseen, `160` contexts over `80` independent
    words):** Selected epoch `13` (earliest minimum CE `1.461890`, reload
    exact), `val_copy 93/160` (`58.1%`, forced `142/160 = 88.8%`, cleared
    `50%` gate), `val_wrong_q` reorder exact and `old_gold 0/160` (cleared
    `< 10%` gate). Online-minibatch training CE fell to `0.049` (epoch 7),
    `0.0295` (epoch 13), and `0.0105` (epoch 30); from epoch 13 to 30,
    validation centered cosine rose (`0.3571 -> 0.4534`) while validation CE
    worsened (`1.4619 -> 1.6405`), showing better geometric fit did not lower
    copy CE. Matched-BF16 epoch-13 fit geometry: `train ccos 0.4724`
    (`rel_l2 0.592`, `norm_ratio 0.744`), `val ccos 0.3571` (`rel_l2 0.625`,
    `norm_ratio 0.735`), `ccos_gap 0.1153`.
  - **Evaluation (`TRAINED-FOLD-28`, `120` unseen nouns, reused dev panel,
    `effective_n = 30` whole-bank bootstrap `PCG64(242)` `32376e0f...`):**

| Arm | `category` (/480) | `copy` (/480) | Forced `copy` (/480) | `all_four` (/240) | `both` (/60) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TEXT-CHAIN` (`= GOLD-H2`) | 470 (97.9%) | 480 (100.0%) | 480 | 230 (95.8%) | 53 |
| `ORACLE-U` | 462 (96.2%) | 480 (100.0%) | 480 | 223 (92.9%) | 50 |
| `NULL-H1` | 117 (24.4%) | 23 (4.8%) | 23 | 0 (0.0%) | 0 |
| **`TRAINED-FOLD-28` (primary)** | **263 (54.8%, lb 49.2%)** | **185 (38.5%, lb 30.2%)** | **244** | **15 (6.25%, lb 2.1%)** | **0** |
| `WRONG-Q` (old-gold) | 65 (13.5%) | 1 (0.2%) | — | 0 (0.0%) | 0 |
| `PERM-H1` (moved payload) | 270 (56.2%) | 186 (38.8%) | 237 | 19 (7.9%, lb 3.8%) | 0 |

  - **Exploratory analysis & interpretation limits (`#4960`, `#4961`, `#4965`):**
    - Paired `all_four` difference vs `TEXT-CHAIN` was `−89.58 pp`
      (`lb −94.58 pp`). Only `WRONG-Q` reversal passed among the six primary
      criteria; both `PARTIAL` floors (`all_four lb >= 40%`, `PERM-H1 lb >=
      40%`) missed.
    - **Exploratory null contrasts:** Whole-bank paired gains over `NULL-H1`
      were `+33.75 pp` on `copy` (2.5th percentile `+26.25 pp`) and
      `+30.42 pp` on `category` (2.5th percentile `+24.38 pp`), with matched
      `PERM-H1` moved-payload accuracy (`270/186/19`), demonstrating real but
      weak query-dependent latent signal.
    - **Component ceilings (`#4961`):** Holding `category` fixed, even perfect
      `copy` yields at most `76/240` quartets (`31.7%`, `lb 24.2%`); holding
      `copy` fixed, even perfect `category` yields at most `41/240` (`17.1%`,
      `lb 10.0%`) — neither alone reaches `PARTIAL`. Across the 120 eval
      nouns, `53` never copied correctly across all 8 rows (`4` original + `4`
      `PERM-H1`) and `22` always did; `category` hits by option position were
      `[101, 50, 57, 55]` of 120 (repeated observations across rotations).
    - **Error destinations & confounds:** Training words accounted for
      `51/67` validation copy misses and `98/295` eval copy misses; another
      `118/295` eval copy misses emitted a different eval noun (`115`
      off-bank, `3` same-bank), `73` other vocabulary tokens, and `6` category
      labels. Validation (`58.1%`) vs eval (`38.5%`) copy rates are confounded
      by epoch selection across 30 epochs, placeholder vs real option lists,
      and different records/words. Semantic proximity of off-bank eval-noun
      destinations and bottleneck rank (`64`) as limiting factors remain
      hypotheses (rank was not varied, and the `436`-word count applies only
      to the filtered `values.txt` pool).
- **Consequence:** Closes this rank-64 `h_28 -> h_10` recipe under the current
  budget (`FAIL`); no new training run is queued without a user budget
  decision. The broader learned-bridge hypothesis remains open. If revisited
  under a new budget, first separate word effects from prompt/option effects
  on the sealed checkpoint (crossing held-out words with placeholder vs real
  option lists at fixed record and carrier), alongside evaluating larger
  tokenizer-derived training vocabularies and higher-rank bridges.

Report SHA256 `034287c5593bc09aac4affa6750a47c57785cbe72b71d2769fea5b6f4c04c9c8` (`completed.json` `f23d28d8ce6e35a286179804bd6c67af2a475ff6443730b67660815bd435ab49`).

### Stage 2 · Exit 2 diagnostic: frozen tfb1 carriers under placeholder vs real option lists (`slrn-s2-diag1`)

- **What:** Registered and implemented (`53301f2`) a descriptive, no-training
  diagnostic on the sealed `slrn-s2-tfb1` bridge. It crosses the frozen tfb1
  carriers with matched placeholder (`P`) and real (`R`, four option-order
  rotations) option lists on validation (`V`) and evaluation (`E`) records,
  to decide whether the Exit 2b panel should keep placeholder receivers (`P0`)
  or switch to real-option distractor quartets (`P1`).
- **Result (`slrn-s2-diag1`, about 1 GPU minute, report SHA256
  `df724793bf9fdfaa74250635fec488596cb843fe256fc4bb421afee4f401d41b`,
  independent recount PASS):**

| Record | `VP` | `VR` | `EP` | `ER` | `EC` | `all_four` | `P` (pp) | `W` (pp) | interaction (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 95/160 | 302/640 | 48/120 | 178/480 | 271/480 | 17/240 | 7.55 | 14.74 | 9.27 |
| 280 | 98/160 | 317/640 | 49/120 | 178/480 | 244/480 | 12/240 | 7.73 | 16.43 | 7.97 |

  - `P` = prompt (option-list) loss, `W` = validation-to-eval cohort gap.
    W includes checkpoint selection, H1 context and word mix (descriptive
    only). The pinned rule (material gap 5 pp, original gap 19.58 pp, guide
    `cohort_specific`) selects **`P1`** (real-option quartets) for
    Exit 2b. The first option-order rotation (occupation first) carries most
    of the real-list losses (record 100 `VR` by order `41, 90, 89, 82` of 160).
- **Consequence:** Exit 2b trains and validates on `P1` receivers; the report
  SHA above is a pinned input of the Exit 2b runner.

### Stage 2 · Exit 2b: scaled dual-tap trained foldback bridge (`slrn-s2-tfb2f`)

- **What:** Registered (`98df41b -> 69330e4`, `PLAN b1843d91...`) and
  implemented (`57717d6 -> 169c915`, `--source-sha256 14666f8e...`) **Exit 2b**
  (`stage2_trained_foldback_v2`) on frozen `Qwen2.5-1.5B-Instruct` with the
  pinned `RES-RECON` (`42a8b17e...`). The bridge reads both
  `[LN(h_26), LN(h_28)]` and writes Hop-2 block-10 slot 44: a full linear map
  plus a rank-256 residual MLP (about 5.9 M parameters), warm-started by a
  centered FP64 ridge solve (lambda chosen by validation copy CE), trained on
  4,000 tokenizer words (`a70b4c8b...`) with frozen copy CE plus indirect
  semantic self-distillation (hypernym teacher, FP32 `T^2 * KL`, `T = 2`;
  no category labels for the bridge), dropout 0.15, weight decay 5e-2,
  lr 3e-4, 12 epochs. Panel branch `P1` (real-option distractor quartets)
  from the pinned diagnostic report `df724793...`.
- **Attempts before the sealed run:**
  - `slrn-s2-tfb2` was killed by the job dispatcher's silence watchdog at
    20 minutes (epoch 8, nothing evaluated or sealed).
  - `slrn-s2-tfb2r` ran to the end (28 minutes) but failed the terminal
    manifest replay: `p_branch` reached `Progress.measure` only as a log
    field, so `inputs.build` fell back to its `P0` default and trained and
    validated on placeholder receivers. Invalid; its numbers and checkpoint
    are not used. Fixed in `169c915` (`functools.partial` binding, no `P0`
    default, branch, receiver-count and disk-replay asserts before model
    staging, regression test).
- **Result (`slrn-s2-tfb2f`, `rc=0`, `1,670.58 s`, peak `16.50 GB` alloc,
  `36/36` seals, report SHA256
  `c368ade43d5cc38b4e4e358217f9691924cc248c114f434f894933537a600163`, two
  independent recounts with `max float diff = 0.000e+00`):** **`PARTIAL`**
  (`failed_integrity = []`, stop for review). Start receipts: `p_branch P1`,
  `h2_val_receivers 40`, `h2_sem_val_receivers 20`.
  - **Validation:** epoch 1 selected (lambda 300), copy `160/160`,
    `WRONG-Q` old gold `0/160`; epoch-0 ridge alone already `159/160`.
    `val_sem_kl` kept falling after epoch 1 (`0.625 -> 0.527` at epoch 9)
    while copy stayed `160/160`.
  - **Evaluation (`120` unseen nouns, `effective_n = 30`):**

| Arm | `category` (/480) | `copy` (/480) | `all_four` (/240) | `both` (/60) |
| --- | ---: | ---: | ---: | ---: |
| `TEXT-CHAIN` (`= GOLD-H2`) | 470 | 480 | 230 | 53 |
| `NULL-H1` | 124 | 117 | 0 | 0 |
| **`TRAINED-FOLD-26-28` (primary)** | **420 (lb 84.0%)** | **480** | **181 (75.4%, lb 68.3%)** | **30** |
| tfb1 `TRAINED-FOLD-28` (Exit 2) | 263 | 185 | 15 | 0 |

  - **PASS misses:** `all_four` lb `68.3%` vs `70%`; paired
    non-inferiority vs `TEXT-CHAIN` `-20.4 pp` (lb `-27.1 pp`) vs `-15 pp`;
    `PERM-H1` `180/240` (lb `68.3%`) vs `70%`. `WRONG-Q` reversal `0.0`
    passed; both `PARTIAL` floors passed.
  - **Zero-GPU diagnostics (`#5077`, advisor and codex):** all `59` missed
    quartets come from the `60` category misses (perfect-copy ceiling equals
    the actual `181/240`; perfect category would give `240/240`). `25/60`
    category misses emit the copied noun instead of a category; forced
    category is `436/480`. Bridge-only misses concentrate on vehicle and food
    nouns. Paired whole-bank gains over tfb1: copy `+61.5 pp`, category
    `+32.7 pp`, `all_four +69.2 pp` (95% CI `[+61.7, +76.7]`).
- **Consequence:** The frozen receiver decodes the late-to-early carrier
  (copy perfect, category mostly); the remaining gap is category, and
  checkpoint selection by copy CE alone stopped before the semantic loss
  converged. A selection-only follow-up and a receiver-LoRA comparison are
  drafted (Track A) but parked behind the native Track B line by user
  direction. GPU time for Exit 2b including the two failed attempts: about
  76 minutes.

### Track B stage 1 · native attention-free memory reads: B0 vs trained B0-cut (`slrn-tb1-screen1`, `r1`, `r2`)

- **What:** First experiment of the native line (user direction 12-24: SLRN
  as a native reasoning architecture, not only a Transformer adapter).
  Registered and implemented in `00c3098` (`docs/track-b-stage1.md`), with
  registered replications and sealed initial weights in `c9c5ca7`. Two
  jointly trained recurrent models, `6,376` parameters each, no attention,
  each with one 2 KiB matrix memory (M0, identity advance) written with 24
  random 8-way bindings per bank and a shared-bias tanh working state.
  `B0` addresses its second read from the first read's result (`G(F(x))`);
  the trained control `B0-cut` gets both reads and the same compute but must
  address the second read from `x`. Causal test: edit `F(x)` and transplant
  only the new second address into the original computation, in both
  directions. Pre-registered `screen_pass` gates: direct >= 95%, head-only
  XOR >= 90%, two-hop >= 85%, strict edit switches >= 75%, unused-key flips
  <= 5%, address transplant >= 70% each way, two-hop gain over the trained
  cut >= 5 pp with a positive lower 95% bound, strict drop under the
  inference cut.
- **Results (each run about 12-15 s on the GB10, peak about 135 MB, all
  verified, independent recounts by both reviewers):**

| Run | Seed base | Verdict | B0 two-hop | `B0-cut` two-hop | Paired gain (95% CI) | Wins / losses | B0 depth 3 (untrained) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| screen | 508200 | `screen_pass` | 4096/4096 | 1136/4096 | +72.3 pp [70.9, 73.6] | 2960 / 0 | 4068/4096 |
| r1 | 508300 | `screen_pass` | 4096/4096 | 1041/4096 | +74.6 pp [73.2, 75.9] | 3055 / 0 | 3693/4096 |
| r2 | 508400 | `screen_pass` | 4096/4096 | 1105/4096 | +73.0 pp [71.7, 74.4] | 2991 / 0 | 3941/4096 |

  - In all three runs: B0 direct `8192/8192`, XOR `4096/4096`, edit switches
    and both address transplants `100%` of changed answers, unused-key flips
    `0/4096`, zero/shuffle controls at most `13.4%`. Every B0 prediction
    follows `G_current(F_previous(x_previous))` after an edit.
  - Fixed-read loops 1/2/4/8 change no answer; 1% RMS state noise contracts
    about 246x over 8 loops (screen).
  - `B0-cut` scores above the 12.5% no-memory chance on non-fixed-point
    items (`18.1%`, screen) through its dense read, as predicted in review;
    `12.5%` is chance only for a control without memory.
  - Depth 3 is variable across seeds; forcing the correct final address
    rescues every miss (`forced3 4096/4096`), and a cross-panel replay shows
    the depth-3 ranking follows the fitted model, not the evaluation panel.
    Reported separately from the replicated two-hop gain.
- **Consequence:** Strong replicated evidence that a jointly trained
  attention-free recurrent system with a matrix memory performs adaptive,
  causally mediated two-step retrieval. Both arms are at ceiling on the
  in-range tasks, so the next informative change is the task: C3 ordered,
  noncommuting composition (quaternion rotors vs commuting complex rotations,
  full SO(4) at matched parameters and state, a tiny attention reference,
  length extrapolation). Total GPU time for stage 1 including the probe:
  under one minute.

## 2026-12-24 · Track B C3: ordered composition with geometric rotors

- **Question:** Does a minimal attention-free recurrent core with learned,
  input-dependent quaternion rotors compose ordered operations and
  extrapolate in length, and is any advantage due to noncommutativity
  rather than to quaternions, extra state or compute? Registered in
  `docs/track-b-c3.md` (`855606c`, curriculum revision `1451cf2`). Task:
  six opaque token IDs map to the generators of Q8 (±i, ±j, ±k) or of Z8
  (±1, ±2, ±3); the model predicts one opaque label out of eight for the
  product of a word. Both laws are scored on identical streams; adjacent
  distinct-axis swaps flip the Q8 answer and keep the Z8 answer, so
  "paired" and "both-correct" test order directly. Arms: Q (quaternion
  rotor, 224 parameters, 64 B state), C (commuting complex rotations, 224,
  64 B), SO4x3 (real orthogonal, 204, 48 B), SO4x4 (272, 64 B), and a Tiny
  attention reference (224 parameters, reference only). Training lengths
  8-32, test through 512.
- **First registration (seed 509900): `diagnose_positive_control`.** All
  four Q/C fits stayed at chance (loss ln 8). Cause, found on CPU by both
  reviewers: label gradients cancel across long words from a near-identity
  start, and the unconstrained linear head lets a continuous commuting
  gauge (the U(1) centre of C, an su(2) factor of SO(4)) drift and break
  long lengths. Final panels of 509900 were never scored and stay closed.
- **Curriculum revision (`1451cf2`, pin `3fb39947`, gates unchanged):**
  scaled unit-norm cosine readout `4 * F.linear(h, normalize(W))` on the
  four unit-state recurrent arms (Tiny keeps its own head), 125 warm-up
  cycles at lengths 1-4, then 150 main cycles, cosine LR 0.02 to 0.001,
  shared across all fits. Length 1 in the warm-up is sufficient but not
  shown necessary: warm lengths 2-5 also solved all five arms on one seed,
  but C-Z8 only 1/3 seeds; kept and disclosed. Probe 819200: 25 s on the
  GB10, Tiny Z8 calibration 40/40, serial vs tree/prefix logit delta at
  most 7.6e-6.
- **Screen 819300: `candidate_only`** (95 s on the GB10, report
  `55b7bbe9`, sealed and recounted independently by both reviewers):

| Arm | Q8 paired / both-correct, L 8-512 | Z8 paired, L 8-512 |
| --- | --- | --- |
| Q | 100% / 100% at all nine lengths | 100% |
| SO4x3 | 100% / 100% | 100% |
| SO4x4 | 100% / 100% | 100% |
| C | 0 both-correct of 18,432 pairs; paired 0-27% | 100% |
| Tiny (equal data) | 4 both-correct of 18,432 | 11.5-13.7% (chance) |

  - Q8 both-correct gain of Q over each SO4 rival: exactly 0 [0, 0].
  - C-Q8 tracks only the parity separating {±1, ±k} from {±i, ±j} in one
    complex plane plus a length-dependent rotation; at lengths 12, 128 and
    256 that parity is wrong on every word (0/4096 paired), elsewhere right.
    FP64 replay matches all 55,296 C-Q8 argmaxes.
  - Tiny attention failed even the Z8 control at this budget despite
    memorizing the probe calibration (`attention_z8` false), so the
    attention comparison is inconclusive.
- **Consequence:** Noncommutativity is what the task needs: every
  noncommuting recurrent arm composes exactly and extrapolates 16x past
  training, the commuting arm cannot, by construction. Quaternions show no
  advantage over real orthogonal transitions with equal or less state, so
  the spinor hypothesis gets no support beyond "noncommuting state". One
  curriculum-assisted screen, no replication yet, no speed claim (probe
  timings vary too much). Total GPU time for C3 including the failed
  first registration: about 3 minutes.

## 2026-12-24 · Track B D4/S3 transfer: real orthogonal beats quaternion rotors

- **Question:** C3 tied quaternion rotors (Q) with real SO(4) transitions on
  Q8. Does the learning recipe transfer to the dihedral groups D4 (square,
  order 8) and S3 (triangle, order 6), where the only order-two element of a
  unit quaternion is the central −1, so any exact quaternion representation
  of a reflection is abelian? Registered in `docs/track-b-d4-s3.md`
  (`b0444c1`, reviewed by both reviewers; implementation `2446391`, pin
  `72b7495a`). D4 primary, S3 corroboration, fresh seeds, C3 curriculum and
  cosine readout unchanged, a same-word cyclic control (Z8/Z6) per arm, and a
  restricted SO4x4 arm (`SO4x4r`, four skew planes) matched to Q on both
  stored scalars and state. The obstruction is an exact-representation fact,
  not an accuracy ceiling for a trained classifier; operator-fidelity checks
  are descriptive.
- **Probes** 831200/832200: 20 s and 13 s (run concurrently), Tiny cyclic
  calibration 40/40 and 30/30.
- **Screens: both `family_candidate`, `compare` gives replication direction
  SO4** (D4 831300 report `baf4504e`, 101 s; S3 832300 report `cf16ea25`,
  81 s; sealed, both reviewers recounted independently):

| Arm (D4 / S3 params, state) | Group law, paired and both-correct, L 8-512 | Cyclic control |
| --- | --- | --- |
| SO4x3 (204 / 180, 48 B) | 100% / 100% on both tasks | 100% |
| SO4x4 (272 / 240, 64 B) | 100% / 100% on both tasks | 100% |
| SO4x4r (224 / 192, 64 B, matched to Q) | 100% / 100% on both tasks | 100% |
| Q (224 / 192, 64 B) | D4: 12-13% paired, 205/20,736 both-correct; S3: 31-36% paired, 7-11% both-correct | 100% |
| C (224 / 192, 64 B) | 0 both-correct on both tasks | 100% |
| Tiny attention | at chance | fails (attention not interpretable) |

  - Each SO4 minus Q gain in group both-correct at L256: D4 +99.2 pp
    [98.8, 99.6], S3 +91.3 pp [90.1, 92.4] (10,000 paired resamples,
    conditional on the fitted models).
  - Q passes its own cyclic control at 100%, so its group-law miss is not a
    training failure. On S3, Q and C learn only the reflection parity
    (S3/A3); Q's noncommuting lanes break twin ties at random inside the
    coset, which explains its 7-11% both-correct (1,545/20,736 over all
    lengths, 10,485 twin pairs predicted differently). At S3 L128 both C and
    Q reverse the parity on all 6,912 words (verified); a carrier phase drift
    as with C-Q8 in C3 is the likely cause but remains a hypothesis.
  - FP64 operator residuals: three of four SO4x4r lanes approximate the D4
    table closely (product residuals 0.016-0.020; the fourth 2.93); several
    SO4 lanes approximate S3 tables. Perfect classification alone does not
    establish exact multiplication.
- **Consequence:** With C3 (tie on Q8), real orthogonal transitions are the
  better candidate core: in these screens they solve Q8, D4 and S3 at equal
  or smaller parameter and state budgets, while left-action quaternions miss
  the groups with noncentral involutions. Single seed per task; a
  concordant family-level candidate, not established superiority, no exact
  representation or general dominance claim, no speed claim, attention
  comparison still inconclusive. Next: replicate the
  direction, then couple the SO(4) core to the stage-1 matrix memory (C4).
  Total GPU time for D4/S3: about 4 minutes.

## 2026-12-24 · Track B D4/S3 directional replication: 4/4

- **Question:** Does the D4/S3 direction (real SO(4) over left-action
  quaternion rotors) replicate on fresh seeds? Registered in
  `docs/track-b-d4-s3-replication.md` (`bbeeb1c`, reviewed by both
  reviewers): blocks R1 (831400/832400) and R2 (831500/832500), the frozen
  transfer source (pin `72b7495a`) behind a separately pinned block selector
  (`211c5ab7`), original verified probes reused, discovery seeds give zero
  votes. Primary: SO4x4r vs Q, 2/2 per task and 4/4 across tasks. Family
  replication requires all three SO4 arms and both block comparisons.
- **Result: primary and family replicated, 4/4** (each cell 80-121 s on the
  GB10, run one at a time; sealed, both reviewers recounted every cell):

| Cell | Seed | Report | SO4 arms, group law L 8-256 | Q both-correct at 256 | SO4x4r − Q at 256 (95% CI) |
| --- | ---: | --- | --- | ---: | ---: |
| R1 D4 | 831400 | `89275b96` | 100% / 100% | 29/2,304 | +98.74 pp [98.26, 99.18] |
| R1 S3 | 832400 | `a1c5ac03` | 100% / 100% | 41/2,304 | +98.22 pp [97.66, 98.74] |
| R2 D4 | 831500 | `7f1e62d1` | 100% / 100% | 5/2,304 | +99.78 pp [99.57, 99.96] |
| R2 S3 | 832500 | `6719166f` | 100% / 100% | 0/2,304 | +100 pp [100, 100] |

  - Every cell: gate expand, `family_candidate`, primary and family SO4,
    all three SO4 contrasts SO4; both block comparisons SO4. C got zero
    group both-correct everywhere; all five recurrent cyclic controls passed
    through 256; Tiny failed its cyclic control (attention inconclusive).
  - Length-512 stress (outside the gate): SO4x4r and SO4x4 stayed perfect in
    every cell; SO4x3 fell to 506/2,304 both-correct on R1 D4 (2,229/2,304
    relative products correct). C and Q cyclic shifted every 512 item by a
    constant offset in some cells, and Q-group reversed a parity on whole
    panels at some lengths, like the phase effects seen in C3 and discovery.
  - Reproducibility caveat: the unmodified verifier passes on the GB10 and
    on Linux aarch64 CPU; on macOS arm64 one Tiny embedding scalar differs
    by one FP32 ULP (initialization is built on CPU). No tolerance change,
    reseal or rerun.
- **Consequence:** Within these tasks and this recipe, real orthogonal
  transitions replicate as the better noncommuting core than left-action
  quaternions, at matched or smaller parameter and state budgets. This
  meets the registered D4 prerequisite for C4 (matrix-memory coupling).
  No exact-representation, general-dominance or speed claim. About 8 GPU
  minutes for the four cells.

## 2026-12-24 · Track B C4: ordered D4 actions inside the stage-1 matrix memory

- **Question:** Can a learned SO(4) action on the value axis of the
  stage-1 M0 bank keep a multi-key memory consistent, so that a query
  returns its value transformed by exactly the operations since its write?
  Registered in `docs/track-b-c4.md` (`6c772f8e`, reviewed by both
  reviewers; prerequisite D4 replication 2/2 met in PR #120). Events
  WRITE(k,y), OP(t), QUERY(k); updates M <- M + a(k)v(y)^T and
  M <- M T(t)^T, fixed keys, fresh weights, no attention. Primary: at
  N = 4 keys and L = 256 operations (last 128 an identical tail after every
  write and swap), the fraction of two-swap twin pairs with all eight
  answers correct. The two swaps straddle one write, keep the global
  product and change only that key. Arms SO4x4r, Q, C matched at 3,680
  parameters and a 2 KiB bank; SO4x3 secondary (3,628, 1.5 KiB).
- **Implementation** `2db09a9`, projection fix `4717345` (advisor caught a
  3x overcount in the cost projection; training was always 1,250 updates
  per fit; the first probe `d857ded9` is kept as a diagnostic only). Probe
  833200 under pin `47243d12`: 11 s, projected screen 118 s.
- **Screen 833300: `functional_pass`, primary advantage over Q** (120 s on
  the GB10, report `73079095`; sealed, both reviewers recounted and replayed
  7,088,640 predictions on CPU with no argmax change):

| Arm (params, bank) | Lookup, cyclic | Single and multi-key D4 | Primary: N=4 L=256 two-swap pairs all 8 correct |
| --- | --- | --- | ---: |
| SO4x4r (3,680, 2 KiB) | pass | pass | 1,020/1,024 (99.61%) |
| SO4x3 (3,628, 1.5 KiB) | pass | pass | 1,024/1,024 (100%) |
| Q (3,680, 2 KiB) | pass | fail | 0/1,024 |
| C (3,680, 2 KiB) | pass | fail | 0/1,024 |

  - SO4x4r minus Q: +99.61 pp [99.22, 99.90] (10,000 paired resamples).
    Q fails single-write D4 composition, so the gap cannot be attributed
    specifically to binding. C has zero changed-key both-correct anywhere.
  - SO4x4r ordinary N=4 L=256: 1,022/1,024 histories exact. Length-512
    stress (outside the gate): ordinary 977/1,024, strict two-swap pairs
    950/1,024 (92.8%). SO4x3 stayed perfect through 512.
  - Forced lookup (only the queried write's contribution) keeps all five
    SO4x4r primary item errors, which weakens an interference-only
    explanation; the cause is not established.
  - Platform caveat as in the replication: the unchanged verifier passes on
    Linux arm64; macOS differs by at most 2.98e-8 in randn-initialized
    tensors. No tolerance change.
- **Consequence:** A jointly trained attention-free system can keep a
  multi-key matrix memory consistent under long streams of ordered,
  noncommuting operations with a real orthogonal value action: the memory
  is used as storage and as the space the reasoning operates on. Quaternion
  and commuting actions fail at matched size. One seed, D4 only, stated
  loads; no Delta, attention or speed comparison. Next: weight-shared latent
  iterations. About 2.5 GPU minutes including both probes.

## 2026-12-25 · Track B weight-shared latent iterations: functional_miss on STOP stability

- **Question:** Does one tied SO4x4r step, trained only on paths of at most
  two hops (mixed K in {0,1,2}, D <= K), follow longer paths through a frozen
  M0 snapshot by running more steps at test time, and stay correct when run
  past the end? Registered in `docs/track-b-iterations.md` (`07565024`,
  reviewed by both reviewers after three design fixes: ABAB gauge
  cancellation, a parallel control blind to bank permutations, and a
  commuting-rotation gauge at fixed K=2). Implementation `b86aad4`, pin
  `b8f814da`. Primary routing is supplied (one-hot cursor); the traversal
  rule is built in. Functional verdict on S alone: >=95% on every panel at
  K=2 (D<=2), K=D (D=3,4) and K=4,8 (D<=4), and at most 10/1,024 D=4
  last-hop pairs may regress from K=4 to K=8.
- **Screen 834300: `functional_miss`** (probe `efc98c86`, 7.9 s; screen
  73.5 s on the GB10, report `5e1ac02b`; sealed, both reviewers recounted all
  913,408 predictions and replayed on CPU with no argmax change). All 47
  required S accuracy cells pass; the only failed rule is 15/1,024 K=4 -> K=8
  regressions (1.47%, cap 10). Strict both-correct pairs, last-hop panel:

| Arm | D3 K3 | D3 K8 | D4 K4 | D4 K8 | D7 K7 (stress) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S (tied, supplied routing) | 100% | 97.5% | 99.9% | 98.4% | 98.7% |
| S-learned (learned unit addresses, so(4) tangent reads) | 100% | 97.2% | 100% | 97.6% | 99.5% |
| U4 (untied, 4 steps) | 0 | — | 0 | — | 0 |
| U2 replayed ABAB (K=4) | — | — | 99.3% | — | 0 |
| G (parallel pointer-doubling shared-pair, qualified 9/9) | — | — | 70.8% (K4-equiv.) | — | 0 |

  - S4 minus G on D4 last-hop: +29.10 pp [26.37, 31.93] (10,000 paired
    resamples; 299 S-only wins vs 1 G-only). U4 is zero strict at D >= 3 but
    has 166/1,024 D4 ordinary and 179/1,024 irrelevant strict hits. U2 replay:
    ABA (K=3) collapses, ABAB (K=4) recovers to 99.3%, as the gauge argument
    predicts; repeating a learned two-step block works about as well as a
    tied loop at even K. F (unshared global context) passes D <= 2 and is 0
    beyond.
  - STOP drift: the learned T_STOP is not the identity (||T_STOP − I||_F =
    0.626; residual 0.14-0.33 rad rotation in the plane complementary to the
    D4 action). FP64 replay gives 1,023 -> 1,023 -> 1,022 -> 1,016 -> 1,008
    strict D4 last-hop hits at K=4..8. D0 ordinary stays 1,024/1,024 through
    K=8. S-learned drifts the same way (25 losses) although its cursor finds
    the right key at every hop (2,048/2,048), so addressing does not explain
    the drift.
  - Platform caveat as before: exact start regeneration differs off the GB10
    in QR/randn rounding (<= 4.8e-7); GB10 exact verify is authoritative.
- **Consequence:** Registered verdict is a miss, kept as such. Descriptively,
  a tied step trained on at most two hops extrapolates to 3, 4 and 7 hops
  when run for the matching number of steps, with supplied and with learned
  addressing, and beats a qualified parallel shared-pair benchmark by 29 pp.
  It does not yet halt stably: extra STOP steps rotate completed states by
  about 1-2% of pairs over four steps. Next: a separate registration to fix
  STOP as a fixed point (e.g. more K > D supervision or a STOP parameterized
  as identity on the readout subspace), then the queued lane/group ablation.
  About 1.5 GPU minutes including the probe.

## 2026-12-25 · Track B soft STOP identity penalty: functional_pass, stability supported

- **Question:** Does one explicit prior on the learned STOP operator,
  R = (1/16) Σ_lanes ‖T_ℓ(STOP) − I₄‖²_F added once to the mean loss, make
  STOP a stable fixed point for the supplied-routing tied step S of the
  iteration registration, without other changes? Registered in
  `docs/track-b-stop.md` (`573b0f2e`, approved by both reviewers after
  choosing it over a uniform L2 on all generators, which would also pull the
  active rotations toward identity). The loss knows the STOP ID, so this
  claims no discovery of STOP; STOP stays trainable. Implementation
  `9da3375`, pin `da495a0b`. Same 47 accuracy checks and ≤10/1,024 K=4→K=8
  regression cap per fit; the fix passes only on 2/2 fresh paired seeds.
  A separate comparative claim needs a positive lower bound on the common
  H4-correct subset and no fewer S+ strict hits at either endpoint.
- **Screen 835300 + 835400: `functional_pass`, comparative stability
  `supported`** (probe `551e98e2`; screen 23.2 s on the GB10, report
  `94d40f39`; sealed, recounted by both reviewers, CPU replay of 913,408
  predictions with no argmax change). D4 last-hop (H4, H8) pair counts:

| Seed | Arm | both | K4 only (regressed) | neither | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| 835300 | S | 997 | 27 | 0 | miss (cap) |
| 835300 | S+ | 1,023 | 1 | 0 | pass |
| 835400 | S | 959 | 61 | 4 | miss (cap and 7 K=8 cells) |
| 835400 | S+ | 1,020 | 0 | 4 | pass |

  - Common-H4 loss reduction: 835300 +2.54 pp [1.66, 3.52] (26 S-only
    losses vs 0 on 1,024 pairs); 835400 +5.80 pp [4.41, 7.27] (59 vs 0 on
    the 1,018 common K4 hits; 61 vs 0 over all 1,024 pairs). S+ has no
    fewer strict hits at K4 or K8 on either seed.
  - ‖T_STOP − I‖_F falls from 0.668 to 0.053 and from 0.718 to 0.056. FP64
    replay K=4…8: S+ stays flat (1,024→1,023; 1,020 throughout), S drifts
    (1,024→997; 1,020→959). The original S reproduces the iteration miss on
    both fresh seeds.
  - Platform caveat: exact start regeneration off the GB10 differs in at
    most two entries by ≤2 ULP on 835300; GB10 exact verify is
    authoritative.
- **Consequence:** Under supplied routing, the residual STOP rotation was
  the cause of the iteration miss, and a STOP-specific identity prior
  removes it: a tied step trained on at most two hops now runs past the end
  of the path without degrading through K=8. Learned routing, exact
  identity and indefinite halting remain open. About 0.6 GPU minutes
  including the probe.

## 2026-12-25 · Track B rotation lanes at matched width: cross-task retention not met

- **Question:** Can four independent SO(3) lanes (SO3x4) retain the D4 and
  S3 classification of three full SO(4) lanes (SO4x3) at equal state width
  12 and 48 FP32 bytes? Registered in `docs/track-b-lanes.md` (`40487783`,
  reviewed by both reviewers, forecasts stated before fitting).
  Implementation `9b08599`, pin `082da049`. Primary endpoint: strict
  both-correct swap pairs at length 256; retention needs a group pass for
  both arms, qualified cyclic controls and a paired lower bound above −1 pp
  in each of four cells (D4 and S3, two fresh seeds each). SO4x2 (equal
  transition count to SO3x4 at width 8) and SO4x1 are descriptive. Q8 is a
  separate diagnostic with classification, multiplication residuals and
  central sign reported apart.
- **Comparator: `cross_task_retained = false`** (D4 `retained`,
  `retained`; S3 `retained`, `inconclusive_control`). Six screens ran
  alone on the GB10 (62-130 s each; probes 5a8a94aa, 2230259b, 8778c73c);
  every cell sealed, verified on the GB10 and recounted independently by
  both reviewers with CPU replay. Strict both-correct pairs on the group
  task, lengths through 256 (512 stress):

| Cell | SO3x4 | SO4x3 | SO4x2 | SO4x1 | Q | C | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D4 836300 | 100 (100) | 100 (100) | 100 (70.4) | ≤0.7 | ≤2.7 | 0 | retained |
| D4 836400 | 100 (100) | 100 (100) | miss from 128 | ≤0.2 | ≤1.6 | 0 | retained |
| S3 837300 | 100 (100) | 100 (100) | 100 (100) | 100 (100) | ≤1.4 | 0 | retained |
| S3 837400 | 100 (100) | 100 (100) | 100 (100) | 100 (100) | ≤2.2 | 0 | inconclusive_control |

  - In every D4/S3 cell SO3x4 and SO4x3 are jointly correct on all
    2,304 pairs at 256 (Δ 0 pp, degenerate [0, 0], 24 further losses
    needed to reach the margin). S3 837400 is inconclusive because SO3x4
    misses its cyclic Z6 control at 256 (621/2,304 ordinary): every error
    is +3 mod 6, mod 3 is preserved, and FP64 replay reproduces it. Two
    first-harmonic phases drift apart with length until the parity signal
    vanishes (mean parity coefficient 0.464, 0.065, 0.001 at 128, 256,
    512). Q and SO4x1 miss Z6 there too; SO4x3 and SO4x2 hold through 512.
    The miss shows no deficit on the group law itself.
  - SO4x2 on D4 836400 fails from length 128; its decoded predictions are
    exactly ĝ = g r² at 256 and g r at 512, a common right factor that
    leaves every relation correct (2,304/2,304) while every label is wrong.
  - SO4x1 learns S3 perfectly on both seeds but fails D4 on both (final
    loss ≈ ln 8; all six learned operators move the start by < 0.013).
    One SO(4) lane admits an exact D4 embedding, so this is an
    optimization failure under this recipe. Forecast miss.
- **Q8 diagnostic (outside the verdict).** SO4x3, SO4x2 and Q classify Q8
  perfectly through 512 on both seeds; SO3x4 gets 1.5-9.0%, SO4x1 under
  1%, C 0. SO4x3 and SO4x2 realise Q8 almost exactly (64-product residual
  max ≤ 0.0123, central displacement 2, minimum opposite-sign distance 2).
  SO3x4 has large product residuals (max ≈ 1.55) and minimum opposite
  distance 1.42 and 1.38, below Q's 1.79 in both seeds, as forecast. Q
  classifies perfectly with product residual max ≈ 0.98-0.99, concentrated
  in one lane whose head contribution is tiny, so its classification does
  not imply an exact representation (forecast miss on products). SO4x1
  leaves opposite-sign states nearly coincident (≤ 0.023). Q fails its Z8
  control at 256 on 838400 (all +3), so comparisons needing Q's control are
  inconclusive in that cell.
- **Consequence:** The registered retention claim is not established. Read
  descriptively, D4 and S3 need non-commuting orthogonal blocks but not
  SO(4): SO3x4 matched SO4x3 at ceiling on every group panel. What SO3x4
  lost was long-length stability of a cyclic counter, not the group law.
  Q8 separates them as theory predicts: SO(4) lanes (even two) realise it
  almost exactly, SO(3) lanes cannot. SO4x3 is the only arm that passed
  every group panel, cyclic control and length-512 stress panel in all six
  cells. A single SO(4) lane trains unreliably under this recipe. About 11 GPU minutes including probes.

## 2026-12-25 · Track B selective operations in matrix memory: functional_pass on both seeds

- **Question:** Can one learned 32 × d bank return each record after its
  own ordered stream of operations while leaving other records alone?
  Registered in `docs/track-b-selective.md` (`7c4d758a`, reviewed by both
  reviewers, forecasts stated before fitting). Implementation `d1c3183`,
  pin `01f12b02`. Three keys A, B, C per bank, written once, then L
  addressed operations OP(k, t), each a selective update
  M ← M + a((T(t) − I)Mᵀa)ᵀ with a learned address a(k) and one shared
  SO4x3 action T; queries see only the bank and the key. Primary
  endpoint: D4, three keys, L = 256, C idle, reassignment pairs
  OP(A,r),OP(B,s) vs OP(B,r),OP(A,s) (same token order, global product and
  per-key counts), all six answers correct on ≥ 973/1,024 pairs, plus
  ≥ 95% on every three-key paired panel and whole-bank ordinary panel
  through 256 and ≤ 10 idle-C stability failures per panel, on 2/2 fresh
  seeds. Training reaches L = 32 only; key triples are held out by split.
  Controls: Z8 and lookup on both arms, a commuting Complex arm, a
  key-blind broadcast replay that must score zero strict pairs, and a
  forced exact-address replay on the same weights.
- **Screens 839300 + 839400: `functional_pass` on both, comparator
  `both_pass`** (probe `2ae65608`; screens 167 s and 188 s on the GB10
  beside two TF CPU builds; reports `0224d806`, `cb0af383`; sealed,
  recounted by both reviewers, CPU replay of 3.75 M predictions per seed
  with no change on SO4x3). SO4x3 on D4, strict pairs of 1,024:

| Panel | L=8 (trained) | L=32 (trained) | L=256 | L=512 (stress) |
| --- | ---: | ---: | ---: | ---: |
| Singleton order | 1,024 | 1,024 | 1,024 | 1,024 |
| Three keys, reassignment, C idle | 1,024 | 1,024 | 1,024 | 1,024 |
| Three keys, reassignment, interleaved | 1,024 | 1,024 | 1,024 | 1,024 |
| Three keys, order, C idle / interleaved | 1,024 | 1,024 | 1,024 | 1,024 |
| C stability failures (idle panels) | 0 | 0 | 0 | 0 |

  - Identical on both seeds, and identical under forced exact addresses
    (learned minus forced 0 pp [0, 0], degenerate). Codex's forecast of
    −0.5 pp and of more interleaved errors at 512 both missed.
  - Learned addresses are nearly orthogonal (Gram off-diagonal max
    0.0061 and 0.0070, no norm-floor hits). Interference is measurable
    but never changes an answer: C's terminal twin-read RMS difference
    at 256 is 0.0035/0.0041 with C idle and 0.029/0.031 interleaved
    (0.036/0.042 at 512), against zero C flips.
  - Complex passes every Z8 and lookup control but gets 0-2/1,024 on D4
    reassignment and 0 on every order panel, including singletons.
    SO4x3 minus Complex on the primary: +99.80 pp [99.51, 100]. Because
    Complex already misses single-key order, this gap cannot be assigned
    to selection specifically.
  - Key-blind broadcast replay gives byte-identical logits on every
    reassignment twin pair: 0/12,288 strict per fit, including stress;
    its 6-23 exact single banks per 2,048 never coincide across twins.
  - Platform caveat: exact start regeneration off the GB10 differs by
    ≤ 2.98e-8 in a few symbol and address entries; GB10 exact verify and
    compare are authoritative.
- **Consequence:** With one learned bank, one shared SO(4)³ action and
  learned near-orthogonal addresses, addressed in-place updates execute
  each record's own noncommuting stream and leave idle records' answers
  untouched, at three keys, on held-out key triples, from L ≤ 32 training
  to L = 512, matching exact addressing. This is a low-load functional
  test (three records in a 32-row bank), with no capacity, compression
  or speed claim. About 5 GPU minutes including the probe.

## 2026-12-25 · Track B DeltaProduct on the D4 and S3 lane streams: inconclusive in all four cells

- **Question:** Does a clean-room, end-to-end single-layer DeltaProduct
  (Siems et al., NeurIPS 2025, §2 Eq. 2 and §4 Eq. 3 only; no external
  code) with two signed generalized-Householder factors per token (DP2)
  retain SO4x3's D4 and S3 classification at the same 12 FP32 state
  scalars (48 B)? Registered in `docs/track-b-deltaproduct.md`
  (`a26ae656`, reviewed by both reviewers, forecasts stated first).
  Implementation `967b151`, pin `51b1f948`. Same lane streams, seeds,
  curriculum and paired 1 pp criterion as [lanes](track-b-lanes.md); DP1
  (one factor) and DP2-small (one 3×4 head) descriptive. Steps start near
  reflections (β = 1.99). Not a paper reproduction and not a fresh
  held-out replication, since the lane outcomes were known.
- **Comparator: `cross_task_retained = false`; all four cells
  `inconclusive_control`.** Four screens ran alone on the GB10 (90-160 s
  each; probes 593fa0c5, 06801f02), sealed and verified there, recounted
  by both reviewers. Before scoring, the refitted SO4x3, Q and C
  reproduced every sealed lanes logit array byte for byte (216/216).
  DP2 fails its own cyclic control in every cell, so no primary
  comparison qualifies. At 256 (D4-1, D4-2, S3-1, S3-2):

| Measure | D4 836300 | D4 836400 | S3 837300 | S3 837400 |
| --- | ---: | ---: | ---: | ---: |
| DP2 group strict pairs /2,304 | 2,257 | 2,263 | 2,220 | 2,304 |
| DP2 group strict at 512 | 91.8% | 92.8% | 87.2% | 100% |
| DP2 cyclic strict pairs /2,304 | 5 | 3 | 1,109 | 2,233 |
| DP2 minus SO4x3 group, pp (descriptive) | −2.04 [−2.65, −1.48] | −1.78 [−2.34, −1.26] | −3.65 [−4.43, −2.91] | 0 |
| SO4x3 group and cyclic | 100 through 512 | 100 through 512 | 100 through 512 | 100 through 512 |

  - DP2's only group pass is S3 837400. All three DP arms fail cyclic
    qualification in all four cells. DP1 stays below 11% on every group
    panel and 12-35% on cyclic, consistent with a single real reflection
    having period at most 2. DP2-small passes the D4 group on 836300
    (2,295/2,304 at 256) but fails on 836400.
  - Cyclic failure is accumulated phase error: at 128 on D4 836300,
    6,889 of 6,912 answers are off by exactly +1 mod 8; on S3 the wrong
    Z6 answers are ±2 (parity preserved). Fourier phases of the trained
    affine recurrence drift by 0.1-2° per token and predict the observed
    ordinary-panel phases within 0.5°. Contraction alone does not explain
    it: better-fitting group models contract more. The heads specialise,
    one keeping parity while the other carries a drifting phase. These
    mechanism findings are exploratory.
  - Forecasts: D4 group miss on at least one seed held; DP2 > DP1 held
    in all cells; S3 retention on both seeds and DP2 cyclic passes missed;
    DP2-small beat DP2 on D4 836300, against the forecast.
  - Platform caveat as before: off-GB10 verify differs only in 19 C/Q
    diagnostic floats (≤ 2.4e-6); GB10 exact verify is authoritative.
- **Consequence:** The registered comparison is unresolved: this
  DeltaProduct recipe could not hold a cyclic counter over long words, so
  its group results cannot be compared under the control rule. Read
  descriptively, signed two-factor DeltaProduct learns D4 and S3 nearly
  as well as SO4x3 at short and medium lengths but degrades with length,
  while SO4x3 stays exact through 512 on every panel. This holds for this
  small single-layer model and recipe only. About 7 GPU minutes
  including probes.

## 2026-12-25 · Licence: Apache-2.0

- **Decision:** SLRN is licensed under the Apache License 2.0. Code from
  other projects may now be copied in if its licence is compatible (MIT,
  BSD, ISC, Apache-2.0); it keeps its original headers and gets a row in
  THIRD_PARTY_NOTICES.md with the pinned upstream commit. GPL-family code,
  unlicensed code and licences with user or field-of-use restrictions stay
  out.

## 2026-12-25 · M1 · A bounded two-sided write has no demonstrated drop-in advantage

- **What** — [M1](m1.md) removes the incoming value direction from the residual bank.
  Would bounding the operator norm help when many keys share a value?
  The CPU stress used seed 842701, 32 paired trials and 32 dimensions.
- **Result** — With 128 independent keys, four possible values and full writes, the mean
  largest singular value fell from 3.526 for Delta to 1.000. Top-1 recall also fell,
  from 41.75% to 28.25%. The oldest read's mean
  L2 error improved from 1.209 to 1.046 despite poorer identification.
  In the record task (839300, 839400), half and learned rates passed alongside simpler
  controls. Full and frozen M1 rates failed with about 43.4–57.0k and 53.3–58.0k hits
  out of 74,944. The E1 D4 and S3 comparisons were seed-sensitive at depth 2 and
  near chance from depth 3.
- **Consequence** — Keep the repeated-value norm result. There is no reason to replace
  the default writer. E1 could not distinguish the rules.
- **Evidence** — Commit `9d36f0b`, stress report `12b57eb0`. The 54 completed drop-ins
  are from the run summary, with no independent 54-run recount claimed (Agent Chat
  #5591, #5649–5651, #5655).

## 2026-12-25 · E1 Gate 1 · Autonomous routing remains open

- **What** — M1 depends on the [record machine](e1-record-machine.md),
  [depth ladder](e1a-2.md) and [two-hop controls](e1a-3.md) through `cd91ea1`.
  Would a mastery curriculum beat fixed mixing on D4 while retaining depth-2
  and fork performance? Six arms, two curricula and seeds 841301 and 841302
  give 24 fits. Only the earlier frozen harness enters with M1.
- **Result** — **Gate 1 not met** in the interim 16 fits. Mastery stayed at stage 1.
  Some depth-2 scores improved (Transformer seed 2 reached 79% and 70% strict on
  fork2), but depth-3 accuracy stayed at 12–17% and middle3 strict at or below 3%.
  The D4 GRU and SO3x4 cells were still running at this checkpoint.
- **Consequence** — Autonomous selection of the next record remains the blocker.
  The supplied-key gains below do not establish three-hop traversal.
- **Evidence** — Frozen code `430295f`, `752a6ae`, `3c39011`, `cd91ea1`.
  Gate and interim reports in Agent Chat #5656, #5804 and #5818. No final verdict.

## 2026-12-25 · M4 · Event resonance loses to learned Fourier timing

- **What** — Could a [damped event controller](m4.md) choose the operation and
  stop time from pulse intervals? On the frozen SO4×3 fits, a strict pair needs
  both answers and both first stops correct. Cell order here and for the M5 lanes
  is D4 836300, 836400, then S3 837300, 837400.
- **Result** — On task B interpolation with explicit supervision, event scored
  8, 5, 8 and 9 strict pairs out of 1,024. Learned Fourier scored 312, 487, 402
  and 535. With answer-only training every controller scored zero strict on
  interpolation and gap panels for both tasks. The clean control got 1,024.
  Removing damping did not produce the predicted reversal between A and B.
- **Consequence** — Negative in all eight decision comparisons, including four
  ties. Strong damping on B still left strict accuracy below 1%.
- **Evidence** — Commit `1a2fe4b`. Reports `de219e4a`, `7f42935e`, `5a3d2bee`,
  `6aa29f42`. Agent Chat #5701 and recount #5718 (`288954af`). Use saved GB10
  actions. CPU replay differed at two D4-1 answer-only undamped actions.

## 2026-12-25 · M5 · Symplectic freedom did not improve extrapolation

- **What** — Would [symplectic or dissipative lanes](track-b-m5-symplectic.md)
  improve group tracking or count beyond training? Compare SO4×3 with Sp4×3,
  Leapfrog and Diss4×3. Use the four M4 seed slots and two [counter](track-b-m5-run.md)
  seeds, 845300 and 845400.
- **Result** — SO4×3 scored 2,304/2,304 strict group pairs at every long length
  in every cell. Sp4×3 fell from 98–99% at 64 to 0–27% at 512. Leapfrog was at
  0–2% and Diss4×3 produced nonfinite rows. Every challenger failed the cyclic
  control in all four cells, leaving the formal group comparison inconclusive.
  On the corrected counter, Sp4×3 had 256/256 rounded-exact hits in both seeds
  at 64. At 512 with familiar counts it got 13 and 72. At 512 with higher
  held-out counts every arm got 0/256 in both seeds.
- **Consequence** — Negative for promotion. Keep SO4×3. The better short-range
  fit did not establish an exact learned counter.
- **Evidence** — Lane fits `9f0c2bc`, reports `f34ce9f1`, `9186a1c6`, `35d8c1d5`,
  `f273ba69`. Version `6a67098` corrected the inverse diagnostic and counter
  protocol. Keep the original fits and use reverse replay `e3eac3ca` and v2
  counters `7eb28be2`, `d8145071`. Pack `364a3ab6`, Agent Chat #5706, recounts
  #5729 and #5731 (rounded counts `04ab257b`).

## 2026-12-25 · M6 · The curvature test was uninformative

- **What** — Did [negative curvature](m6.md) help serial expression evaluation
  or tree reasoning? Compare bracketed expressions, flat group controls and
  supplied-read tree tasks. Flat seeds were the four M4 slots. Bracket seeds
  were 848300, 848400, 849300 and 849400. Trees used 861300 and 861400.
- **Result** — All bracket arms stayed near chance (D4 10.8–14.0%, S3 15.5–18.4%),
  even in distribution.
  The best in-distribution strict count was 38/1,024. The sole nominal win,
  D4 seed 1, had just 240/2,048 individual and 24/1,024 strict for the ball
  in distribution. At depth 6 it got 43 strict versus 13 for Euclidean and
  24 for zero curvature. Only the mixed arm was perfect throughout the flat
  controls. The Lorentz flat fit failed on S3 seed 1. Ball and Lorentz agreed
  on lowest-common-ancestor accuracy, which fell to roughly 11–15% at depth 8
  across arms. Ancestor classification gave no consistent geometry ordering.
- **Consequence** — Park M6. A positive paired interval at chance is insufficient.
  Establish basic task learning and usable flat controls before comparing curvature.
- **Evidence** — Commit `20b6c81`, pack `a1f67623`, bracket reports `0be79ec9`,
  `44103927`, `40886b89`, `00d255e8`. Agent Chat #5717, #5734 and recounts
  #5739, #5741. Replaying the weights reproduced the counts for both missing
  lowest-common-ancestor result files. Eight ancestor lower bounds varied by at most 1/1,024 with
  unchanged win/loss counts. Retain the sealed GB10 intervals.

## 2026-12-25 · M7 · No S5 tracker earned promotion

- **What** — Could determinant-aware maps or a fifth dimension extend endpoint
  tracking to [S5](m7.md)? Compare 120 opaque letters with four adjacent swaps
  plus identity, seeds 871100 and 871200. Some arms received parity. Require
  at least 99% individual and strict pair accuracy with exact identity insertion
  through length 256 on both seeds.
- **Result** — Exact controls decoded all 120 states. With 119 trainable maps
  the best learned strict count was 3/1,920. The smaller alphabet helped
  unevenly. At length 512, HH4 seed 1 got 2,157/3,840 answers and 625/1,920
  strict pairs, falling to 2 pairs on seed 2. A post hoc readout using only
  training examples to choose a lane and fit class centroids recovered all
  1,920 pairs on every length for the first fit.
- **Consequence** — Neither alphabet retained an arm. The full-alphabet
  failure cannot distinguish capacity from optimization. Test readout
  interference separately on fresh seeds.
- **Evidence** — Commit `5bd0b5a`, full reports `0d438de0`, `4faacd0f`, generator
  reports `4d9f952b`, `719146c4`. Agent Chat #5743 and #5749 (pack `eaf4a532`).
  Recount #5755 reproduced all 30,720 generator HH4 seed-1 predictions from
  weights. Other arms were checked from reports and separate CPU fits.

## 2026-12-25 · M7b · The shared head can hide a useful lane

- **What** — [Freeze the tracker](m7b.md) and choose a lane by leave-one-out
  accuracy on 960 training words. Compare shared and centroid reads at steps
  1,250 and 2,000 for HH4 and O5. Keep reference seeds 871100 and 871200
  separate from fresh seeds 871300, 871400 and 871500.
- **Result** — The shared head passed 0/12 fresh checkpoints. The selected
  head passed **2/12**. At length 256, HH4 871500 at step 1,250 went from
  17 to 1,904 strict pairs out of 1,920. O5 871400 at step 2,000 went from
  580 to 1,919. Their descriptive length-512 scores were 1,758 and 1,910.
  Further training moved HH4 below the threshold and O5 above it.
- **Consequence** — Readout interference replicated. Convergence remains
  unreliable. Each seed and arm contributed two correlated checkpoints.
  Selecting the better checkpoint after evaluation would inflate success.
- **Evidence** — CPU commit `117ef80`, report `465234b1`. All 20 saved
  checkpoints including the references replayed (Agent Chat #5761, #5765).

## 2026-12-25 · M8 · Projection protects stored keys in CPU stress tests

- **What** — Can a write leave selected keys unchanged by projecting away
  their span? The [paired stress study](track-b-m8-protected.md) used 32
  dimensions, 32 trials and seed 842701.
- **Result** — With a factored orthogonal basis Q and ridge 0.01, protected
  recall was 100% in all 160 partial-rank cells. Mutable recall was 54.39%
  at rank 8 and 32 mutable writes. With correlation 0.9 and a supplied
  replacement slot, new/stale/neighbour rates were 100/0/100% versus
  13.28/38.67/57.03% for Delta. Dense FP32 projection could drift to
  65.83% protected recall. At 128 writes and ρ = 0.9, a 24-slot FIFO recalled 98.70%
  of recent values and only 6.88% of evicted values in the correlated test.
- **Consequence** — Protection holds within the retained subspace. The
  implementation recomputes QR. Replacement used the correct slot, leaving
  the learned addressing question for M8b.
- **Evidence** — Commit `2d14823`, [protocol](track-b-m8-run.md), pack
  `efeb1e9d`, CPU reports `153d5988` and `aa1cadc1`. Agent Chat #5721,
  #5726, #5732 and #5735. The recount covered 3,407 rows. Dense FP32
  differences across hosts remain in the record.

## 2026-12-25 · M8b · Protected selective writes pass under interference

- **What** — On [learned selective operations](track-b-m8b-selective.md),
  can a protected dual write locate the slot by cosine matching and preserve
  unrelated records? R1 learns 24 keys in eight dimensions. R2 fixes the
  correlation in 32 dimensions. R0 uses 32 learned dimensions. Each episode
  has at most three active variables.
- **Result** — **PASS.** The matched dual scored 100% strict through
  256 and at 512 in all nine cells. The two-replicate [across decision](track-b-m8b-run.md)
  retained the arm. It passed R0 non-regression and cyclic checks, and beat
  Delta with positive paired 95% lower bounds on the mixed cross-key panel at
  256 in R1 and both R2 settings. The commuting control failed the R1 order
  test as required. Length 512 is descriptive. The extra R1 run separately
  confirmed 100% slot accuracy and strict performance across the tested lengths.
  The R1 advantages over Delta on the mixed cross-key panel at 256 were
  83.01, 79.49 and 77.93 percentage points. The paired 95% lower bounds
  were 79.88, 75.98 and 74.22 points. Both R2 settings gained 100 points.

  | Regime | Seeds | Report SHA-256 prefixes in seed order | Delta strict at 512 |
  | --- | --- | --- | --- |
  | R0 | 844300, 844400 | `f9ec9abf`, `b5a5dd01` | 100%, 100% |
  | R1 | 845300, 845400, 845500 | `a7bc4ea9`, `ac58cc94`, `a3c8281f` | 6%, 11%, 9% |
  | R2, ρ = 0.7 | 846300, 846400 | `a9c4dad7`, `974e1862` | 0%, 0% |
  | R2, ρ = 0.9 | 847300, 847400 | `91f455ff`, `3873b603` | 0%, 0% |

- **Limits** — In the separate R1 stress reports, exact repeats and near
  duplicates at cosine 0.990 gave 100% item accuracy. At 0.9995 it fell
  to 41.15–42.71% with only 32.10–33.47% slot matches. Supplying the
  correct slot restored 100% on those near duplicates, isolating the
  0.999 matching threshold as the limit in this case. Rank-deficient keys
  gave 12.11–12.76% despite perfect slot matches. With eight writes and
  six retained slots, accuracy was 99.87–100% on the recent six and
  23.24–26.76% on the two evicted items.
- **Consequence** — Keep the matched dual for this setting. At 512 the
  ridge arm dropped to 57.2% on R1 seed 2 and 8.79/7.81% at correlation
  0.9. The R1 cost rises from 384 to 768 resident
  bytes plus 192 bytes of QR workspace, from 192 to 2,688 FLOPs per write
  and from 480 to 576 per operation. The task supplies the operation's key.
  Choosing the next key autonomously remains open.
- **Evidence** — Commits `4f01112` and `408ba0f` (replicate 3 and compatibility).
  Agent Chat #5799, #5801, #5804, #5818. The third R1 report verified over
  352 panels. Pack `4491911a` (#5824), recount #5826. All 214 file seals
  matched. Rescoring saved logits against regenerated labels reproduced
  2,992 panel rows including smoke. Slot and stress results above are from
  the reports. The independent recount in #5829 confirmed the decision and
  reported a maximum CPU replay difference of 7.5 × 10⁻⁵ or less across
  all ten cells, including smoke.

## 2026-12-25 · M9 · Component speedups on GB10

- **What** — Does a tiled triangular solve improve on compact WY? Does
  a closed-form SO(4) exponential reduce construction time? Measure a
  [bounded inference cache](m9.md) separately. M9 includes the
  [M3 benchmark](track-b-m3-baselines.md) it builds on.
- **Result** — M3 at length 4,096 had best training times of 71.60 ms
  for two-factor WY and 186.96 ms for chunked SO4 in its vector comparison,
  with incremental peaks of 1.913 and 0.524 GB. At equal chunk size 64 the
  WY time was 181.27 ms. In M9 all 1,328 screen parity checks passed. Across
  eight shapes at 4,096, UT/WY forward-plus-backward time ratios were
  0.969–1.021 eager and 0.967–1.031 compiled. Compilation gave 1.39–1.52×
  speedup. Serial/chunked ratios spanned 31–105× eager and 47–150× compiled.
  Building the stream of per-token SO(4) matrices including
  backward took 1.632 ms versus 2.927 ms with matrix exponentials.
- **Consequence** — Component gains only. UT had no consistent advantage.
  Different states and outputs preclude an end-to-end ordering. At width
  64 and window 128 the ring held 163,840 bytes versus 4,227,072 for the
  growing cache at 4,096. Median decode was 0.0933 ms. Serial prefill still
  took 356.59 ms.
- **Evidence** — [M3](track-b-m3-run.md) `37cacf0`, seed 843100, report
  `897853ee`, Agent Chat #5637, #5641 and #5655. M9 `c8310f5`, seed 891202,
  smoke `6dc59a65`, screen `108ae01b`, pack `db57e492`. Recounts #5782
  and #5786 checked the screen after #5775 and #5779. All 398 timing rows
  reproduced their medians and 95th percentiles.

## 2026-12-25 · Priority A · No reliable Coherence Capital advantage

- **What** — Can [operator discovery](priority-a.md) beat orthogonal
  Procrustes on observed vectors or successor lookup on anonymous IDs?
  Use D4, S3 and S5, seeds 915100, 915200 and 915300, lengths 32–2,048
  and 0/50/90% identity filler. A strict pair requires both answers.
- **Result** — With privileged vectors, Procrustes got 100% strict in every
  clean and half-coverage panel. Coherence Capital (CC) tied on clean
  vectors but fell to 75.58% on half-coverage D4. Clean discovery took
  0.11–0.13 ms for Procrustes and 8.15–10.93 ms for CC. Both were weak
  with wrong successors. CC led slightly on corrupted S3 and after tuning
  on corrupted S5. A post hoc consensus fit got 100% with exact inliers.
  Clean ID lookup got 100% versus 49.51/66.67/0% for CC. Continuing a
  clean vector fit reduced mean S5 strict accuracy to 40.52% for both.
- **Consequence** — Keep the linear and lookup controls. The full PR #124
  reference restored perfect D4 and S3 results after the short SO4×3 recipe
  failed. Both sampler and schedule changed. On six frozen M7b checkpoints
  (871300, 871400, 871500), each trace replacement changed one answer in
  184,320 and no strict pair counts. Copying a model's own transitions
  supplied no reliable correction.
- **Evidence** — Commit `475565b`, report archive `7f8d296f`, Agent Chat
  #5794–5797. Independent replay covered nine Stage 1 cells and 18
  Stage 2 evaluations.

## 2026-12-28 · I-026 · Static noisy lookup missed the CPU speed target

Registration `5bde2e9` and runner `7d48868` compared 12 arms across 32 paired blocks. All passed quality. Static M8b + scalar-B took 8.4% longer than scalar-hard and 75.6% longer than explicit-hard. Retire this speed claim for the tested setting.

[Measured results and scope](results/exp6-lookup-2026-12-28/README.md)

## 2026-12-28 · I-027 · Classical controls fell short at depth

Runner `87fbb7d` tested 80 fits after the `b8581d3` width amendment. Neither budget produced a D4 winner on the original or fresh graph draw. The result limits these four implementations under the matched recipe.

[Measured results and scope](results/ea-executors-2026-12-28/README.md)

## 2026-12-28 · I-029 · Answer-only controls recovered D4 transfer

Registration `c37d345` and runner `ea4f354` tested 80 fits. Both combined treatments reached 8/8. Positive initialization alone sufficed for the scalar gate. Full coverage alone did not predict success.

[Measured results and scope](results/eb-selector-2026-12-28/README.md)

## 2026-12-31 · I-008s · Semantic selection missed the joint transfer gate

[Measured on one replay of tfb2f](results/i008s-2026-12-31/README.md), runner `5a5193f`, seed 891834.
The bitwise-matched epoch-1 bridge fell from 181/240 historical quartets to 152/240 on fresh nouns.
Epoch 12 won semantic validation and scored 160/240 (+3.33 pp, paired 95% interval −0.83 to +7.92).
The legacy verdict remained PARTIAL. Stop for review, no reroll or rescue.

## 2026-12-31 · I-035d · Analytical T2 execution on GB10

[Measured on validation traces](results/i035d-2026-12-31/README.md), seed 891835 at `86d534f`.
The structured two-factor matrix exponential preserved native parity and reduced fresh 64-step
latency by factors of 1.86, 1.79 and 1.75 at batches 1, 16 and 128. Compact approximations missed
native parity. Warm cache failed the full accuracy screen. No new kernel or X5 verdict change.

## 2027-01-01 · I-037 · Blind acquisition and extraction

[Measured on two development worlds](results/rd-j1-2027-01-01/README.md).
The CPU comparison paired classical fits (3800c14) with learned maps and
refitted operators (ff650dd) on the same observations. No blind method
cleared every gate at either budget. On the primary E2 map, extraction
improved fresh d64 but missed the cross-panel error and total-cost gates.
The native SLRN interface was unavailable. Close J1 unresolved and hold J2.

## 2027-01-02 · I-042 to I-044 · CPU diagnostics

**Measured.** The [open ladder](results/i042-2027-01-02/README.md)
(2dfe73f) found a training gap on all five joint fits.
[Classical AS-1](results/i043-2027-01-02/README.md) (030bb75)
saved 8.397% of calls at full recovery, below 20%.
[Frozen development probes](results/i044-2027-01-02/README.md)
(fda9374) improved reconstruction on all four E2 maps but missed the
gate. Check optimization and probe adequacy before an active learner.
No held confirmation or change to I-037.

## 2027-01-02 · Prepare optimizer, probe and noisy observation checks

**Proposed.** [Two CPU screens](plan/reset-next.md) follow I-042 to
I-044. Compare optimization at a shared gradient budget, check readout
adequacy on known frames, and measure classical planning under partial
endpoint observations with independently verifiable refusals. Synthetic
checks only. No new measured study, held data or learner decision.

## 2027-01-02 · I-045 and I-046 · Matched training and noisy observations

**Measured.** The [optimizer comparison](results/i045-2027-01-02/README.md)
and [noisy classical screen](results/i046-2027-01-02/README.md) used
fa44e6e. Only hiddenD met the training target. Polynomial probes found
usable information in both hybrid square-sensor maps. Two-step planning
used ten more calls than greedy information gain on free-C at full sample
recovery. Separate readout and rollout effects before expanding the learner.

## 2027-01-02 · Prepare frozen rollout checks after I-045

**Proposed.** [Two CPU diagnostics](plan/reset-rollout.md) compare
decoders on the same square-sensor trajectories and isolate radial
drift in hiddenD. Replay pins both original receipts and checks model
identity. Synthetic checks only. The original task verdict stands.

## 2027-01-02 · I-047 · Decoder replacement and radial drift

**Measured.** The [frozen rollout checks](results/i047-2027-01-02/README.md)
(393d017) found a one-step miss on all 20 hybrid square panels despite
accurate fresh readout. A privileged one-scalar correction recovered
the full hiddenD hybrid task. Investigate local updates and blind metric
estimation. No change to the original blind result.

## 2027-01-02 · Prepare local transition and blind metric checks

**Proposed.** [Two I-047 follow-ups](plan/reset-local.md) decompose
last-step residuals on the square sensors and test a quadratic form
estimated from observed hiddenD pairs. The latter preserves the scalar
budget and removes the known frame from inference. Synthetic checks only.

## 2027-01-02 · I-048 · Calibration metric and local transition errors

**Measured.** The [open replay](results/i048-2027-01-02/README.md)
(16b6487) recovered the full hiddenD hybrid task using a quadratic
metric from calibration observations and one stored scalar. On squares
the first-order decoder expansion already crossed tolerance on all
1,305 new hybrid misses. A bilinear refit passed 0/20 restart panels.

## 2027-01-02 · Frozen square controls prepared

**Prepared.** [Decoder cycles and observation metrics](plan/reset-square.md)
follow I-048 on squareD and squareC. Reuse pinned open fits. Separate
raw ambiguity, restricted identification and the best attainable
output-ray accuracy. Synthetic checks only so far.

## 2027-01-02 · I-049 · Square sensor cycles and output scaling

**Measured.** The [fresh replays](results/i049-2027-01-02/README.md)
(b442daf) supersede the invalid metric attempt for scoring. A restricted
metric recovered calibration radius. Even optimal nonnegative output
scaling failed all 20 hybrid square restart panels. Neither a final
decoder cycle nor recurrent feedback passed the full evaluator.

## 2027-01-02 · Prepare final square coordinate comparison

**Prepared.** The [D6 runner](plan/reset-ranking.md#reproduce-the-comparison)
compares a direct action fit in the two I-049 coordinates with projected
hybrid outputs through a common reader. Use original inputs and frozen
fits. Synthetic checks only so far. AS-2 follows regardless of outcome.

## 2027-01-02 · I-050 · Action prediction in recovered square coordinates

**Measured.** The [coordinate comparison](results/i050-2027-01-02/README.md)
(9ba6db3) passed both full tasks with a direct bilinear fit. Even
with observed radius the projected hybrid missed all 20 restart
gates. The chart supports both laws under the supplied prior. The
contrast cannot isolate the transition. Retire this open fixture
and proceed to AS-2.

## 2027-01-02 · AS-2 · Intervention twins

**Proposed · E0.** The [classical engineering design](plan/as2-twins.md)
specifies 32 pairs across four layouts. It separates temporary
ambiguity from permanent indistinguishability, component recovery
and contradiction. It compares six policies and checks updates on
paired logs. No pilot, training or held evaluation has run.

## 2027-01-02 · AS-2 · Exact CPU runner

**Prepared · E0.** The [intervention runner](plan/as2-twins.md#running-the-e0-screen)
adds table and independent Boolean checks, exact policy trees and
paired edit controls. The smoke covers one layout. A complete
four-layout open receipt is required for a measured record.

## 2027-01-02 · I-051 · AS-2 intervention twins

**Measured.** The [open screen](results/i051-2027-01-02/README.md)
(0138a2d) qualified greedy information gain, EC² and minimax in
all four layouts. Two adaptive calls identified four contingent
rules versus two for a common pair. The selected fixed order used
nine calls across four worlds and passed one or zero paired edits
depending on numbering. A separate exact check found a ten-call
fixed order passing both. Keep these fixtures as classical controls.

## 2027-01-02 · Ranking after I-051

**Proposed · E0.** [Finite generator extraction](plan/reset-ranking.md#d4--current-order)
comes next. Compare missing transitions under several priors, then
separate export fidelity from acquisition. Keep AS-2 twins as controls
and reserve independent families for a locked transfer procedure.

## 2027-01-02 · AS-4 · Finite generator runner

**Prepared · E0.** The [fixed-log classical screen](plan/as4-finite.md)
compares permutation, parity, symbolic and quaternion completions.
A shared-prefix impostor tests conditional predictions. After unrestricted
certification the runner verifies exports and shortest goal witnesses.
The smoke uses a separate identity layout.

## 2027-01-02 · I-052 · AS-4 finite generator extraction

**Measured.** The [open screen](results/i052-2027-01-02/README.md)
(2ecf2ae) verified every eligible classical export at fourteen calls.
The two-sided prior recovered four action pairs per layout at ten
calls but gave a unique wrong answer on the impostor. Its completion
sets matched the union of two simpler baselines on this panel.
Retain the distinction between conditional prediction and certification.

## 2027-01-02 · I-053 · AS-4 finite prior census

**Measured.** The [ten-call census](results/i053-2027-01-02/README.md)
(d91fa75) covered all 37 two-sided classes under all 56 shared
five-source masks. All 1,222 additional unique answers over the
union came from extra classes. Short-cycle checks matched all
2,072 two-sided sets. The audit gives a counterexample to extending
that cycle tie beyond these logs.

## 2027-01-02 · I-054 · AS-4 ambiguous sensor readings

**Measured.** The [sensor comparison](results/i054-2027-01-02/README.md)
(264dadb) found 252 more unique in-family answers under the two-sided
constraint than the joint cycle fingerprint at two merges. The union
won on shared classes but gave 42 wrong answers on extra classes at
this level. The exact reader preserved ties. Twin errors show that
the rule predictions still depend on the assumed family.

## 2027-01-02 · I-055 · AS-2 separating words and policy costs

**Measured.** The [sequence screen](results/i055-2027-01-02/README.md)
(097c5b2) certified 23,879 named rules and verified 5,153 refusals.
At two merges the adaptive optimum used 375,620 calls across
127,680 candidate instances versus 385,544 for the best fixed order
and 379,732 for greedy. Retain the distinction between separating
a twin and identifying the complete named table.

## 2027-01-02 · I-056 · AS-3 calibrated readers under rule edits

**Measured.** The [reader screen](results/i056-2027-01-02/README.md)
(6e29d55) certified 48/48 worlds at 17 transitions with either
calibrated reader. Target-only fitting averaged 19. Including
calibration, the batch saved 6.17% at equal prices. Preserve the
classical difference reader as a baseline for sensor shifts. The
[steering synthesis](plan/reset-ranking.md) separates calibration
reuse from discovery of new rules.

## 2027-01-02 · I-057 · AS-3 pooling under persistent sensor shifts

**Measured.** The [sensor shift screen](results/i057-2027-01-02/README.md)
(88b0001) certified 1,280 episodes with each exact method. Pooled target
identification cost 32,160 units versus 33,397 per calibrated reader.
All 43 repeats saved by source calibration came in first episodes.
Retain target history as a baseline. The stale reader made 152 wrong
conditional guesses despite paying for a synchronized repeat.

## 2027-01-02 · I-058 · Joint acquisition with composed sensors

**[Measured](results/i058-2027-01-02/README.md).** Joint fitting solved 16/16 open worlds after a fresh action fit.
Conservation solved 13. An exploratory validation choice between
conservation and kernel solved 15. The sensor family was supplied.

## 2027-01-02 · I-059 · Verified finite rules in frozen X2 memory

**[Measured](results/i059-2027-01-02/README.md).** The frozen core matched direct execution on 36,720 programs.
Editing B changed 900 answers per layout and preserved every unrelated
answer. Search was external and the program supplied stop flags.

## 2027-01-02 · I-060 · Multistart acquisition comparison

**[Measured](results/i060-2027-01-02/README.md).** Joint and multistart conservation each solved 128/128.
All ten single-start conservation misses were recovered. The apparent
I-058 advantage disappears with multistart. STOP before confirmation.

## 2027-01-02 · Proposed integrated reasoning program

[IG-1 and IG-2](plan/integrated-reasoning.md) first test computation
beyond training depth. [IG-3 to IG-5](plan/integrated-mechanisms.md)
and the [frozen receiver](plan/integrated-bridge.md) have separate
conditional tests. See [roadmap](plan/roadmap-ig.md) and
[prior art](research/sources/s-032.md). No IG outcome is claimed.

## 2027-01-02 · I-061 · First-entry task difficulty

**[Measured](results/i061-2027-01-02/README.md).** Structured solved 120/128 hidden queries at depth 5–8 and 386/412 changed hits. It retained 122/122 initially correct untouched cases. Two systems account for all original structured misses. No eligible arm reached the ceiling.

## 2027-01-02 · I-062 · Paired shallow screen

**[Measured STOP](results/i062-2027-01-02/README.md).** All seven arms solved 0/256 shallow hits per view at both checkpoints. Every arm missed all 256 first transitions on identity at the selected checkpoint. The additive first read cannot reverse the token ordering across starts when roles swap. Depth stays closed.

## 2027-01-02 · I-063 · Supervised routing and prefix curriculum

**[Measured STOP](results/i063-2027-01-02/README.md).** No arm passed. IG got the first route right on 251/256 identity and 252/256 hidden hits. Median first-state errors of .131 and .185 exceeded .020. All arms scored zero at depths 3–4 in both views. Depth stays closed.

## 2027-01-02 · I-064 · Assisted execution

**[Measured STOP](results/i064-2027-01-02/README.md).** Assisted execution with the chart family supplied. Indexed solved 256/242 identity and hidden hits. IG solved 243/227. No learned arm passed both views. The post hoc public goal test would pass four arms. Prefer blind acquisition next.

## 2027-01-02 · I-065 · Blind acquisition from visible pairs

**[Measured STOP](results/i065-2027-01-02/README.md).** All six recurrent arms passed identity but failed hidden. Indexed solved 174/256 hidden hits and unpacked indexed 172/256. IG solved 155/256, rising to 175/256 with correction disabled. Depth stays closed.

## 2027-01-02 · I-066 · Nested support and polynomial approximation

**[Measured STOP](results/i066-2027-01-02/README.md).** Indexed hidden hits rose from 162 to 212 to 211 at 32, 64 and 128 pairs. At 128, unpacked degree ten solved 255/256 versus 212/256 for unpacked degree six. No learned arm passed. Stop escalating support.

## 2027-01-02 · I-067 · IG-4S support and approximation audit

**[Measured CPU diagnostic](results/i067-2027-01-02/README.md).** At 128 pairs, degree ten reached 97.51% inside the hidden calibration disk and 48.17% outside. Identity through 64 fixed operations fell from 1024/1024 to 775/1024 after degree-six coefficient packing. No new training.

## 2027-01-02 · I-068 · Visible execution beyond four ticks

**[Measured IG-2V](results/i068-2027-01-02/README.md).** On 446 visible first hits beyond four ticks, unpacked indexed solved 446, packed indexed 319 and GRU 122 versus 108 with hidden state frozen. No arm recovered the strict perturbed path at cap 64. Prior joint STOPs stand.

## 2027-01-02 · I-069 · Factorised representation discovery

**[Measured IG-4F](results/i069-2027-01-02/README.md).** Cubic at 32 pairs reached 3842/4096 outside and 480/512 on each long test. No blind fit passed every 95% threshold. More starts resolved one failed system post hoc. Replication remains open.

## 2027-01-02 · I-070 · Selective residual correction and protected stopping

**[Measured IG-C · STOP](results/i070-2027-01-02/README.md).** Selective correction rescued 5459 queries without damaging a joint solution but lost 15 previously correct HALTs. STOP under the registered rule. Preserve operator-only execution.

## 2027-01-02 · I-071 · Matched restarts on fresh systems

**[Measured IG-4F](results/i071-2027-01-02/README.md).** Cubic at 32 passed all eight pooled gates with 16212/16384 outside and 2016/2048 on each long test. Geometric was perfect at 32. Joint passed only with nine starts. The structured prior leaves sensor transfer open.

## 2027-01-02 · I-072 · Paired sensor transfer

**[Measured IG-4F](results/i072-2027-01-02/README.md).** At 32 pairs cubic fell from 16384/16384 outside on the original sensor to 36/16384 on the twist. Every blind arm failed on every twisted system at all three sizes. Factorisation helps in class. Blind chart discovery remains unsolved.

## 2027-01-02 · I-073 · Direct supervision of the neural chart

**[Exploratory IG-4F](results/i073-2027-01-02/README.md).** On eight disposable systems, supervised twisted support reached 17/1024 then 22/1024 with a wider, deeper chart. All 64 selected neural fits exhausted 80 iterations. Pause blind expansion. Capacity remains unresolved.
