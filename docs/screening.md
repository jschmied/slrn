# G2a screening on one GPU

**STOP.** The [A-T shifted controls](results/at-shift-2026-12-18/README.md) missed one negative-control bound.
The recorded procedure does not authorize a retry. The separate
[v2 confirmation](at-shift-runbook.md) has its own isolated runner.

Use Python 3.12 and the pinned PyTorch version. Install the project in editable mode
from a clean checkout and run from its root. Keep the same code, device, software
versions, batch sizes and output directory across restarts.

## Approved A-K single-write v1

**Completed at 31/32.** [Neither candidate passed](results/ak-single-write-screen-2026-12-18/README.md).
The 41/42 repeat is ineligible. The commands below document the frozen
procedure for reproducibility.

Before opening any stream, check the [frozen amendment](ak-single-write-proposal.md)
on one CPU thread with `python -m slrn.single_write_derivation --check`.
This replays 68 hand-built comparisons with fixed binary64 inputs and
exact reference digests. Each FP32 coordinate must be within
`2e-5 + 2e-5 * abs(reference)`. To capture a local reproduction from
the source checkout, use `--derive /tmp/ak-local.json` with a fresh
destination. Environment and rounding differences can change the local
file digest. Keep the [committed record](../slrn/ak-single-write-v1.json)
and the original v1 gains unchanged.

Use one output directory per seed pair. The ten-arm screen starts with

```sh
python -m slrn.single_write_screen --root runs/ak-single-write-init31-data32 --device cuda --eval-batch 32 --init-seed 31 --data-seed 32
```

The runner checks device parity and restart on hand-built inputs, replays
prior audits through seed 22 and writes `single-write-audit.json`. The two
validation controls select 977 or 2,442 updates for all arms. To resume,
use the same command and root. Keep the checkpoint files, reports, paired
rows and `single-write-summary.json` together. The summary records the
chapter 6 controls, both candidate outcomes and descriptive contrasts.
Only a passing 31/32 screen produces a valid `single-write-pass.json`.

If neither candidate passes, stop. For a pass, run the following command
once. It rechecks the first screen against its evidence and replays its
full audit before opening seed 42. The eight original arms return with
only the passing candidates. The `replicated` list names candidates that
passed both screens. Neither run establishes a G2b result.

```sh
python -m slrn.single_write_screen --root runs/ak-single-write-init41-data42 --device cuda --eval-batch 32 --init-seed 41 --data-seed 42 --screen-pass runs/ak-single-write-init31-data32/single-write-pass.json
```

The preflight reports persistent bytes separately from additional logical
forward work per query per block. A0-abs takes 256 absolute values.
D1-relative adds 1,088 scalar adds or multiplies, 16 square roots, 16
negations and 32 divisions. Named FP32 temporary sizes describe tensor
shapes, excluding allocator effects, kernel scratch and backward storage.
See each report for the measured training peak on CUDA and the separate
training and evaluation wall times. These figures do not isolate kernel
time or imply a speedup.

## Approved A-K read gain v1

The [amendment](ak-read-gain-proposal.md) applies only to A-K. A-T remains
stopped. The [calibration record](../slrn/ak-read-gain-v1.json) fixes the
two gains for A0, D0 and D1. The runner checks its exact file SHA-256.
For a CPU reproduction, use a clean checkout of `e9521b8` with the recorded
environment and run `python -m slrn.calibrate_gain /tmp/ak-replay.json`
with a new destination. Compare the public input hash, ratios and gain bits.
The reproduction uses the 64 calibration histories only.

For the [single D0 replication](ak-read-gain-replication.md) use the
fixed 21/22 pair and a separate output root.

```sh
python -m slrn.gain_screen --root runs/ak-gain-v1-init21-data22 --device cuda --eval-batch 32 --init-seed 21 --data-seed 22
```

The following command selects the original 11/12 screen, which is complete.
Only those two seed pairs are accepted. To resume an interrupted run,
repeat its exact command on the same revision and root.

```sh
python -m slrn.gain_screen --root runs/ak-read-gain-v1 --device cuda --eval-batch 32
```

The runner audits both
training budgets, validation and evaluation against the calibration set,
the original seed-11 A-K streams and the exploratory A-K probes. The
replication also checks every history in the seed-12 audit. The audit
compares complete public histories, allowing key reuse. On overlap it
records the two sources and stops. Preserve the receipt and review the
amendment before changing any stream. The device preflight uses handcrafted
events to check unit parity, zero reads, cache size and exact D0 restart.

T0 far and T1 near at N=16 select the shared budget under the original 90%
validation rule. After a pass, the seven configurations and D0 with unit
gains use that budget. Each run records both seed roles, the gain bits
where applicable, and the calibration and audit digests.

- `gain-audit.json` contains history counts and commitments for both
  training prefixes and all six evaluation groups including validation.
- `gain-summary.json` records status, validation attempts, device checks,
  report paths, chapter 6 comparisons and a separate paired D0 result.
  The latter uses all eight queries per far A1 history at N=16. Bootstrap
  draws resample histories. A positive result needs independent confirmation.
- Per-run reports retain the load curves, K90/K50, NLL, memory-off and
  leakage checks. For models with memory, `evaluation.gain_diagnostics`
  adds the pooled read/local RMS ratio per cell and block and the first-query
  NLL difference at N=16. The replay masks other memory writes after local
  feature construction. It leaves all input tokens in place.

## Original v0.11 commands for reference

The original driver below includes A-T by default. Keep it separate from
the approved A-K run.

```sh
python -m pip install -e '.[test]'
python -m slrn.screening --probe
python -m slrn.screening --root runs
python -m eval.decision --summary runs/A-K-A-T-auto.csv > runs/decision.json
```

The probe is optional. It uses untrained models on validation histories only, warms
up with 32 histories, then measures 256 per configuration. Its projections include
the expected replay counts at the validation throughput. Replays, intervention
traces, Python data generation and file I/O can have different costs on the full run.

## Original v0.11 budget

The default runs A-K then A-T, separately, in FP32 at seed 11. It first trains T0
and T1 for 977 updates of 8 × 512 positions. If T0 far (A-T seen) or T1 near
scores below 90% on validation at N=16 (A-K) or N=4 (A-T), both continue to 2442.
If either still fails, that arm stops with two validation reports. Otherwise every
configuration in the arm runs to the selected budget, including both D1-L permutations.
Only validation can choose the budget. A full screen includes validation again.

- Use `--task A-K` or `--task A-T` to run a single arm.
- Use `--budget smoke` for 245 updates with validation only. Explicit
  `--budget screening` or `--budget escalation` runs the entire selected matrix
  at 977 or 2442 respectively, bypassing the automatic control gate.
- Use `python -m slrn.train --task A-T --variant D1-L --permutation P2`
  for one 977-update run. The default device is CUDA. Use `--device cpu`
  explicitly for local checks. The evaluation batch defaults to 32.
- To resume, repeat the same command. Checkpoints at 62, 123, 245, 977 and 2442
  include optimizer, scheduler, RNG and data cursor. A checkpoint must have a
  matching JSON record. The driver checks the data prefix when continuing training.
  An interrupted evaluation starts again from its trained checkpoint. A changed
  configuration or source hash requires a separate root.

## Evidence and decisions

Each run has its own directory, e.g. `runs/D1-L-P2_AT_s11_v011/`. The subdirectory
`0977-screening/` contains `report.json` and `paired.jsonl`. Reports include
training and evaluation time separately, logical cache sizes per sequence, hashes,
per-cell counts, load and accuracy curves, and the task-specific diagnostics.
Keep the paired histories with the reports. The independent decision script reads
the CSV paths or accepts explicit report paths, one final budget per arm. The driver
refreshes the CSV after each completed configuration. Run the decision command
from the same working directory. Check for missing arms after any interruption.
A one-seed screen can flag a control failure or a need for review. It cannot confirm
H1 or H2. The confirmatory precision target remains `not_reached` at this stage.

## Evaluation cost per configuration

The seed-11 hashes in `eval/screening-v011.json` cover 1,000 histories per cell.
Reproduce them with `python -m eval.frozen`. The evaluator checks the histories
as it processes them. The budget counts sequences of length 512, including replays.

| Arm | Histories by manifest | T0 | T1 | Each memory model |
| --- | --- | ---: | ---: | ---: |
| A-K | validation 16k, A-Near 8k, A1 8k, A2-H2-K 2k, A-Boundary 4k, A1-sequence 8k | 46k | 49k | 52k |
| A-T | validation 16k, AT-Near 8k, AT1 seen and holdout 8k each, AT2 seen and holdout 2k each, AT-Spacing 3k | 47k | 51k | 55k |

H1 uses the N=16 slice of A1. RandomNear reuses AT1. T1 adds a target-change
leakage check, memory models also replay with memory disabled. In auto mode add
16k validation sequences per control at each tested budget.

For local verification run `python -m pytest -q`. The fast update-978 test uses
a prepared step-976 fixture. To exercise every update from initialization, run
`SLRN_FULL_RESUME=1 python -m pytest -q tests/test_training.py -k real_update_978`.
