# A-K exploration at 977 updates and beyond

## Starting evidence

The 4588112 screen used initialization 21, data 22 and seed 92 for
evaluation. Entries below give correct answers, mean query NLL in nats
and strict joint switches in 1,000 histories. A switch requires correct
first-query answers both before and after the payload edit.

| Arm | 1 write · 1,000 queries | 4 · 4,000 | 16 · 8,000 | 32 · 8,000 |
| --- | --- | --- | --- | --- |
| Delta-lowbeta | 9 / 5.4972 / 1 | 41 / 5.5047 / 0 | 80 / 5.5186 / 0 | 60 / 5.5315 / 0 |
| M0-32x8 | 1,000 / 0.0725 / 1,000 | 3,997 / 0.1338 / 997 | 7,176 / 0.6686 / 796 | 5,044 / 1.5745 / 432 |

M0-32x8 trailed [M0](../c2-delta-2026-12-19/README.md) at all five far
loads from 16 to 32. Its keys had participation ranks 31.40 and 31.26.
That measures directional spread. Halving the value width at the same
time prevents attributing the difference to key width alone.

On the first 128 far histories at 32 writes, reversing only the memory
writes changed 782 of Delta's 1,024 predictions and zero for M0. Delta's
accuracy for original first-half targets rose from 25.23% to 67.27%.
Second-half accuracy fell from 70.38% to 22.43%. This shows write-order
sensitivity. Delta-lowbeta changed 90 predictions but lost only two net
hits. At 16 writes, it scored 80 hits with memory versus 31 without.
Its near recall exceeded 99% across the grid. The screen had no near
memory-off comparison and near targets were disproportionately recent.

## Frozen follow-up

The [default list](../../../configs/sweep.json) defines 11 sequential
fits. The shared training prefix ends at 977 updates. M0-long resumes
its own saved checkpoint through 1,954 and contributes both snapshots.
Compare those snapshots first to separate training duration from
implementation differences with archived M0. Seed 23 repeats Delta
and M0 on data 22 as a paired sensitivity check.

- Three Delta intercepts start at β = 0.03, 0.1 and 0.3. Each gets the
  same label-free calibration procedure as the two normalized D0 arms.
  It matches the pilot M0 read/local RMS on one-write inputs. It cannot
  guarantee a matched ratio after training or under load.
- Delta-a99 starts at β = 0.5 with a learned retention α per block.
  Each write uses αS + βk(v − kᵀS)ᵀ with the original S in the residual.
- M0-32x16 keeps value width at 16, doubles state to 2,048 bytes per
  block and adds 8,192 parameters. M0-8x32 holds state at 1,024 bytes
  per block and adds 12,288 parameters.
- D0-L2 normalizes the entire 256-vector. D0-pair normalizes the same
  consecutive pairs as C2. Both retain diagonal binding.

## Private runner

Use `python -m slrn.sweep_run --help` for the allocation arguments.
Use the original gain archive, functional CPU evidence, full successful
C2 and aspect roots, and one fresh private output root. Pass the previous
stage report SHA-256 to each successor. Preflight reserves 716,800
positions including five three-pass calibrations. Fit reserves 48,021,504.
Screen reuses the six archived arms' standard and grid scores, verifies
paired histories and computes diagnostics alongside the new models.

For future sweeps, pass a separate JSON list via `--config` on all three
stages. The normalized list and its order are bound to every attempt.
Each entry needs a unique name and a family from `matrix`, `delta`,
`d0_l2` or `d0_pair`. Matrix widths multiply to 256 or 512. Delta accepts
optional initial probabilities `alpha` and `beta` and a `calibrated` flag.
D0 variants always calibrate. Defaults are seed 21, 977 updates and M0
as reference. Choose 1,954 updates to retain both checkpoints. The
screen compares each long arm with its own midpoint and archived M0.
The new sweep has no device results yet.
