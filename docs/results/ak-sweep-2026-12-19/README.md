# A-K sweep at 977 and 1,954 updates

**Delta-b10 had the highest accuracy among 16×16 Delta arms** at all
five A1 far loads from 16 to 32 writes. At 32 writes it gained 447 hits over M0.
Queries targeting writes 1–16 lost 152 hits (1,885 vs 2,037 of 2,992), and
those targeting writes 17–32 gained 599 (3,981 vs 3,382 of 5,008).
Strict joint switches fell by 29. This screen selected b10 on
initialization 21 for the [paired replication](../ak-replication-2026-12-19/README.md).

## Far recall

Each cell gives **correct answers / mean query NLL in nats / strict
joint switches**. Each load has 8,000 queries in 1,000 histories.
A switch requires the full model to rank the correct first answer
strictly first both before and after the payload edit. Fits used 977
updates and initialization 21 unless marked. M0-long shows 1,954 updates.

| Arm | 16 writes | 32 writes |
| --- | --- | --- |
| M0 | 7,379 / 0.6517 / 849 | 5,419 / 1.5521 / 482 |
| Delta | 6,459 / 1.3555 / 525 | 4,302 / 2.3715 / 154 |
| Delta-b03 | 7,477 / 0.5730 / 875 | 5,663 / 1.4488 / 499 |
| Delta-b10 | 7,577 / 0.5267 / 861 | 5,866 / 1.3494 / 453 |
| Delta-b30 | 7,461 / 0.5633 / 795 | 5,690 / 1.4672 / 357 |
| Delta-a99 | 6,144 / 1.5328 / 444 | 3,927 / 2.6079 / 124 |
| M0-32x16 | 7,951 / 0.1476 / 982 | 7,364 / 0.5443 / 837 |
| M0-8x32 | 7,234 / 0.7821 / 817 | 5,135 / 1.8240 / 451 |
| M0-long | 7,469 / 0.3858 / 862 | 5,609 / 1.2521 / 484 |
| D0 | 1,900 / 3.4884 / 61 | 906 / 4.2808 / 18 |
| D0-L2 | 2,025 / 3.4215 / 71 | 936 / 4.2373 / 15 |
| D0-pair | 2,321 / 3.2332 / 79 | 1,079 / 4.1072 / 22 |
| C2-0 | 2,713 / 2.9922 / 105 | 1,191 / 3.9974 / 20 |
| M0-seed23 | 7,364 / 0.6103 / 856 | 5,332 / 1.5516 / 437 |
| Delta-seed23 | 6,449 / 1.3240 / 536 | 4,246 / 2.3885 / 145 |

At 32 writes, b10 scored 5,866 hits with calibrated gain 10 in both
blocks. Archived Delta-lowbeta scored 60 hits on the same queries.
At that load, b03 had the most joint switches among the 16×16 Delta
arms. Reversing the memory writes changed 94, 266 and 555 predictions
for b03, b10 and b30 respectively on the first 128 histories (1,024
queries). These counts measure sensitivity to write order.

M0-long reproduced archived M0's hit and switch outcomes at both loads
after 977 updates. Continuing the same fit added 190 hits and
two switches at 32 writes. At 977 updates, doubling M0's state to
32×16 added 1,945 hits and 355 switches over 16×16.

## Sweep protocol

The [11 sequential fits](../../../configs/sweep.json) shared training stream 22
and evaluation stream 92. Initialization 23 repeated the original
Delta and M0 comparison. Both initializations favored M0 in that pair.

- Calibrated Delta started at β = 0.03, 0.10 or 0.30. The same label-free
  procedure calibrated D0-L2 and D0-pair. It matched the pilot M0
  read/local RMS ratio on one-write inputs. The ratio can drift during
  training and under load. At 16×16, b10 and M0 each use 1,024 matrix
  bytes per block. Across both blocks b10 adds 514 trainable parameters.
- Delta-a99 started at β = 0.5 with learned retention α initialized to
  0.99 per block. Each write used αS + βk(v − kᵀS)ᵀ with the original
  state S in the residual.
- M0-32×16 used 2,048 matrix bytes per block and added 8,192 parameters
  over M0. M0-8×32 used 1,024 bytes and added 12,288 parameters.
- D0-L2 normalized the full 256-vector. D0-pair normalized consecutive
  pairs as in C2. Both retained diagonal binding.

## Starting evidence

The `4588112` screen used initialization 21, data 22 and seed 92 for
evaluation. Entries below give correct answers, mean query NLL in nats
and strict joint switches in 1,000 histories.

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
sensitivity. Delta-lowbeta changed 90 predictions and lost two net
hits. At 16 writes, it scored 80 hits with memory versus 31 without.
Its near recall exceeded 99% across the grid. The screen had no near
memory-off comparison and near targets were disproportionately recent.

## Accounting and provenance

At `17c73417bcfa5a99057d2aecc4f782ba263dd047`, preflight charged
716,800 positions including five three-pass calibrations. Fitting
charged 48,021,504 for a total of 48,738,304. The screen paired 12 new
snapshots with six archived scores on the same histories. All stages
passed and the screen reported no leakage failures.

| Historical report | SHA-256 |
| --- | --- |
| Previous screen | `ee50241e0b352196d784c059e6d53138047c4d3e2bdb96d0417969594e4a9519` |
| Preflight | `d875f7b4e133756905960f1841e80f8b77513baee86e04e2aa4736cb0b446234` |
| Fit | `b4d6ef2ff08555b5c474656fc2fec0d7cf0193d92395038b7093956267f238e5` |
| Screen | `bfee011ffc10daf1e23b7d344ea24d0a5f88689d7d6548a0fc7fc0b44280253b` |
