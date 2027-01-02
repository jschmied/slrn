# I-060 · B development closes the single-start advantage

**Measured · STOP.** The [locked comparison](../../plan/joint-confirmation.md)
at [1480a58](../../../slrn/reset_joint_dev.py) selected joint0 versus
structured. Both solved 128/128 worlds, zero discordant pairs and
zero percentage points in each block. Seven extra worlds were needed.
**No confirmation.** Leave all eight held reservations unused.

The [I-058](../i058-2027-01-02/README.md) result of +18.75 points
stands on its original 16 worlds. Its interpretation as evidence of
superior acquisition over competent conservation fitting is superseded.
In fresh development worlds, the zero-start comparison again favored
joint by 10/128 (7.8125 points). On the **same** 128 inputs, allowing
three more fixed starts and choosing by validation recovered every
conservation miss with no losses. This isolates an optimizer sensitivity
on development. It does not reconstruct the alternate history of the
16 pilot worlds or show that the two objectives agree in other settings.

| Method | 891876 | 891878 | 891879 | 891880 | Total | Fit / validation / inference ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint0 | 32 | 32 | 32 | 32 | 128 | 389.29 / 5.64 / 31.79 |
| Joint | 32 | 32 | 32 | 32 | 128 | 1705.21 / 21.98 / 31.59 |
| Structured0 | 31 | 28 | 30 | 29 | 118 | 206.70 / 6.08 / 31.98 |
| Structured | 32 | 32 | 32 | 32 | 128 | 950.27 / 22.64 / 31.79 |
| Selector | 32 | 32 | 32 | 32 | 128 | 17,603.61 combined |
| Kernel | 5 | 12 | 12 | 8 | 37 | 181.94 / 52.58 / 467.54 |
| Retrieval | 0 | 0 | 0 | 0 | 0 | 8.15 / 129.43 / 1807.04 |
| Separate | 0 | 0 | 0 | 0 | 0 | 3850.23 / 21.84 / 31.79 |
| Blocked | 0 | 0 | 0 | 0 | 0 | 12332.82 / 21.92 / 31.68 |

Suffix 0 uses only zero initialization. Separate0 and blocked0 also
solved zero in every block. The blocked control matched density on
all 512 paired fits. It computed the joint forward terms but excluded
transition terms from finite differences and step acceptance. The
density model remains misspecified for disk data. The true sensor
class was supplied and structured uses the conserved radius prior.

**Checks.** In block order the rescued indices were [21], [4,20,22,23],
[17,30] and [9,22,25]. The selector chose structured every time.
Structured starts 0–3 won 42, 22, 43 and 21 times. Floating-point ties
among near-exact solutions make individual start frequencies descriptive.
All 128 inverse references passed. Folded signs stayed unresolved until
the quarter turn. Every block contained eight worlds per sign pair.
Each method had 256+64 paid transitions per world (40,960 unique
transitions overall). Charge the selector all 20 fits per world.
Timing breaks ties by cumulative fit, validation and one batch of 128
depth-64 predictions per world. These measurements do not support
a runtime claim. CPU 30.820 s, wall 30.858 s, first-block projection
33.905 s of 360, peak process 782,483,456 bytes.

[Receipt](dev.json.gz) SHA-256 after decompression
`f1fe9f5baa33af8d22c280276c10551932e929e21377b243448a32f53feb8e6a`.
All six code pins matched. Run `python verify.py` here with NumPy 2.5.5
and SciPy 1.18.1. [Replay](verify.py) uses the independent I-058
primitives, archived chart parameters and recorded world subseeds.
It checks refitted matrices, costs, validation traces, all choices,
selected test hit counts including restarts, paired order, budget
accounting and the decision. It uses recorded validation precision for
ties. Numerical replay on ARM does not attest original x86 array bytes,
rerun optimizers or independently measure timings. No new draws.
