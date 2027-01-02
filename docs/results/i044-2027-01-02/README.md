# I-044 · Frozen I-037 encoder, decoder and transition probes

**Measured · DIAGNOSTIC · 2027-01-02.** All four original selected
1,024-transition E2 sparse maps show a **composite encoder/decoder miss**.
Replacing the decoder reduced error on 1,024/1,024 paired validation
predecessors. No map showed usable retention at the specified tolerance.
Information loss in the encoder remains unresolved.

[D1 analysis](../../plan/rd-j1-causal-analysis.md) · [Runner](../../plan/reset-d1-run.md)
· [Probe results](probes.csv) · [Transition results](transport.csv)
· [Original study](../rd-j1-2027-01-01/README.md)

## Development replay

**Measured.** The closed score archive held programs and summaries but
lacked paired raw inputs. The original Stage A generator reproduced the
pinned development manifest. Calibration, validation, frame and fresh/1
hashes, numeric programs, selected trial 1, normalization and source pins
verified. Identity transport changed no output. All four fresh/1 start
summaries matched the sealed scores exactly. Their p95 values appear
only for parity. All other comparisons below use 64 intact validation
snippets per cell. These inputs already informed original selection.
Rows within snippets and observations across laws are dependent.

For each predecessor compare D(E(o)) with a Gaussian decoder D′ fit
on calibration observations. Independently predict true state from
the same frozen code, then re-render with the known sensor. Errors
are p95 divided by the calibration RMS radius in observation space.
Each hit count requires error ≤.005. The threshold is 244 of 256.

| World/law | Fresh parity | Native validation | D′ | D′ hits | State re-render | Re-render hits |
|---|---:|---:|---:|---:|---:|---:|
| 0/affine | .08648 | .16558 | .03275 | 109 | .02702 | 155 |
| 0/rotation | .07506 | .12898 | .02711 | 49 | .03840 | 94 |
| 1/affine | .10046 | .09539 | .01333 | 174 | .00966 | 213 |
| 1/rotation | .08045 | .05902 | .01235 | 92 | .01146 | 119 |

**Measured controls.** Raw affine state recovery re-rendered 256/256
within tolerance in every cell. Shuffled targets failed. The folded code
produced 456–622 conflicting equal pairs per cell. E2 produced no equal
FP32 pair on these rows. Finite support cannot prove injectivity.
Crucially, the Gaussian direct decoder given **true state** recovered
only 233, 232, 242 and 237 rows respectively. Even the Gaussian
raw-to-state probe missed the re-render gate in both world 0 cells.
The fixed probe family itself limits attribution.

## Where the transition adds error

**Measured.** Compare D′(E(o′)) to D′(F(E(o),a)) after restarting
from each observed predecessor. The fourth column counts paired
increases. Free d4 propagates four steps from the snippet start.
The last column instead fits the same affine-in-state operator on
Gaussian-recovered coordinates and uses the known renderer.

| World/law | Re-encode p95 | Restart p95 | Worse / 256 | Free d4 p95 | Recovered chart d4 p95 |
|---|---:|---:|---:|---:|---:|
| 0/affine | .04333 | .09299 | 235 | .13839 | .03185 |
| 0/rotation | .03025 | .07723 | 226 | .11137 | .02218 |
| 1/affine | .01666 | .08603 | 246 | .15072 | .01562 |
| 1/rotation | .01431 | .05666 | 234 | .10082 | .01033 |

The true-state action fit had d4 p95 below .00008 throughout.
The Gaussian-recovered chart missed .010 throughout. The transition
adds error on most rows even after decoder replacement. These paired
changes cannot partition total error into independent causal shares.

**Recommendation.** Establish probe adequacy on known charts before
assigning a failure to the frozen encoder. Preserve the I-037 verdict.
No original model training, replacement worlds, confirmation, native
SLRN evaluation or J2 decision.

## Receipt

Commit `fda9374`, exact development replay of 891846, no fresh seed.
One core, 900 s unit, 4 GiB outer and 2 GiB internal peak check.
Runner wall 1.37 s from helper import, process CPU 2.08 s including
startup, peak 877,772,800 bytes. SHA-256 digests in order are D1,
the D1 runner and the original sealed Stage B payload.

```text
a48e3e7a58bc3207e0e7d79a1ba69b3023da0a25c30a29d05b45b011ff21e2ae
c8420d525736090f9efc29bd0f990b7fda2674cfee56bb1d9720599d4b4639f0
46ecf10b2da71755bab176d7a6469e6f5945bcbb06ca9c75690f19575c7362bd
```
