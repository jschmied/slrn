# I-045 · Optimization and probe adequacy on the open ladder

**Measured · DIAGNOSTIC · 2027-01-02.** The hybrid optimizer met the
training target on the hidden linear frame alone. Neither blind recipe
passed the full task in any cell. A degree-five reader recovered both
square-sensor hybrid representations where the native decoder missed.
This separates accessible information from successful execution.

[Design and thresholds](../../plan/reset-next.md) · [Runner](../../../slrn/reset_opt.py)
· [All fits](fits.csv) · [Probe controls and results](probes.csv)

## Optimization

All five Adam baselines reproduced the [I-042](../i042-2027-01-02/README.md)
panel hashes, final parameter hashes, loss components and panel scores.
After a common 400 Adam steps, each blind fit spent another 400 gradient
evaluations on Adam or L-BFGS-B. Each hybrid consumed its full allowance
including line searches. The comparison includes the change in gradient
clipping. It does not isolate a single solver feature.

The ratio is Adam loss divided by hybrid loss. Training columns are
hybrid p95 errors. Rescue requires a ratio of at least ten and initial,
restart and four-step errors within .005, .005 and .010.

| Cell | Ratio | Hybrid loss | Initial | Restart | Four-step | Rescue |
|---|---:|---:|---:|---:|---:|---|
| hiddenD | 38.96 | 3.40e−6 | .00232 | .00364 | .00370 | Yes |
| squareD | 13.26 | .000138 | .03158 | .03283 | .02817 | No |
| squareC | 18.35 | .000102 | .02378 | .02679 | .02601 | No |
| fifthD | 6.35 | .000398 | .04579 | .05099 | .04860 | No |
| fifthC | 4.65 | .001189 | .07660 | .08822 | .07891 | No |

On hiddenD, three evaluation checks still failed. Only 85/128 met the
d64 radius tolerance. On repeated actions 117/128 met the endpoint
threshold and 110/128 met the radius threshold. Each needs 122.

**Privileged controls.** All exact references and all locally perturbed
references passed the full task after the prescribed procedure. Four
local optimizations reached solver convergence. FifthD reached 800
evaluations and passed despite that exit. No fit triggered the objective
mismatch flag. These results support investigating how blind training
reaches a good solution. The local start uses privileged weights and
cannot demonstrate discovery.

## What the frozen codes retain

**Measured.** The primary polynomial reader passed controls on all five
cells. The affine and Gaussian readers passed controls only on hiddenD.
Given true state, Gaussian direct p95 was .00647–.01746 on the four
nonlinear cells, above .005. A failed Gaussian readout alone cannot
establish lost information.

The table reports hybrid p95. Native initial uses d1 starts. The
polynomial fits predict state and observations separately on the same
pooled non-training starts, including repeated inputs. Re-render uses
the true sensor on predicted state. The paired probe criterion requires
both re-render and direct p95 ≤.005. Results across different supports
are descriptive.

| Cell | Native initial | State | Re-render | Direct | Both |
|---|---:|---:|---:|---:|---|
| hiddenD | .00239 | .000029 | .000028 | .000028 | Yes |
| squareD | .03184 | .00074 | .00101 | .00151 | Yes |
| squareC | .02330 | .00141 | .00180 | .00214 | Yes |
| fifthD | .04516 | .00440 | .00612 | .00924 | No |
| fifthC | .08354 | .00531 | .00681 | .01505 | No |

Adam also cleared both probe thresholds on hiddenD and squareC. In
particular, the original squareC map reached .00352 re-rendered and
.00462 direct under this reader. The earlier Gaussian result remains
valid for that reader. FifthD shows why state error alone is insufficient.
An adequate reader on known frames can still miss on a learned chart.
The open fixture supplies no new measurement of the frozen I-037 maps
in [I-044](../i044-2027-01-02/README.md).

**Recommendation.** On the square cells first test whether replacing
only the decoder preserves the readout gain during rollout. Diagnose
the hiddenD radius drift separately. Keep attribution open on the
fifth-power cells and preserve the original J1 verdict. No held claim.

## Receipt

Commit `fa44e6e`, exact open replay of 891871, one CPU core and 4 GiB.
Wall 13.20 s, CPU 13.17 s, peak 782,655,488 bytes. SHA-256 digests in
order are the receipt, runner and original I-042 input receipt.

```text
be7d004f959cce51139935d04bd8a3a02d9813f10754d529923a0bd1765886d2
291bbb92ab1b473e41059aa7cd1b5b4c5313d20b249d3d9822569519111d7ca7
78cc8b3d37d013470ad17f471036c42ae2c237883be44407b287ac840d07f952
```
