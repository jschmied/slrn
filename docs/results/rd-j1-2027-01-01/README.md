# I-037 · RD-J1 closes unresolved

**Measured on two development worlds.** No blind method cleared every gate
even in one world, law and labeling at either calibration budget. The
classical screen returned **CONTINUE_REVIEW**. The learned comparison
completed and returned **UNRESOLVED**. Stop this J1 benchmark here.
The runs establish neither a competent blind solver nor an advantage for
learned coordinates, extraction at the required quality and cost, or SLRN.

[Design](../../plan/rd-j1.md) · [Stage A](../../plan/rd-j1a.md) ·
[Stage B](../../plan/rd-j1b.md) · [R-030](../../research/ideas/r-030.md) ·
[Decision and exclusions](summary.json) · [Panel results](panels.csv)

## What came closest?

Each world paired rotation and shear/translation under a hidden nonlinear
sensor. Both laws used the same starts and actions. Each method saw four-step
snippets with 256 or 1,024 calibration transitions and 256 separate validation
transitions. One trial per pipeline won by worst-cell validation error across
four world-law cells. Each winner also had to work after consistent action
relabeling and recalibration. The resulting eight checks per budget share
data. They provide no eight-world confidence estimate.

The free prediction panels used fresh actions in support, a first action
outside support, and new orders of seen actions. Each required at least
122/128 answers within normalized Euclidean error 0.005, 0.01, 0.02 and
0.05 at depths 1, 4, 16 and 64 respectively. Invalid paths count as infinite
errors. Initial reconstruction, identity, inverse and complete two-word
goal sets were also required.

**Measured at 1,024.** Ranges below span all eight checks. The last column
counts passes on 12 free prediction panels per check. Lower p95 is better.

| Pipeline and zero-based trial | Fresh d1 p95 | Fresh d64 p95 | Free passes / 96 |
|---|---:|---:|---:|
| Kernel ridge 2, selected external control | 0.00313–0.00774 | 0.113–0.481 | 8 |
| Controlled EDMD 3 | 0.0123–0.0260 | 0.0619–∞ | 2 |
| E2 width 2, affine 1 | 0.0912–0.117 | 0.152–0.357 | 0 |
| E2 width 2, sparse 1, primary | 0.0851–0.115 | 0.229–1.428 | 0 |
| E1 width 2, sparse 3, own winner | 0.0612–0.0872 | 0.346–0.826 | 0 |
| E2 width 2, generic 1, same encoder | 0.0819–0.120 | 0.717–1.855 | 0 |

- **Most panels.** Kernel ridge passed four fresh d1, two fresh d4 and
  two seen d1 checks. It matched the AB, BA and unreachable goal sets to
  threshold in every check. It passed no outside-support or d64 panel.
  EDMD's two passes were fresh d16. No other blind pipeline passed a free panel.
- **Long words.** EDMD came closest to 0.05 in a single fresh d64 check,
  but its p95 was infinite under both labelings of world 1's affine law.
  E2 with an affine head had the smallest worst fresh d64 p95, still
  7.1 times the threshold. This is a descriptive comparison after closure.
  The validation choice remains fixed.
- **At 256**, kernel ridge again won external selection and passed 4/96 free
  panels. All other blind methods passed zero. E2 sparse beat E1 sparse on
  fresh d64 in all eight checks, but E2's p95 was 0.240–1.046 and its total
  cost was higher. Neither budget yielded a joint pass.

## Three separate conclusions

**1. Did learning the representation help?** No reliable advantage emerged.
At 1,024 the dynamics-aware E2 sparse pipeline beat the ordinary E1 sparse
winner on fresh d64 only in world 0's affine case under both labelings
(2/8). It lost to kernel ridge in all eight. E2 beat E1 at E2's transferred
index in 8/8, which illustrates why each baseline needed its own validation
choice. E2 already missed reconstruction before the first action on the
fresh d1 starts (p95 0.0751–0.105 against 0.005). All 128 fresh d64 paths
per check returned valid endpoints, but only 4–19 met the error threshold.
A transition-only fix on these frozen maps cannot repair initial decoding.

**2. Did extraction help?** There was a local benefit on the same E2 map.
At 1,024 the sparse head reduced fresh d64 p95 by 23–75% against its generic
refit in all eight checks. Its error stayed within the permitted +0.002
regression across all 12 free panels in only 2/8 checks. The six other
checks had d1 regressions. The generic pipeline at its own best trial (3,
a different fitted encoder) beat the primary on fresh d64 in 7/8 checks.

| Measured at 1,024 | Program bytes | Acquisition (s) | One d64 word (ms) | Total for 64 words (s) |
|---|---:|---:|---:|---:|
| E2 sparse | 7,545–7,581 | 7.34–7.37 | 0.710–0.721 | 7.38–7.41 |
| Same E2, generic | 10,686 | 10.30–10.34 | 3.04–3.10 | 10.50–10.53 |
| E1 sparse, own winner | 7,614–7,722 | 4.18–4.20 | 0.894–0.915 | 4.24–4.26 |
| Kernel ridge | 9,393 | 0.0334–0.0347 | 0.539–0.543 | 0.0679–0.0695 |

The sparse head gave a 4.26–4.34× batch-one speedup over the generic refit.
Charging four trials, shared fits in full and paired recalibration reduced
the speedup at 64 queries to 1.42×. The required 2× was missed in every
check. Costs use median latency over five alternating executions.

**3. Did SLRN add anything?** No native contribution was demonstrated.
The I-035h external two-state interpreter rejected FP32 affine and factored
coefficients. Widths 4 and 8 lacked support. There was no compatible frozen
SLRN runtime in the comparison. The affine head counts once as an external
method. This leaves native SLRN performance unmeasured.

## Decision under capability-first steering

**Interpretation.** Exact dynamics, known inverse, random frame and disclosed
renderer class passed in every world-law cell at both budgets. The disclosed
class reached worst fresh d64 p95 below 0.00017 with a supplied dictionary
and per-cell fitting. This shows a feasible task with a strong prior. It
does not isolate the cause of the blind failures or establish transfer.

**Recommendation.** Stop J1 without confirmation, a wider sweep, GPU work
or J2 promotion. A distinct G3 question would be whether a frozen executor
can infer an editable rule from observations, use it for an unseen derived
goal and retain prior rules. Require independently verified acquisition
first, then compare against explicit tables and symbolic solvers at matched
access and cost. Reuse X2-A where equivalent. This record authorizes no run.

## Evidence and limits

[Stage A receipt](j1a.json) · [Stage B receipt](b.json) · [SHA-256](SHA256SUMS)

- GB10 CPU, one thread. Stage A `3800c14` drew 891846, ran 192 trials and
  48 refits in 5.07 s wall. Stage B `ff650dd` verified the same split and
  used 891847 for learner randomness. It froze 1,888 trial slots and 668
  relabel refits in 1,702.31 s wall (1,701.56 s CPU, 1.02 GB peak RSS).
  Comparison after freezing took 23.98 s inside the runner.
- Both budgets were adequate under the comparison rule. The only program
  exclusions were 17 width-8 sparse fits over 16 KiB, eight at 1,024 and
  nine at 256. Infinite validation losses stayed in selection. No timeouts.
- The panel file includes each pipeline's own selection and additional
  transferred indices. Filter `own_dev_choice=1` for the 65 own choices
  per budget. Error columns are normalized nearest-rank p95. `initial_worst`
  is the largest initial p95 across panels. Goal columns count matched sets
  out of 128. Timing columns cover the named paired contrasts only.
- The closed archive supplied both receipts, both private score files and
  the comparison. The receipts and summary pin their hashes. Checks covered
  the split and freeze hashes, source pins, saved program hashes, identical
  E2 maps in the head contrast, selection, panel counts and cost arithmetic.
  The table is a summary of archived scores. We did not retrain, redraw
  worlds or independently recompute paths from simulator truth.
