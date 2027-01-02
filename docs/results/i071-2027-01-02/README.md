# I-071 · Matched restarts on fresh systems

**Measured · DIAGNOSTIC · 2027-01-02.** The primary cubic fit at 32 pairs
per operation **passed all eight pooled 95% gates**. Geometric made no
errors on these gates and joint passed with three failed systems.
This supports in-class identification under the [locked protocol](../../plan/ig-restarts.md).
The [earlier study](../i069-2027-01-02/README.md) retains its original
nonqualification. Its exploratory restart grid motivated this independent test.

## What passed

All 64 systems contributed one unseen 64-token word each, shared by
32 initial states. A long success requires every prefix within .020.
For edits, changed probes require target displacement above .040.
The table reports hits at 32 pairs per operation. Each of inside, outside
and disjoint refit uses 16384 probes. Each long column uses 2048 starts.
A failed system falls below 95% on any gate when scored individually.

| Fit | Inside | Outside | Refit | Changed /8140 | Untouched /8192 | Original / refit / edit at 64 | Failed systems |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Cubic | 16354 | 16212 | 16348 | 8079 | 8189 | 2016 / 2016 / 2016 | 1 |
| Geometric | 16384 | 16384 | 16384 | 8140 | 8192 | 2048 / 2048 / 2048 | 0 |
| Joint | 16304 | 15990 | 16321 | 8039 | 8132 | 1988 / 1989 / 1967 | 3 |

All cubic misses at 32 came from system 20 (zero-based). It fit 60/64
training pairs but only 84/256 outside and 63/124 changed probes.
Every start reached 80 iterations. All three long tests lost all 32
trajectories by tick 16. At 64 and 128 pairs cubic was perfect on all gates.
Geometric missed one system at 64 pairs and none at 128. Joint had two
failed systems at 64 and one at 128. All three passed at each size.

Neural, classical and the six direct baselines failed at every size.
The supplied inverse met the perfect ceiling and the known-family fit
passed at every size. Both had privileged information. The runner checked
unchanged predictions for the other slot and exact restoration on the
tested inputs. The supplied operation tokens leave routing and stopping open.

## What extra starts changed

Each iterative blind fit used nine starts with at most 80 L-BFGS-B
iterations each. The nested diagnostic selected among cached attempts
0, 3 and 6. Both selections minimized penalized training loss. The
following outside gains are percentage points with descriptive 95%
percentile intervals from 10,000 shared resamples of the 64 systems.

| Nine starts at 32 | Failed systems with three starts | Gain over three starts | Gain over degree ten at 128 |
| --- | ---: | --- | --- |
| Cubic | 2 | +1.51 [−0.13, 4.65] | +50.05 [43.65, 56.13] |
| Geometric | 2 | +2.87 [0.00, 7.30] | +51.10 [45.42, 56.75] |
| Joint | 10 | +7.07 [2.23, 13.08] | +48.70 [41.53, 55.46] |

Cubic and geometric already passed with the nested three starts.
Only joint moved from failure to qualification. I-069 also used three
starts. The fresh systems and larger panel prevent attributing the
change between studies to restart count alone. The blind couplings
retain a strong prior about the generating shear. Transfer to a
nonpolynomial sensor is a separate test under reservation 891908.

## Costs and audit

At 32, cubic used 3.231 CPU s across the panel for discovery, .0074 for
refits and .0037 for edits. Geometric used 4.517, .0087 and .0043 s.
For comparison, degree ten at 32 used .0468, .0449 and .0222 s.
The structured methods cost more to fit initially and less to refit
and edit. Each cubic or geometric bank stores 96 shared bytes and two 48-byte slots, plus 48 bytes for
rollback. Inputs cost 1024 bytes each for acquisition and refit, 512 for
replacement. Equal starts allow different evaluation counts. No direct
baseline qualified, so these results establish neither a minimum support
ratio nor an end-to-end speedup over a qualifying direct baseline.

Formal run `8ddc643`, seed 891907, one CPU, 110.972 CPU s, 111.042 wall s,
796,098,560 peak bytes. Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1,
torch 2.15.0+cu132. The [full tables](tables.md) report scores,
worst rates, prefix curves, costs, convergence failures and all paired
intervals. The [receipt](restarts.json.gz) preserves the attempts and
parent-level counts.

Run `python -B docs/results/i071-2027-01-02/verify.py` from the repository
root. It checks both receipt hashes, source pins, budgets, 8640 attempts,
selections and curves, then independently reconstructs all pooled scores
and paired intervals from the archived counts. It opens no reservation
and performs no fit. Add `--write` to regenerate the tables.
