# Track B C4 · Running and verifying

This implements the [reviewed design](track-b-c4.md) on SLRN
`f62e77b794e74e2257f6475893601c77c6e52ccb`. Its unchanged SHA-256 is
`6c772f8ef67eaf613769393080bef185cafb15e779203069b53841a07c3f541a`.
The [D4 prerequisite](track-b-d4-s3-replication.md) cleared 2/2.
S3 also cleared 2/2. Implementation review precedes the disposable
probe. Review the measured costs before deciding on a scored screen.
Use separate invocations and fresh directories outside the source tree.

## Operator instructions

Use Python 3.12 and the transfer environment. Capture stdout, stderr,
return code and dispatcher times alongside each output directory.
Preserve incomplete attempts. Never reuse an output directory.
Set OUT to the external parent. Compare the printed source digest with
the independently reviewed value before setting PIN. Supply saved
digests from the original output log to verification.

```sh
python -B -m pytest -q tests/test_c4.py tests/test_dihedral_replication.py tests/test_dihedral.py tests/test_c3.py tests/test_clifford_ref.py tests/test_track_b.py
python -B -m slrn.c4_run pin
python -B -m slrn.c4_run smoke --out "$OUT/smoke" --source-sha256 "$PIN"
python -B -m slrn.c4_run verify --out "$OUT/smoke" --report-sha256 "$SMOKE_SHA"
```

The CPU fixture runs one warm cycle, one main cycle, batch 12, 12
banks or pairs per ordinary test cell, all 192 singleton bindings,
one timed repeat and 100 bootstrap draws. It forces the evaluation
branch even on a missed diagnostic. Its verdict is always
`smoke_only` on successful completion. The tests exercise the normal
stop separately. Fixture projections have no GPU cost interpretation.

Use the following command only for the separately approved GB10 timing
probe. Save its printed digest as PROBE_SHA.

```sh
python -B -m slrn.c4_run probe --out "$OUT/probe" --source-sha256 "$PIN"
python -B -m slrn.c4_run verify --out "$OUT/probe" --report-sha256 "$PROBE_SHA"
```

After cost review and a separate decision, use the matching probe
directory. Save the new digest as SCREEN_SHA.

```sh
python -B -m slrn.c4_run screen --out "$OUT/screen" --source-sha256 "$PIN" \
  --probe "$OUT/probe" --probe-sha256 "$PROBE_SHA"
python -B -m slrn.c4_run verify --out "$OUT/screen" --report-sha256 "$SCREEN_SHA" \
  --probe-sha256 "$PROBE_SHA"
```

The screen verifies the complete probe before training. Its sealed plan
embeds the probe report, plan, measurements and scores for offline
verification against the same external digest. Keep the original probe.

## Execution and accounting

The packed public arrays contain ordered key IDs (8r+x), opaque values,
the number of OPs preceding each write, opaque OPs and shuffled query
keys. A write position encodes its place in the event stream. No query
receives its write position. Targets and swap metadata stay outside
the model. Writes in the same gap between consecutive OPs add together.
Each OP advances the full matrix serially. The address and value
tables, per-batch write products, masks, gathered transitions and
diagnostic suffix replay are scratch. Only M persists between events.

Panel names use `N-L-swaps`. Rows of paired panels contain the first
orientation followed by all aligned twins. Exchanges preserve query
order. Balance j within one count per paired panel or training batch
with random allocation of remainders. The two-swap distinct-answer
check compares the target with the cyclic next write separately on
each orientation. Ties miss and count as failures of unchanged output
stability. The primary statistic uses one indicator per entire pair,
including every unaffected answer. Intervals describe paired sampling
variation at the fitted weights. A Q single-write miss limits causal
attribution. Only the learned read enters the gates.

All eight fits finish before C cyclic diagnostic evaluation. Failure
at any of the seven diagnostic cells ends a scored run without final
logits. A changed-key both-correct hit from commuting C takes precedence
on opened panels, including stress, and triggers FP64 count-based
review. Check individual gates and denominators in `scores.json`,
including Q eligibility, the separate functional and advantage results,
and length 512 stress scores. No automatic follow-on run.

The timing grid uses D4 on all four arms with batch 192. Each arm has
20 update shapes and 21 forward shapes, including lookup at each load.
Use one disposable optimizer per arm. Each shape gets one untimed
warm-up and five synchronized measurements, with device peak allocation.
`measurements.json` stores ordered rows of seconds for the whole call,
a separate transition-table build, and (updates only) the optimizer
part of the whole call. Table time must not be added again. Forward
measurements include host transfer and all three interventions. They
use ordinary histories of the same shapes. The projection in
`scores.json` uses each column's median and reports median absolute
deviation. Each fit has 5 warm shapes × 100 updates and 15 main
load/length combinations × 50 updates, totaling 1,250. Per-arm
`two_fit_s` and `two_final_s` cover both laws. Overall `eight_fit_s`
and `eight_final_s` sum all four arms. The separate diagnostic proxy
applies once. Each positive-length cell takes 6 + 11 + 11 batches because
the three panels are evaluated separately. Account for all 57 panels,
two laws and four arms. The C diagnostic proxy uses the full forward
measurement for each of its 14 batches. Exclude generation, file I/O,
scoring and verification from projected fit and evaluation seconds.

Resource entries count the primary dense forward products. Bank,
address, read, mask, gathered OP and logit bytes are per history.
Tables and optimizer moments are shared. Peak allocation measures
the full workload on the device. Counts omit matrix exponential
internals, elementwise work, backward, diagnostic work and allocator
overhead. Compare actual dispatcher times separately.

## Offline evidence

The report binds the exact file set. The plan includes codebooks,
protocol and stream digests, frequency tables, OP lags and environment.
Each fit saves its starting and final weights and a two-column loss and
pre-clipping gradient-norm trace. Final archives use panel names followed
by `.learned`, `.forced`, `.static` and `.zero`. These respectively
use normal addressing, only the queried contribution, disabled OPs and
zero memory. Forced reads retain the self inner product. The verifier
regenerates both label oracles and panels, checks the seals and starts,
and recounts saved logits. Timings and the training trajectory require
separate evidence. For an independent replay use `data.c4.streams`,
`slrn.c4_fit.restore` with a CPU device, and `predict` on the same panels.

Both the paired-law fingerprints and regenerated starts must match
exactly. In case of platform drift, the following read-only diagnostic
checks the file seals and paired starts and lists maximum absolute
differences by tensor. It never grants a verdict or modifies a seal.
Verify again on a matching platform before interpreting results.

```sh
python -B -m slrn.c4_run init-diagnostic --out "$OUT/screen" --report-sha256 "$SCREEN_SHA"
```
