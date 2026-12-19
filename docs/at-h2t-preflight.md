# H2-T device preflight on GB10

**Reserve 409,600 training positions and at most 120 seconds for one
exclusive job.** Each of the ten configurations gets five warmup updates
and five timed updates of 8 × 512 positions, or 40,960 training positions
per model. Charge warmup too. This brings A-T to 36,421,632 training
positions and the projected total with a separately approved 977-step
matrix to 76,439,552. The preflight also uses 61,440 parity positions on
each device and 163,840 forward-only positions on CUDA across ten models.

This job sizes the [proposal](at-h2t-proposal.md). It uses fixed synthetic
batches and the [stage 1 examples](../data/at_h2t_fixtures.py). It has no
path to pilot streams, validation, holdout, spacing, scoring, continuation
or checkpoint output. No retrieval or matrix decision follows automatically.

## Dispatch

Use a clean reviewed commit with Python 3.12 and the pinned dependencies.
Keep the evidence outside the checkout in a fresh private directory.
The external dispatcher owns the exclusive device, entry gate against
/proc/uptime, cgroup deadline for the entire process tree and client
deadline. Deduct elapsed time before launch. Pass the smaller of the
remaining job and allocation seconds, rounded down, in REMAINING. Include
startup, teardown and descendants in the 120-second cap. Skip the job
if the external guard cannot enforce it.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m slrn.at_h2t_preflight --root "$WORK/h2t-preflight" \
  --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING"
```

The parent reserves 10 seconds for cleanup from min(remaining, 120).
It rejects nonfinite values or ≤12 seconds remaining. Worker imports,
setup, parity, measurement and receipt checks share the internal budget
of at most 110 seconds. The worker checks its deadline before every
update. The parent can kill a stalled worker. Keep the external guard
in force through exit.

## Evidence and limits

- Check attempt.json for the charge and dispatcher ID. Use report.json
  only after a clean exit and external confirmation of timely cleanup.
  A candidate or progress file alone cannot establish completion.
  Preserve partial evidence and stop on interruption or mismatch.
- Match the commit to the reviewed revision. The configuration SHA-256
  covers sorted-key JSON including the ordered models and input hash.
  Expected configuration hash is
  `d29894979e3b7298c2a16bf52fc335d43fe6ada87febc96628e16e6ad933dd01`.
  Expected inputs hash is
  `1701100c45e7b18d60f268fa23b6affecae507cf357f4fe26483aa66c4d6f4f2`.
- Check all ten rows including D1-L P1 and P2. FP32 with TF32 disabled
  must match the CPU winner for each of 12 queries and every logit
  within 1e−4 absolute error. All comparisons precede the first update.
  The examples cover N=2 and 4, every near and seen request, padding,
  resets and two target edits.
- Fresh seed-13 models train on identical synthetic batches with one
  example per load from 1 to 128 by powers of two. Timed positions/s
  include CPU stacking, transfer, forward, backward, clipping, AdamW,
  schedule and finite checks. Generation and warmup are excluded.
  The probe measures one synchronized 32 × 512 forward per model
  using the first four batches without labels, gradients or scoring.
  Forward timing excludes transfer. One forward is a rough sizing
  sample. Neither rate covers stream auditing, scoring or file I/O.
- Read allocated and reserved peaks in bytes separately for training
  (including warmup) and the forward (optimizer retained, gradients
  cleared, allocator reserve carried over). Use the larger of the two
  peaks for each metric. The worker also records parameters, buffer
  bytes, state and KV bytes per sequence per block, and cumulative
  Linux process peak RSS in KiB. RSS is a process high-water mark
  across configurations. Keep it separate from CUDA memory.

Review measured rates, memory headroom and the dispatcher budget before
a separate matrix decision. Retain the original estimates as projections.
