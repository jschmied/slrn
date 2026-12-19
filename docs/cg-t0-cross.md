# Why did the full-attention control fail?

The [CG-K v1](cg-k.md) control stopped before memory training.
T0 scored 838/8,000 far queries at 16 writes and T1 scored 7,912/8,000
near queries. Pilot T0 scored 7,894/8,000 far. At one far write both
T0s scored 1,000/1,000. On the failed control, 6,655 of the 8,000 far
predictions at 16 writes were values present in the history. This
motivates separating value availability from choosing the right write.

The original pilot used initialization and data seed 11, 977 updates.
CG-K used initialization 51, data 52, 971 updates. The loss at update
245 was about 5.37 and 5.23 respectively. The pilot has no continuous
loss trace between 245 and 977. Neither a late transition nor its cause
can be inferred from these endpoints.

## Frozen comparison

Use only the two final T0 checkpoints and the two committed A-K
validation streams. Run [the same native T0](../slrn/cg_t0_cross.py)
for both. Verify checkpoint bytes, sampler state, identity and finite
FP32 weights. Regenerate each stream in order, verify its fingerprint,
then reproduce **both diagonals before crossing**. Require exact
correct counts and mean query NLL within 0.00001 absolute in every
one of the 16 cells for each diagonal. Preserve all rows on failure.
A mismatch stops the comparison and calls for a provenance or
numerics investigation.

Use the same 1,000 histories per near and far cell at 1, 2 and 16
writes on both off-diagonals. Preserve relative order. No selection
by correctness. For each fit and data seed report correct, any
previously written value, and the difference (wrong written value).
The rest predicted a byte outside the visible writes. Count every
query. Report the subset where the target byte occurs exactly once
among preceding writes separately. Other bytes may repeat.

The [scorer](../eval/cg_t0_cross.py) observes the existing query
projection and rotated key cache. For each block and head rank the
target write among preceding writes by the FP32 rotary query-key dot
product. Heads 0–1 use KV head 0 and heads 2–3 use KV head 1. Count
scores greater than or equal to the target, including itself. Ties
receive the worst tied rank. Histograms start at one on the unique
target subset. Report top-one counts and how often the answer was
also correct. Near queries may have fewer visible writes than the
nominal load. Rank one with only one visible write is automatic.
Attention rank among writes measures neither attention mass on
writes nor causal use of the selected value.

## Decision fixed before the cross

Use the original 90% far N=16 threshold for the two off-diagonals.
Report all four accuracies and differences even close to the cutoff.

| Pilot on 52 | CG-K on 11 | Interpretation and action |
| --- | --- | --- |
| Pass | Fail | Performance follows fitted state. Review optimization and training exposure together. |
| Fail | Pass | Performance follows validation stream. Audit generation, pairing and scoring before any new fit. |
| Pass | Pass | Only CG-K on 52 fails. Audit that pairing and report an interaction. |
| Fail | Fail | Only pilot on 11 passes. Treat that success as fragile and stop extrapolating from it. |

Check whether any-write hits survive as correct answers fall, and
whether rank-one rates fall on the same histories. Poor ranks alongside
good any-write counts motivate checking addressing. Good ranks with
wrong outputs motivate checking attention to other positions and
downstream decoding. Show all heads. The cross cannot separate
initialization, training data and length. No outcome reopens v1.

## One guarded evaluation

Use the original exclusive GB10 environment and a clean reviewed
checkout. Request 1,200 seconds under the dispatcher cgroup guard,
including 30 seconds for cleanup. The 600-second admission estimate
allows for stream regeneration, projection capture and file checks
in addition to inference. Use the smaller of remaining whole time and
allocation after setup, rounded down. The external guard owns the
hard deadline, cancellation and descendant cleanup.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m slrn.cg_t0_cross --pilot "$PILOT_PT" --controls "$CG_T0_PT" \
  --root "$WORK/t0-cross" --dispatcher-id "$JOB_ID" --remaining-seconds "$REMAINING"
```

Use a new private root outside the checkout and both source runs.
Batch size 32. The two diagonals use 32,000 sequences together and
the crosses use 12,000, for 22,528,000 forward positions and zero
training positions. Retain all four JSONL files, cell summaries,
attempt, report, logs and external receipt privately. Require a
complete report, matching row hashes, clean exit and cleanup and
independent re-tabulation before interpretation. No rerun or pooling.
Run CPU fixtures with `python -m pytest -q tests/test_cg_t0_cross.py`.

## Options for a separate v2 review

After charging 204,800 preflight and 7,954,432 control positions,
31,840,768 remain. Eight fresh arms at 971 plus five preflight
updates each would cost 31,981,568. Reusing the failed controls
or silently dropping preflight is out of scope. The following
mutually exclusive options assume a new reviewed namespace, fresh
prespecified seeds and streams, an overlap audit and a ceiling of
five preflight update equivalents per arm.

1. **Stop and retain the balance** if validation provenance, scoring
   or reproducibility remains unresolved.
2. **Control reproducibility first.** Freeze two new initialization
   and data pairs before launch. Run T0 and T1 for each at 971,
   reporting both pairs without selecting a winner. Maximum
   15,990,784 positions. Require both pairs to pass the original
   validation and control checks before proposing memory work.
   This estimates repeatability only weakly and leaves insufficient
   room for four more fresh 971-update arms with preflight.
3. **Longer matched screen.** If the deficit follows the fit and the
   objective remains Q4-0 versus C2-0, prefer one fixed pair and
   six arms at 1,220 updates (ten warmup lengths). T0, T1, C2-0,
   Q4-0, D0 and M0 cost at most 30,105,600 positions. Both attention
   controls must pass at the fixed endpoint before any memory fit.
   Preserve the 245 signal stop with a newly reviewed rule for
   these four memory arms. Drop all phase, reflection and M0-d
   claims. Extra updates are an experiment, with no evidence yet
   that 1,220 suffices.

The control gate already exists in v1. Keep it mandatory. No
seed shopping, extensions after observing a curve or spending on
v2 without a separate protocol and implementation review.
