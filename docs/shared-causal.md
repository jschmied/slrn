# Does the stored byte account for recovered answers?

**Frozen diagnostic, zero training positions.** The [shared retrieval](shared-retrieval.md)
study stopped at update 245. Keep it closed. On the first far query
S32 sometimes answers correctly when its summed reads through its own
head miss. Does the answer track the byte if we change just its payload?
This retrospective test uses one matched pair of fits. It can motivate
a different research question. It cannot change the prior decision.

## Inputs and checks

Use the original stopped shared study on its original host, with one
deterministic CPU thread, FP32 evaluation and double precision scoring.
Pin the signal report to
`6ddbce3dcca1794cb6bd0f078732ba437da4cc4d6ebe532fd285f146ec077d54`
at `288a106c099d3619864c89122ed04897ce952587`. Verify its stop, earlier
stage chain, inventories, audit, checkpoint identities and tensor hashes.
Regenerate the original seed 82 validation stream and verify all six
ordered input groups and 768 signal rows per arm. Use only far/1, far/4,
far/16 in that order, all 128 histories per cell, first query only.
Use the same histories in S32 and M0. No new sample, fitted decoder,
scale, selection, training or holdout. Check source, inputs and model
state again at exit. Keep failures and private per-history receipts.

Locate the unique earlier WRITE matching the first public query key.
Require every write before that query, a gap of at least 128 from
the matched write and no public lag feature. Verify the matched byte
b against the recorded target. Fix the alternative c = b XOR 85,
a bijection with no fixed point. Include repeated values and collisions
with distractor bytes. Use no other alternatives.

## Intervention

Reconstruct the projected read as the sum of each causal payload
weighted by its query-key inner product, then projected by O. Check
the intact result and its target and distractor parts against the
frozen evidence. Replace only the matched payload using the same address,
leaving the other terms fixed. Compute one read for S32 and inject it
twice. Use both separate M0 matrices. Keep the original local input
and attention prefix. Recompute the downstream query including attention
to self and both feed-forward branches. Apply both bytes to each mask.

| Mask | Enabled injections in block order |
| --- | --- |
| 00 | Neither |
| 10 | First only |
| 01 | Second only |
| 11 | Both |

Require 11 to reproduce all 256 logits of an independent full forward
for each byte and 00 to match memory-off for both. In the independent
edited forward change just the public WRITE value. The gap exceeds
the receptive field of two 32-token windows. Check unchanged first
local input, second attention prefix and memory-off scores. Require
the same-byte substitution to be an exact no-op and identical 00
logits across bytes. For independent FP32 reconstruction use absolute
and relative tolerances of 1e−4. Match original full and direct predictions,
direct rank and recorded NLL and margins (absolute tolerance 1e−4).
Reject nonfinite results. Do not silently drop marginal cases.

## Measures and decision

For each mask and byte record the prediction, target rank including
all tying rivals, NLL, target margin against the strongest rival and
the signed old-minus-new logit gap. A strict joint switch requires
unique winners b before and c after. Report original minus edited gap,
joint counts, paired S32-only and M0-only switches, and the same mask
metrics on recovered histories. Define recovery separately per arm
using the original direct strict miss and original full strict hit.
These subsets differ. Compare arms on all paired histories. Report
the 11 joint switches on recovered examples where 00 also misses b
strictly (rank greater than one). This guards against crediting a
correct local guess. Report zeros and undefined rates explicitly.

Apply the first matching row. Only far/1 decides. Require at least
one quarter of recovered histories to pass that last test for evidence
of byte use, with at least eight such histories to avoid tiny counts.
These are practical exploratory thresholds set before intervention.
The higher loads describe interference. No significance or generalization
claim follows from the selected recovery subsets.

| Observation | Action |
| --- | --- |
| Any evidence, pairing, replay, no-op, isolation or integrity check fails | Invalid. Stop and retain evidence |
| M0 has fewer than 16 strict 11 joint switches out of 128 | Reference inconclusive. Review the intervention |
| S32 has fewer than eight qualifying recovered switches or fewer than one quarter of its recovered count | Insufficient evidence for recovered byte use |
| S32 meets both recovery requirements but has fewer total 11 joint switches than M0 | Review byte use with a deficit against M0 |
| Otherwise | Review a functional isolation criterion in a separate proposal |

All outcomes leave the current study closed. A switch can show a
payload-dependent answer even if the direct head misses. It cannot
establish an optimal code, prove a particular training mechanism or
separate changes to sharing, address width and payload width.

## CPU replay

Run from the clean reviewed revision on the original host. Set WORK
to the private parent of the complete stopped study. Keep output
outside the study and checkout. Use a fresh directory.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m eval.shared_causal --root "$WORK/ak-shared-32x12-v1" \
    --output "$WORK/shared-causal-245"
```

Check exit status and the printed report SHA-256. Retain the report
and both private JSONL files with 384 rows each. Each row gives the
original and replacement scores by mask. The report groups them under
`cells` by load, arm and subset, with paired switches by mask.
A partial directory or `stopped.json` cannot support a decision.
