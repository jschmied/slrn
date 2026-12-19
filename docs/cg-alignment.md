# CG-K · trace the read into the answer

**Proposal for a frozen diagnostic.** In the [width review](results/cg-width-2026-12-19/README.md)
the query-conditioned BA template recovered 128 of 128 far single
writes in each block of C2-0 and Q4-0. The vocabulary head gave one
correct answer in each arm, with or without fixed scaling. The template
has access to a different dictionary for each public query. A head
can respond to the byte without making it the highest-scoring answer.
Test that response before considering a different decoder.

## Evidence and scope

Freeze these comparisons and thresholds before collecting results.
Use the same original host, one deterministic CPU thread, FP32 model,
FP64 offline arithmetic, unchanged v2 update 245 and first queries of
the same 128 validation histories per near and far cell at N=1, 4 and
16. Verify the complete prior chain, ordered IDs, fingerprints, state
hashes, source revision and calibration. Require the width report
SHA-256 `fe6692f051b2fbc16b42d4d43a2d2f1d9c702c037090afdfe3f50d7e786d1021`,
its six file hashes, lengths, summaries and alignment decision.
Recheck source and frozen tensors at exit. Keep every failure.

Use C2-0 and Q4-0 at native and at the [fixed S scales](cg-read-path.md).
M0 is the native positive control. Never retune a gain. Only the two
S arms and native M0 at far/1 determine the recommendation. All other
comparisons describe mechanism or specificity. Use no new validation
examples, holdout, training positions, fitted probe or optimizer.

## First-query paths

From the same public history preserve the causal prefix. Use 00, 10,
01 and 11 for neither read, block 0 only, block 1 only and both reads
respectively. Zero means replace the projected read at the first
query by zero. Recompute the first feed-forward branch, second local
attention at the query including self, and second feed-forward branch.
Both memory reads use public embeddings, so they can be reused across
these paths. Verify 00 against a full memory-off forward and 11
against the previous native and S scores. Require native shortened
logits to match the full forward and all replay identities within
1e−4 absolute plus 1e−4 relative. Require identical prior predictions
and per-row NLL and margin within 1e−4 absolute.

The [head](../slrn/model.py) has a learned RMSNorm weight γ followed
by a bias-free matrix W. Write H = W diag(γ), d(z) = √(mean(z²)+1e−6).
Then logits are Hz/d(z). The positive denominator can alter NLL and
margin magnitude but preserves the ordering in real arithmetic.

For each path retain the six terms of the final query vector z in
[forward order](../slrn/cg_k.py). They are the first local residual
after attention, read 0, feed-forward increment 0, attention increment
1, read 1 and feed-forward increment 1. Check that they sum to z.
For each term u project Hu/d(z) using the **same final denominator**.
Check the sum against all 256 logits. Fix the best non-target rival of
11 for each history and scale, lowest index on ties. Use that rival
throughout the decomposition and across masks. Also score the actual
best rival of each path separately. Never add margins against changing
rivals or assign each term a separate RMS denominator in the sum.

Record per-block read RMS, local RMS, ratio, read versus local cosine,
and the head's target rank on each read alone, their sum, each partial
residual and z11 − z00. For a zero vector report undefined cosine and
all tied logits. Record each term's target-minus-fixed-rival contribution.
Show the same contrast for z00 and z11 − z00 divided by d(z11) to
locate local opposition. Keep native predictions, hits, strict ranks
(one plus the number of rivals at least as high), margins, NLL and
paired gains and losses versus 00. For a scalar utility f (negative NLL
or fixed-rival margin) report the two average marginal effects and the
interaction per history.

- Block 0 gets ((f10 − f00) + (f11 − f01))/2.
- Block 1 gets ((f01 − f00) + (f11 − f10))/2.
- Interaction is f11 − f10 − f01 + f00. The two effects alone must
  sum to f11 − f00. Do not add interaction a second time.

## Does changing the byte move the logits in the right direction?

At far/1 only, replace the sole public WRITE value b with c = b XOR m
for each mask m in 1, 17, 85 and 255. Keep all other public fields.
No target label or private address enters this edit. Check that the
original query requests this write. With no prior query and at least
128 positions of separation, the two width-32 local windows cannot
carry the changed byte to the query. Verify this by full forward on
each edited history. Require the first local query residual and 00
logits to be unchanged, and the natural two-read replacement in the
original context to reproduce the edited forward at native scale.
Use the same tolerances as above. Exclude no masks.

For each edit replay both natural substitute reads and substitutes
rescaled **per block** to the corresponding original projected norm.
Reject a zero or nonfinite norm and verify norm matching to 1e−5
relative. Apply native or S consistently. Reuse 11 as the unedited
baseline. Replace only read 0, only read 1 and both, recomputing the
downstream path each time. These single-block replacements hold the
other original read intact, unlike the zero ablations above.

Let Δ mean original minus substituted. Let h = H[b] − H[c]. Compute
three contrasts for each replacement, all signed so positive favors
the original byte in the original history.

| Contrast | Definition | Question |
| --- | --- | --- |
| D | h Δ(read 0 + read 1) / d(z11) | Do the projected reads point toward their own byte in the head basis? |
| T | h Δz / d(z11) | Does the residual change carry that direction after downstream branches? |
| L | Δ(logit b − logit c) | Does the model express the preference after normalization? |

Break T − D into the changes from the two feed-forward branches and
second attention, with the same denominator. Verify the sum. Record
L − T separately, the maximum absolute and RMS change in centered
logits, and prediction changes. A large response with the wrong sign
is different from no response. A positive L does not require either
byte to win against the other 254 alternatives.

## Decision fixed before measurement

Average each contrast over four masks **within history**, then average
over 128 histories. Call a contrast supported when its mean is ≥0.05
logit units and at least 80 of the 128 history means are strictly
positive. Require this separately for each arm. These thresholds
screen mechanisms on a reused sample, with no claim of significance.
Report all masks, blocks, modes and failed flags. Never select one
block or mask to qualify. Use unrounded values.

In the table use both reads substituted together, matched norms and
far/1, unless explicitly marked natural. Apply the first matching row.
“Both” means C2-0 and Q4-0 separately at S. “Neither” requires both to
fail that specific check. A local obstacle means that on at least 64
of 128 histories the final fixed-rival margin is negative despite a
strictly positive contribution from z11 − z00 at d(z11).
Call the response negligible only when the maximum absolute change
in centered logits is ≤0.001 on **every** history, mask and replacement
(block 0, block 1 and both), at both natural and matched norms.
Center across the 256 bytes. This is a practical resolution threshold
for these edits. It cannot prove the absence of all byte-specific use.

| Observation | Next frozen investigation |
| --- | --- |
| Broken custody, arithmetic, context, nonfinite value or incomplete grid | Stop and repair verification |
| M0 fails L at natural or matched norm | Stop interpretation and inspect the control and substitution test |
| Both have negligible response | No appreciable byte-specific response detected. Check the memory-to-logit path before interpreting orientation |
| Both support L and both show a local obstacle | Investigate why residual competition outweighs useful memory evidence |
| Both support L otherwise | Inspect rank against third-party rivals and whether useful signal is confined to particular histories |
| Neither supports L but both support natural L | Trace byte-dependent norm effects before changing direction |
| Neither supports L and both support T | Inspect changes in the normalization denominator and calibration |
| Both fail L and T but both support D | Locate downstream cancellation in the branch contributions |
| Both fail all three matched contrasts | Investigate read orientation in the vocabulary basis. Inspect negative contrasts and large undirected responses separately |
| Otherwise | Report disagreement and keep mechanisms unresolved |

Report all six cells, especially where far/4 and far/16 differ from
isolated recall. Keep pre-gate interference separate from head alignment.
Do not infer that the head ignores memory from a failed threshold.
Every outcome keeps training and widening closed. This proposal spends
zero of the remaining 17,709,568 positions.

## Running the trace

Use a clean reviewed checkout in the original environment. Set WORK
to a private parent outside the checkout. Point the first four flags
at the existing full evidence directories. Use a new destination.
Preserve console output and client exit status.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m eval.cg_alignment --root "$WORK/cg-k-v2" \
  --read-path "$WORK/cg-read-path" --decoder-path "$WORK/cg-decoder" \
  --width-path "$WORK/cg-width" --output "$WORK/cg-alignment"
```

Check exit status zero, the printed report SHA-256 and the three
per-arm JSONL hashes and counts of 768. Keep all individual rows
private. Stop on any exception or missing final report and retain
partial evidence. A valid run can still yield a failed M0 control.

In each arm and scale, cells give counts versus 00 plus means over
histories. Prediction and rival IDs remain in private rows. Partial
metrics include a defined count and use null for an empty mean.
Substitutions give each mask separately and pooled contrasts by norm
and replaced block. The pooled maximum uses all histories and masks.
The ordered decision codes following evidence validation are
`stop_control`, `negligible_response`, `local_competition`,
`other_rivals`, `norm_dependence`, `normalization`,
`downstream_cancellation`, `inspect_orientation` and `unresolved`.
Only the fixed decision table interprets them. There is no fit stage.
