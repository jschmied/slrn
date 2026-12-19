# CG-K · frozen read-path diagnostic

## Question and limits

Where does the vector read lose useful signal relative to M0? The
[v2 screen](cg-k-v2.md) stopped at 245. The following is an exploratory
diagnostic on already observed data. The relative far/1 medians, the
256× outcomes, the earlier [D0 gain replication](results/ak-read-gain-replication-2026-12-18/README.md)
and an illustrative initialization on a different CPU are already known.
Freeze the comparisons below before collecting the new diagnostic.
No sweep, optimizer step, additional training position, held-out example,
checkpoint edit or continuation of v2 is part of this procedure.

With tied unit keys, zero phase and one matching write, right binding
and right unbinding cancel. In mode m the CG vector before the gate
is exactly aₘ^lag tanh(vₘ)/16 in real arithmetic. This removes the
isolated path through the tied key projection. The public embedding
still drives the gate. Competing writes break this cancellation.
M0 writes an outer product with a unit key and tanh(v)/4. Both designs
bound the single-write norm by one, but M0 reads 16 coordinates and
CG reads 256. At equal retrieved L2 norm the latter has one quarter
of the coordinate RMS. Softmax then scales **disjoint** mode slices.
A uniform gate costs another factor of 16. The decoder need not recover
that amplitude. Neither an isolated key gradient nor read length alone
measures recall.

## Custody and comparison set

Use CPU FP32, deterministic execution, one thread, on the original
v2 host with its original Python and Torch. Use clean reviewed code,
a private new output directory and the read-only existing evidence
root. Verify all three reports, inventories and their chain from
`2151c41cdb1268b43d870d0a9031a2b2fc23dcfa`. Pin the signal report
to SHA-256 `2ec62f0f040d3d26e269394be7b0526e814280a58a4f318d5c9dade09a30c051`
and require the recorded weak-signal stop. Rebuild initialization 61
and verify all initial state hashes. Load the four 245 checkpoints
on CPU with weights-only decoding, checking progress, identity, tensor
hashes and stored AdamW state. Never restore the training RNG or step
the optimizer. Recheck model hashes after measurement.

Use C2-0, Q4-0, D0 and M0. Use exactly the v2 first 128 validation
histories in each near and far cell at N=1, 4 and 16, data seed 62.
Keep the first query. Check ordered IDs, fingerprints, targets and
original signal rows. Require native 245 CPU logits to reproduce
the recorded target margin and NLL within 0.001 absolute per row,
and read and local RMS within 0.00001 absolute plus 0.001 relative.
Record prediction disagreements. Stop on any disagreement unless
both margins have absolute value at most 0.001. Retain all rows.
Report each cell and split far cases by actual lag below 192 versus
at least 192. Use lag and target indices only for offline analysis.

## Measurements

1. **Amplitude and direction.** At both milestones measure native
   first-query scores, both blocks' read and local RMS and their ratio.
   Trace the target write and the sum of other writes separately through
   decay, matching, gate and projection. Verify additivity and the native
   read within 0.0001 absolute plus 0.0001 relative. Keep target and
   other projected norms and cosine, gate effective mode count
   1/Σg² and stage RMS. M0 uses its native matrix read.
2. **Frozen replays.** Compute one scalar per vector arm and block
   at initialization. Use all bytes b = 0,…,255 with key 17b modulo
   4096, one matching write, lag 192, zero public lag features.
   Divide M0 median projected RMS by the arm's median projected RMS,
   using midpoint medians. Freeze this scale throughout. Never use
   final scores for calibration. Reject a zero or nonfinite denominator.
   At 245 score the following two-block interventions from a fresh
   history. S scales native projected reads once. U replaces the gate
   by uniform weights. D replaces all mode decay factors by one with
   the learned gate unchanged. For U and D restore **each** block's
   original projected L2 norm per history before addition, rejecting
   undefined directions. SU applies S to U at that same matched norm.
   Change only the first-query read in each block. This is equivalent
   to changing every read through the first query by causality.
   Compare S, U and D to native and SU to S. Keep NLL, strict target
   margin against the best other byte, hits, gains and losses. No
   intervention on M0. Report equal-weight cell means and row counts.
3. **Decoder separation.** For each vector arm, block and milestone
   construct all 256 isolated bytes at lag 192 separately for fixed
   keys 0 and 1. Compare keys across dictionaries in both directions
   using cosine similarity, counting ties as misses. At gated input,
   after W_read_a and after W_read_b record strict all-byte accuracy
   and centered effective rank exp(entropy of normalized squared
   singular values) for each dictionary. Keep zero-rank failures.
   Check M0 before and after W_out as a reference. This tests geometry,
   independently of the trained vocabulary head.
4. **Saturation and updates.** On the first eight histories per cell,
   at both milestones, report the fraction of active key and value
   tanh coordinates with absolute value above 0.99 and mean slopes
   where applicable. Differentiate mean first-query native NLL per
   cell on frozen parameters. Record memory parameter gradient norms
   and gradient/weight norms. At 245 reconstruct the last AdamW step
   from the stored bias-corrected moments, recorded learning rate,
   epsilon and decoupled weight decay. Report update/previous-weight
   norm ratios. Those updates reflect the original mixed batch.
   A zero denominator must be explicit. There is no refit.
5. **Scan derivative.** At 245 use the first far/16 history, each
   arm and block. Contract the first projected read with sin(j),
   j = 0,…,255. Compare the dense scan's gradients at the target
   and earliest other write with serial recurrence and direct
   aₘ^lag differentiation. Require relative L2 error ≤ 0.0001 with
   denominator floor 1e−8. For the other write also check a central
   difference along its unit gradient in FP64 with step 1e−4 against
   the analytic derivative within 1e−6 absolute plus 0.001 relative.
   Reject a missing or zero other-write gradient.

## Decision table

Use paired means over histories within each cell. Define benefit as
reference NLL minus intervention NLL in nats. These thresholds are
exploratory choices. Use unrounded values. Save all flags even when a
higher row stops progression. The first applicable row determines the
recommendation. Only the scale row can promote a training experiment.

| Condition | Recommendation |
| --- | --- |
| Missing evidence, nonfinite value, mismatch or derivative failure | Stop and repair verification or arithmetic |
| For either primary arm, either block at 245 loses ≥10 percentage points from gated input to final projected dictionary accuracy averaged over key directions, or >50% of active key or value coordinates saturate in a sampled cell | Review decoder or saturation on frozen states first |
| For both primary arms, the same one of U vs native, D vs native or SU vs S benefits the equal-weight far mean by ≥0.05 and costs ≤0.05 on each near cell | Prioritize a separate matched-norm direction study |
| For both primary arms S improves far/1 by ≥0.05 and the equal-weight far/4 and far/16 mean by ≥0.05, improves mean margin at far/1, and costs ≤0.10 nats and ≤5 percentage points accuracy in each near cell | Promote the conditional fixed-scale pilot below for review |
| Otherwise | Stop. No gain selection, extension or new training |

D0, M0, lag strata, rank, gradient and optimizer summaries are
descriptive unless used above. A positive diagnostic cannot establish
a learned improvement or distinguish quaternion from complex binding.

## Conditional pilot draft

Use a **new** common initialization 71 and data 72 with fresh receipts
and disjointness through v2. Freeze the same synthetic calibration
recipe on initialization 71 before training. Fit native C2-0 and Q4-0,
their fixed S counterparts, M0, T0 and T1. Keep the v2 architecture,
loss, schedule, gate, write bound, unity memory controls, batch size,
validation size and exclusive stage guards. The sole change within
each pair is one fixed post-projection multiplier per block in
training and evaluation. Use identical initial tensors and examples
within pairs. Never select gains by accuracy. Preserve all failures.

| Stage | Work | Positions |
| --- | --- | ---: |
| Disposable parity and resume | 7 × 5 × 4096 | 143,360 |
| Fresh T0 and T1 through v2 control gates | 2 × 1,220 × 4096 | 9,994,240 |
| Five matched memory fits to 245 only | 5 × 245 × 4096 | 5,017,600 |
| Maximum | 3,700 × 4096 | 15,155,200 |

Leave 2,554,368 of the remaining 17,709,568 unused. No older T0/T1
or M0 fit can substitute for a fresh matched control. Reuse code and
audit commitments only. Stop on invalid controls or leakage. At 245
score the same six first-query validation cells on the fresh seed.
Require both scaled arms to improve far/1 accuracy by at least five
points over their own native fit, lower mean far/4 and far/16 NLL
by at least 0.10 nat and lose at most two points at each near load.
Report M0 gaps, target versus interference and every miss. End at 245
regardless of outcome. This draft grants no dispatch or later stage.
