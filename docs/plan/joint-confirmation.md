# B confirmation · stopped after development

**[Completed · I-060](../results/i060-2027-01-02/README.md).** Joint and multistart conservation each solved 128/128.
All ten single-start conservation misses were recovered. The apparent
I-058 advantage disappears with multistart. STOP before confirmation.

**Original staged approval.** [I-058](../results/i058-2027-01-02/README.md)
met the [open criterion](reset-joint.md). First ask if the gain survives
competent optimization. Use the [AS design](active-structure.md).
Only the development stage is implemented. Confirmation requires
a passing development result and a separate lock and release.

1. Develop on four fresh blocks × 32 worlds of the same sensor class.
   Balance signs within block. Disjoint families of sensor parameters,
   starts and action aliases stay grouped by parent. Preserve the 256+64
   paid transitions and the entire per-world gate. Compare joint,
   Gaussian-only, the same joint computation with transition gradients
   blocked to the chart (check equivalence to density after scaling),
   conservation, direct kernel and retrieval. Retain the single-start
   versions. For nonlinear fits allow zero plus three fixed interior
   starts per arm, 100 solver evaluations each. Freeze the same refit
   and validation selector for every method. Include the validation
   minimum across all non-joint candidates as a competing policy.
   Charge its entire search. Report single arms as well.
2. Select by development solved count, breaking ties by total cost and
   then registered order. Record the strongest comparator, code hashes,
   all starts, tie policy, margins and independent verification before
   opening anything. Stop if the paired gain falls below five points
   or any reference fails. Never tune on failed confirmation.
3. Only on a separate release use eight independent blocks × 32 worlds.
   Require ≥5 points pooled over the locked comparator **and** over
   separate and blocked arms, positive gains in ≥7/8 blocks per contrast
   and paired 95% whole-block bootstrap lower bounds above zero.
   Resample eight whole blocks together across methods, 20,000 draws,
   percentile intervals. Publish each block and discordant pairs.
   Report every baseline, flag any stronger held competitor and withhold
   superiority if it erases the margin. A broken control, incomplete
   matrix or unauthorized exposure invalidates the comparison.
4. A separate replication would need new smooth sensor programs, e.g.
   bounded sine shears, with declared access to a common richer chart
   dictionary and an inverse reference. Keep it separate from familiar
   family interpolation. Price and lock this only after the first result.

**Estimate per stratum.** 3.168 CPU s / 16 worlds × 384 ≈ 76 CPU s at
pilot workload. Allow 6× for starts, blocked fits and verification,
then 2× contingency, ≈15.2 CPU min. Request at most **6 CPU min development**
and, separately, **12 CPU min confirmation**, one thread, 4 GiB, no GPU.
This buys 40,960 and 81,920 unique paid transitions respectively across
paired arms. Measure the first development block, include startup,
logging and checks, stop if projected cost exceeds allocation. Publish
fit and inference time, memory and sample use separately. These caps
are estimates, with no transfer of unused pilot time.

## Development lock · 2027-01-02

[Runner](../../slrn/reset_joint_dev.py). One CPU thread, 4 GiB,
360 seconds external limit. Use a fresh path for each invocation.

```sh
python -m slrn.reset_joint_dev --smoke --out dev-smoke.json
python -m slrn.reset_joint_dev --exposure-log "$LEDGER" --out dev.json
```

Smoke uses 891823 and two small worlds. Development only, in order,
uses 891876, 891878, 891879 and 891880. Check all reservations, then
draw once under lock on entry to each block. Stop after the first
block if four times cumulative wall or CPU seconds exceeds the cap.
An incomplete run gives no decision. No retries or seed overrides.

Preserve [B](reset-joint.md) generation, controls, bounds, solver and
scoring. Use starts (0,0,0), (−.65,.32,−.25), (0,−.32,.25) and
(.65,.32,.25), in order, for every chart. Blocked computes every joint
forward term but drops all transition terms before differencing and
step acceptance. Divide out the density loss weight .001 for equivalent
solver tolerances. Require exact agreement with separate on every fit
and validation trace. They are a paired implementation control.
Use B's original four settings per direct method.

Select the minimum summed four-step validation MSE in each family,
first setting on ties. The selector minimizes across those non-joint
winners in the order below. Report every candidate's validation and
cost, all selected test hit counts and each chart's zero start. Test
outcomes never pick a start within a world.

Rank joint and joint0 against controls ranked separately. Order controls
as structured, separate, blocked, kernel, retrieval, structured0,
separate0, blocked0, selector. Suffix 0 means zero start alone. Maximize
total solved worlds, then minimize cumulative fit plus validation plus
one batch of 128 depth-64 predictions per world in measured nanoseconds,
then prefer earlier listed. Include all 20 fits and validations for
the selector. Time the same prediction once for duplicate choices.
Timing selects among capability ties only. Report peak process memory.
Seven extra worlds are necessary for REVIEW. STOP ends this comparison.
Neither outcome automatically starts a held run.
