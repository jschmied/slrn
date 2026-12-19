# H2-T stage 1 · matched local attention for the A-T memory screen

**Decision requested after CPU review.** This amendment preregisters one
exploratory G2a comparison on trained offsets. Stage 1 covers only the
[isolated model](../slrn/at_h2t.py) and [hand-built CPU tests](../tests/test_at_h2t.py).
No experimental data, fitting, GPU job or pilot extension is authorized
by this document. The [seed-12 pass](results/at-shift-v2-2026-12-19/README.md)
closed the shifted control test. Both earlier A-T stops stand.

## Question and scope

With the same public request, local attention and ridge rule, does a
rotating diagonal basis (D1-L) recover the requested value more often
than a non-rotating one (D0-L)? A higher score against D0 alone could
reflect explicit lag decoding. A comparison against L16-L tests whether
the rotating basis is competitive with a coupled real basis.

This amends [plan v0.12](plan/README.md) sections 3, 4, 6 and 7 for
this screen only. Use seed **13**, a fresh namespace, shifted attention
throughout, **977 updates without escalation**, and the v2 control gates.
The primary comparison uses only seen offsets. Near is a control.
Holdout, AT-Spacing and confirmation data stay sealed. There is no
G2b release, A-K reopening, change to native D0, new decoder tuning or
selection of a seed, permutation, architecture or checkpoint. One seed
cannot settle H2-T, interpolation, novelty or practical superiority.

## The shared path

The public lag Δ changes the query's rotary position to t−Δ in both
blocks. Keep keys, causal masks and cache positions on document time.
Only T0 is global. T1 and all eight hybrids have W=32. Their two local
blocks can reach at most 62 positions back. A write 128–224 positions
back is therefore outside the local path. Editing just its value tests
whether the recurrent path carries information unavailable to T1.

Reuse the native embedding, query feature, projections, feed-forward
layers and head. Initialize every model from the same seed in the same
order before constructing its memory. Keep the native writes, decay at
each valid position, reset, read, gate where present and residual addition.
The v2 control block omits memory. Substituting it for a hybrid block
would remove the effect under test. The adapter instead passes the masked
public lag to shifted attention for one forward and retains the native
block. No candidate list, label or write address enters the model.

- D0-L and both D1-L permutations use the [same ridge procedure](../slrn/filters.py).
  For impulse matrix B over ages 0–511, solve
  `(BB* + λI)c = B[:, Δ]`, with λ = 0.001 trace(BB*) / 16. Normalize
  each lag vector to unit RMS with the existing floor. Conjugate once
  at read time. Keep the tied key, learned gate and projection. Only
  the prescribed rotations and their induced coefficients differ.
- Keep L16-L's order-16 Legendre basis and the same ridge rule. A0 and
  D0 control binding and the explicit read. M0 and M0-d control binding
  and decay. All eight carry 1,024 FP32 state bytes per block. Report
  parameter, FLOP, runtime and memory differences separately.
- Namespace the checkpoint variant while retaining P1/P2 independently.
  Never load native, v1, v2 or opposite-permutation weights. Keep the
  four pinned source files and both prior control runs unchanged.

## Stage 1 acceptance on CPU

Run `python -m pytest -q tests/test_at_h2t.py` from the repository root.
Use eager FP32 with one CPU thread and hand-built examples only. No
optimizer step. Reject any failed check.

1. Check all ten identities and exact shared weights. Compare each hybrid
   with reads suppressed in both blocks from position zero against
   T1-shift, and the two controls against their v2 counterparts. Require
   exact logits and KV at matching chunk boundaries. Compare chunked
   versus whole logits and KV with absolute and relative tolerances
   2e−5, positions exact. Cover padding, reset, cache continuation,
   nested forwards, causality and changes to prior documents.
2. On the constructed histories an edited distant write must change both
   blocks' states. With reads enabled, require changes in both reads and
   a maximum query-logit difference above 1e−6. With reads disabled,
   require identical distant logits. A near edit must remain observable.
   Check finite nonzero attention and memory gradients. Sensitivity alone
   cannot demonstrate correct retrieval.
3. At N=2 and 4, change only Δ on the same prefix. Require identical
   writes and states. Compare D0-L, both D1-L permutations and L16-L
   with an independent FP64 impulse sum, ridge solve, gate and projection
   in each block. State tolerances are 2e−6 absolute and 3e−5 relative.
   Read tolerances are 5e−7 absolute and 4e−5 relative. Mismatching the
   request rows must fail the read comparison.

## Proposed matrix after a separate go

Freeze **at-h2t-v1** before generating any histories. Derive new data
domains and case IDs using namespace and seed 13 throughout the
[v2 recipe](at-redesign-proposal.md#fresh-data-boundary), replacing the
historical namespace, seed and training cap. Use four near lags
(8, 16, 24, 31) and four seen lags (128, 160, 192, 224). Preserve the
512-position task, one query, uniform 256-way payloads, symmetric
candidates, shuffled 16-cell training blocks and offset balance.
Keep main-stream collisions. Reject candidate value collisions only for
interventions. Record repeated public prefixes, never deduplicate them.

Freeze only the 7,816-history training prefix. Before fitting, check
every sample against the independent temporal oracle and commit recipes,
ordered stream and cell hashes, counts and audit results. Recheck hashes
during consumption. Use disjoint train, validation, near, seen, replication
and intervention streams. Pair identical histories, order, original
offsets and intervention partners across all ten configurations. Bind
each checkpoint to commit, namespace, configuration, seed, permutation,
manifest and cursor. No earlier stream, score or checkpoint enters.

1. Run T0 and T1 first. Use FP32, 8 × 512 positions per update, query-only
   cross-entropy, AdamW, decay 0.1, clipping 1, 122-step warmup and
   constant 0.0003 thereafter. Steps 62, 123 and 245 are smoke logs only.
   At 977, validate on 16,000 histories across loads 1, 2, 4, 8, 16, 32,
   64 and 128 in both bins. Require T0 seen and T1 near each ≥900/1,000
   at N=4. Either miss means **STOP**. No 2,442-step path.
2. Score the locked controls once. Apply [all v2 gates](at-redesign-proposal.md#confirmation-amendment-for-at-shift-v2)
   unchanged after validation. Each sweep or replication cell has
   1,000 histories, 250 per offset. Require ≥90% separately at N=2/4
   for T0 near and seen, both T0 seen replications and T1 near. Require
   ≥90% on T1 near N=4 edited labels. For interventions draw 1,000
   distinct-candidate histories per bin and load (N=2/4), 250 per original
   offset. On each history ask all min(N, 3) candidates and pair the
   original with one uniformly chosen alternative. For T0 near and seen
   and T1 near at each load require ≥90% accuracy averaged within history,
   ≥80% both correct on the pair and ≥70% all three correct at N=4.
3. For T1 seen use eight sweep loads and two independent replications.
   Require every target increment modulo 256 to change no query logit
   by more than 1e−5. Require the pooled 97.5th percentile ≤1/256 + 0.01
   using the v2 seed-11 bootstrap, 10,000 draws across 40 stream, load
   and offset groups with the same zero-hit fallback. Stop if any
   cell's inclusive Binomial(1000, 1/256) upper tail is below 0.005
   (11 or more hits). Count original responses only.
4. Only after every control passes, fit all eight hybrids at exactly
   977 updates each. Evaluate the same validation, sweeps, replications
   and interventions. Replay the 18,000 main and replication rows from
   position zero with both memory reads off, then repeat the 10,000
   distant target edits in that mode. Require the same 1e−5 isolation
   bound with reads off. The fitted weights can differ from T1.
   Report every hybrid outcome, including failures at retrieval.

Stop on any control miss, leakage, failed parity, nonfinite value,
missing evidence, digest mismatch, overrun or interruption. Preserve
partial evidence. No retry, substitute model or shortened matrix.

## Estimation and reporting

Use the seen **sweep** at length 512 for the primary exploratory
contrast. For each permutation compute paired top-1 accuracy differences
in percentage points, D1-L minus the **same D0-L**. Average the four
offsets equally within N, then N=2 and N=4 equally, then P1 and P2
equally. Publish both components and P2 minus P1. Keep replications
separate. Opposite signs make the pooled result inconclusive. Never choose the
better permutation or count the shared reference twice.

For descriptive 95% intervals use 10,000 paired history bootstrap
draws with NumPy default_rng(11). In sorted (stream, numeric load,
original offset) order, resample within each group at its original
size. Share each draw across models, permutations, read modes and all
requests on that history. Recompute the contrast in every draw and
report the 2.5th and 97.5th percentiles. These intervals condition on
one seed. No formal family decision, equivalence or seed stability claim.

Report the following even when the primary contrast is small.

- Raw paired rows, counts, per-offset accuracy, NLL, candidate hit and
  mass, stored versus unstored errors, full capacity curves and K90/K50.
  N=16 is a secondary stress test. Report D0-L minus D0, both D1-L
  variants versus D0 and L16-L, D0-L versus L16-L and L16-L versus T0.
- At N=2/4 change only Δ and ask every candidate. Report winner change,
  both and all correct, within-history log-probability lift and accuracy
  with reads off versus on for the main sweeps. Failure to respond to Δ
  despite high marginal accuracy warrants checking candidate shortcuts.
- Flag joint floor (both ≤10%) and ceiling (both ≥97%) per load and
  permutation. If both primary loads are uninformative for a permutation,
  the contrast is inconclusive. Keep all terms and report individual
  cells without reweighting. Diagnose state capacity, readout and
  interference before drawing any conclusion about phase.

## GB10 planning estimates for a separate decision

At 977 updates each model consumes 7,816 training histories and 4,001,792
positions. Ten add 40,017,920 to the existing 36,012,032 for **76,029,952**
positions. Escalating all ten to 2,442 would instead reach 136,036,352,
above the A-T ceiling of 100,024,320. The remaining position budget
does not by itself grant GPU time.

These are projections from historical FP32 runs, with one active model.
The rate and training peak columns use [G1 A-T measurements](results/g1-gpu-preflight-2026-12-17.json)
on the native backbone (five warmups and 20 timed updates). The cache
column includes both blocks' KV, positions and recurrent state at length
512 from [the state accounting](results/g1-state-memory-2026-12-17.json).
The peaks are training proxies only. They exclude the full evaluation
and allocator reserve.

| Model | G1 positions/s | Train s | Eval forwards | Eval s | Total s | Train peak MiB | Cache B/sequence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 | 337,924 | 16 | 44k | 40 | 56 | 354 | 1,056,768 |
| T1 | 338,899 | 16 | 55k | 50 | 66 | 337 | 66,048 |
| A0 | 21,562 | 242 | 72k | 220 | 462 | 351 | 68,096 |
| D0 | 21,321 | 245 | 72k | 220 | 465 | 351 | 68,096 |
| D0-L | 21,486 | 243 | 72k | 220 | 463 | 351 | 68,096 |
| D1-L-P1 | 21,411 | 243 | 72k | 220 | 463 | 351 | 68,096 |
| D1-L-P2 | 21,601 | 241 | 72k | 220 | 461 | 351 | 68,096 |
| L16-L | 34,013 | 153 | 72k | 220 | 373 | 349 | 68,096 |
| M0 | 42,591 | 123 | 72k | 143 | 266 | 348 | 68,096 |
| M0-d | 42,700 | 122 | 72k | 142 | 264 | 348 | 68,096 |

- Training seconds equal 1.30 × 4,001,792 divided by the unrounded G1
  rate. The allowance reflects the gap between short loops and full
  runs, including data preparation. For example, G1 M0 reached 42,591
  positions/s in A-T versus 33,388 in a full A-K run. Round times and
  peak MiB up. This allowance is a planning assumption. We have no
  measured shift overhead for hybrids.
- Evaluation counts individual sequence forwards, including repeated
  requests. Each model gets 16k validation, 18k main and replication,
  and 10k intervention forwards on 4k histories. Add 11k T1 edits or
  28k hybrid read-off forwards including edits. Divide the
  [G2a evaluation times](results/g2a-2026-12-17/A-K-A-T-auto.csv) by
  histories plus replays and multiply by the proposed forward counts.
  Scale T0/T1 from their native A-T validation rows (16k each). For
  M0/M0-d use their A-K rows. For the other hybrids
  use A-K D0 (46k histories plus 6k replays for each hybrid proxy).
  The earlier time arm stopped before fitting hybrids. Different tasks,
  batching, scans and intervention overhead make these estimates uncertain.
- Total **3,339 seconds**, or **about 70 minutes (1.16 GPU hours)** with
  25% added for startup, parity, checkpoints, verification, I/O and
  cleanup. This excludes a separate device preflight. The v2 control
  job's 360-second cap does not allocate time for this matrix.

Before any GPU work, review the CPU evidence and authorize the device
preflight separately. On the exclusive GB10 verify scored FP32 parity
(same top class, maximum logit error ≤1e−4), measure actual training
and evaluation rates per model, and log parameters, static tables,
state, FLOPs, allocated and reserved peaks including evaluation, and
process memory. Use the [measurement protocol](plan/07-statistics-and-gpu-protocol.md)
and account for preflight separately. Recompute the full cost before
a matrix decision. Stop if the dispatcher cannot cover the full budget,
including cleanup and descendants. Keep all other tasks and stages frozen.
