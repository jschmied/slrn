# Proposed amendment for A-K read gain

**Status — draft for review.** This document proposes one new A-K screen.
The [v0.11 plan](plan/README.md), its results and the A-T stop remain in
force. Before any new screening data are generated or inspected, approve
and version the rule below, then publish the frozen calibration record.
Merging this proposal alone does not start a run.

## Question and scope

Can a fixed increase in read amplitude improve retrieval under the original
mixture of loads and lags? In a seed-11 exploratory run at `802468a`, D0
trained only at N=1 reached 249/256 correct answers with calibrated gain
and 0/256 without it. With 16 writes the calibrated model scored 20.3%.
The first result motivates testing learnability. The second leaves capacity
and interference open. The experiment did not train at N=16 or test A0 or D1.

Use **one scalar per block, shared by A0, D0 and D1**, including any
permutation of D1. Derive the pair once from D0 and a reference M0 at
initialization. Sharing the same scalars preserves the common readout for
the D0–A0 binding and D1–D0 rotation comparisons. A0 and D1 can have different
read amplitudes after scaling. Report them without fitting separate gains.

For each valid query in block `b`, change only the residual addition.

```text
local_b  = residual entering the block + attention output
read_b   = W_read_b(W_read_a(gated matched state))
output_b = local_b + gain[b] * read_b       # before the feed-forward sublayer
```

Here `W_read_b` names the second projection in the existing code. Apply
the gain exactly once after that projection, using FP32. Keep non-query
reads zero. Keep the write normalization, state updates, decay, rotations,
gates, projection initialization and optimizer unchanged. The two FP32
constants cost eight static bytes per model and zero per sequence.
They are outside the optimizer. **T0, T1, M0 and M0-d stay unchanged.**
In particular M0 supplies the reference scale and retains its own readout.

## Calibration to freeze before screening

1. Use a separate deterministic calibration stream. From the v0.11 generator
   at `802468a`, call `generate_ak(1, seed=13_000_000 + i, lag_bin="far", full_load=True)`
   for `i = 0,…,63` in order. Each history has 512 positions and one query
   at lag 128–255. Feed only `Sample.public()` and select query rows by
   `kind == QUERY`. Use no targets, loss, predictions or task scores.
   These seeds differ from the exploratory calibration and evaluation seeds.
2. On CPU with one thread and deterministic FP32 operations, use PyTorch
   2.15.0 and the initialization at `802468a`. Call `prepare(11, "cpu")`
   **separately before constructing each** `ToyModel(variant, "A-K", "P1")`
   for M0 and D0. Use evaluation mode without gradients. Process eight
   batches of eight with zero initial state and no cache carry. Use the same
   inputs for both models. Discard these instances after calibration.
3. For each block compute the ratio below. Sum squared coordinates across
   all 64 query rows and all 256 channels in FP64, in batch order. Pool the
   sums before division. Capture the local vector immediately before adding
   the read and the projected read before applying that block's gain.

   ```text
   R(model, b) = sqrt(sum(read_b²) / sum(local_b²))
   gain[b]     = float32(R(M0, b) / R(D0, b))
   ```

4. Measure M0 once. Start D0 with unit gains. Compute and install the
   block 1 gain, then replay D0 on the same histories to measure block 2.
   The first read changes the second block's input at the same query.
   Install the block 2 gain and verify by replay that each **scaled**
   D0 ratio matches its M0 reference within `2e-5` relative plus `1e-8`
   absolute tolerance. Stop and report any zero or non-finite norm,
   non-positive or non-finite gain, or failed replay. Do not clip gains,
   substitute a constant, change the stream or try another seed.
5. Commit a versioned record before opening the new screen. Include the
   calibration code revision, environment, seed list, input SHA-256, both
   reference ratios, sequential D0 ratios, achieved ratios and exact FP32
   gain bits. Hash the public tensors in history order, each in the order
   `kind, key, value, lag`, as contiguous little-endian int64 bytes.
   Use the same constants for all three variants, loads, lags, training
   seeds, evaluation and resumed checkpoints. Reject a mismatched record.
   Do not reuse the numerical gains from the exploratory run.

## Proposed comparison and safeguards

- Retain the [chapter 6](plan/06-stages-budget-go-no-go.md) A-K controls,
  1:1 near/far sampling, load sweep, validation thresholds, shared budget
  and stop rules. Use fresh paired histories across all conditions. Fix
  data seed 12 for the new A-K train, validation and screening manifests
  with the existing phase separation. Retain initialization seed 11 for
  screening. Separate these two seed roles in the runner and reports.
  Verify disjoint histories from calibration and prior runs before training.
  If overlap occurs, stop and document it before revising the proposal.
- Run the seven A-K configurations from scratch plus a paired unscaled
  D0 on the same stream and budget. The main diagnostic is calibrated
  minus unscaled D0 far A1 accuracy at N=16. Report the paired difference
  in percentage points with a 95% interval resampling whole histories
  (2.5th and 97.5th percentiles of 10,000 paired bootstrap replicates,
  seed 11). Report all loads including N=1, NLL,
  read/local RMS by block, K90/K50, the memory-off replay and leakage
  checks. Keep chapter 6 comparisons and floor flags separate.
- Check zero reads off-query, unit-gain parity, identical gain bits across
  A0/D0/D1, unchanged controls, exact restart and unchanged dynamic state
  size. Repeat the first-query target-only memory intervention at N=16
  while retaining all local input features. Report intact minus target-only
  NLL so that stronger reads can be distinguished from increased interference.
- If the N=16 accuracy difference is non-positive or its paired interval
  includes zero, record no clear improvement at load. A gain at N=1 alone
  cannot establish improvement at N=16. A positive screen is exploratory and needs
  independent confirmation. Keep A-T and its held-out offsets closed.
