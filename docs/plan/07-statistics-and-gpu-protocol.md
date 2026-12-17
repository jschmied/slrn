## 7. Statistics and GPU measurement protocol

### 7.1 Sample size and analysis

For paired accuracy differences, the uncertainty depends on the discordant cases. With 1000 **independent** cases and about 25 % discordant pairs, the approximate 95 % half-width is about 3.1 percentage points. That is on the order of the H2 target. With 10000 independent cases it would be about 1 percentage point (ordinary 95 % CI; stricter simultaneous CIs are correspondingly wider). Several queries from the same sequence, however, are not independent.

- Screening: at least 1000 paired queries per important bin, spread over independent sequences.
- Confirmation: initially plan 1000 independent sequences per primary test cell (A-K: 4 or 16 pairs; A-T: 2 or 4 writes, separately for each offset split, distributed evenly over offsets). If more precision is needed, raise the number of sequences up to 3000 according to a CI precision criterion fixed in advance, e.g. a target half-width ≤1.5 percentage points for the primary paired H2 mean per arm, taking the simultaneous CIs into account. Aim for at least about 10000 queries in the whole main comparison, where sensible. With a low pair count, fewer distinct queries per sequence are available. The number of independent sequences is what matters. For additional sweep cells and E1, a smaller sample size fixed in advance is enough at first; do not interpret every exploratory curve point as a formal significance test.
- For 8192 stress tests with high compute cost, use a smaller, clearly reported sample (e.g. 200 sequences). No confidence claim equivalent to the main test.
- Paired cluster bootstrap over sequences, within one seed and each pair count fixed in advance; pair the same sequences in both models. For each of the three main H2 tests, compute the preregistered mean per bootstrap draw separately by task arm and offset split (A-K: N4/16; A-T: N2/4, both fixed permutations weighted equally); in A-T, stratify by offset within each N cell. In every bootstrap draw, use the same drawn sequence IDs for P1, P2 and the once-trained D0-L, which preserves the correlation of both contrasts; never treat P1/P2 as independent seeds or as additional independent test cases. A-T has exactly one query per sequence; there, 1000–3000 sequences per cell correspond to 1000–3000 queries. Do not reach the ~10000-query orientation from A-K artificially through duplicated A-T queries. Determine K90/K50 as descriptive discrete capacity measures from the same resampled curves. Keep queries within a sequence together. Show results of all three seeds, the spread, and confidence intervals per seed. Optionally, add a hierarchical bootstrap analysis over seeds/sequences as a sensitivity analysis; with three seeds, do not claim spuriously precise generalization.
- **Confirmation CI across seeds (v0.11, fixed before G2):** **Manifest policy:** all three confirmation seeds are evaluated on the same test manifest per evaluation phase. **Bootstrap:** in each replicate, draw the sequence IDs once per stratum and use them for all three seeds, both models and both permutations; compute the preregistered effect per seed, average the three seed effects with equal weight, and only then take quantiles. Resampling separately per seed on a shared manifest is wrong: it removes the shared case difficulty and can make the decision CI too narrow. An interval with seeds as a random effect (hierarchical bootstrap over seeds and sequences) stays a sensitivity analysis and does not change the decision. **Precision estimate:** at 25% paired discordance, zero mean difference, independent N cells and fully correlated P1/P2, the simultaneous 98.333% half-width of the two-cell mean at 3000 sequences per cell is about 1.545 pp **per seed** (the same under perfect correlation of the seed contrasts). For the mean over three seeds with equal correlation ρ of the seed contrasts it is 1.545·sqrt((1+2ρ)/3) pp, i.e. 0.892 pp at ρ=0. The 1.5 pp target refers to the three-seed mean. **Precision not reached** at the cap of 3000 sequences is a registered outcome: report the achieved half-width, add no further sequences, and apply the decision rules with the actual interval.
- Fix new test cases for subsequent hypothesis tests, or their test manifest, in advance. Confirmation only for the defined main tests H1, H2-K, H2-T-seen and H2-T-holdout; protect the H2 family simultaneously as in G2b; report the remaining sweep and extrapolation points as descriptive/exploratory; with several formal additional tests, correct for multiplicity, e.g. with Holm. Report accuracy, error types, loss / query, absolute differences in percentage points, number of discordant cases, memory and time.
- With zero correct answers, time per correct answer is undefined. Wrong cases count toward the total measured time.

### 7.2 Spark preflight and time budget

The published llm.mojo comparison for a GPT-2-like run on GB10 reports about 30k tokens/s with optimized BF16 kernels and roughly 3.8× less with PyTorch BF16 [12]. That corresponds to roughly 8k tokens/s as an orientation for a **different model and a different configuration**. It is not a measured value for SLRN. Small toy models, Python overhead, the scan implementation, answer masks, FP32 state and other batch sizes can give strongly different rates. Therefore plan from the start for both 4M screenings (seven A-K plus ten A-T training configurations, 68M positions in total), optionally a step-up to 10M per arm (at most 170M positions), each with seed 11. GPU time = sum over variants and arms of budget / individually measured training rate, plus a test/checkpoint reserve (e.g. 25 % as a planning buffer). Purely illustrative order of magnitude at 8000 positions/s for every variant: about 2.36 h for 68M or 5.90 h for 170M of pure training time; with 25 % reserve about 2.95 or 7.38 h. Preflight the dense L16-L recurrence separately; it can have considerably different rates, and the times are not a measurement. Estimate the additional held-out and AT-Spacing evaluation (30,000 sequences per seed/phase over ten A-T configurations, at context 512) separately from the measured eval rate; AT-RandomNear is an analysis of the same cases plus offline diagnostic time. No additional model training through v0.9. Do not report this as expected SLRN throughput; the new read operation and the lower query density in A-T can affect the measured values. Budget further seeds and optional ablations separately.

For sizing only: 100M language tokens at 8132 tokens/s ≈ 3.4 h; 15 such runs ≈ 51 h of pure training time without evaluation, learning-rate search and checkpoints. This is why language training is not part of this pilot.

```text
Comparison time (seconds) = Σ over task arms, variants and seeds
                          (N_train_positions / measured rate)
```

**Preflight exclusively on the Spark:** no parallel GPU inference job, build, compilation or heavy I/O. First measure short FP32 and BF16/FP32-state runs with the actual variant, batch size, and backward + optimizer. At least five warmup steps, then a sufficiently long measurement (e.g. 50 steps). Record positions/s, queries/s, GPU memory and wall time per variant. Plan the remaining budget from that; do not estimate hardware times from theoretical FLOPS.

Stop on numerical errors, a non-reproducible benchmark, obvious leakage, or missing T0 learnability. The definitive pilot scope is the small budgets described above; any extension beyond the common 10M upper limit needs a documented new experiment decision.

### 7.3 Computed memory comparison of the toy model

Assumptions: batch 1, 2 attention blocks, 2 KV heads, head dimension 64, BF16 KV (2 bytes), local W=32, M=16, C=8, FP32 state (4 bytes), one memory state per block (A0/D0/D1: 16×8×2 real; M0/M0-d: 16×16 real).

```python
kv_global = 2 * L * H_kv * d_head * T * b_kv
kv_local = 2 * L * H_kv * d_head * min(T, W) * b_kv
state_bytes = L * M * C * 2 * b_state
matrix_state_bytes = L * 16 * 16 * b_state
# BF16 KV = 1024 B/position; both FP32 states in total = 2048 B.
```

| Context | Global KV T0 | Local KV T1 | A0/D0/D1/M0/M0-d: local KV + state |
|---:|---:|---:|---:|
| 512 | 512 KiB | 32 KiB | 34 KiB |
| 2048 | 2 MiB | 32 KiB | 34 KiB |
| 8192 | 8 MiB | 32 KiB | 34 KiB |

This is only the computed persistent memory footprint, without further buffers. With FP32 KV, the KV component doubles. Measure actually allocated and reserved bytes, weights, projections, workspaces, training tensors and temporary states, and report them separately. In training, materialized states [B,T,M,C,2] can need considerable memory. Test the chunked scan only after correctness. Do not claim that 60× less computed context memory at 2048 automatically produces 60× faster inference.

### 7.4 Metrics

| Metric | Protocol |
|---|---|
| Retrieval | Exact match per distance/pair load, paired difference, seed spread; complete curves and K90/K50 at length 512, E1 separately |
| State diagnostics | Write/state norm, gate saturation, M0/M0-d key Gram matrix: off-diagonal RMS and crosstalk/signal per 2.5; D0-L/D1-L-P1/P2/L16-L filter response/condition, cross-candidate/gain per 2.4a/2.4b; write, state, readout/residual norms and target/candidate/other interference separately by permutation, split, N and distractor lag; spacing curve and actual near-write strata per 2.4c/4.2b |
| Training | Loss per query, positions/s, queries/s, wall time, updates, trained parameters and tokens/events |
| Prefill / Decode | Batch 1 and 4, lengths 512/2048/8192, fixed output length, p50/p95 time, at least 5 warmups + 20 measurements, for stress tests possibly a smaller, clearly stated sample |
| Memory | Persistent context, KV and state separately; CUDA allocated/reserved, peak, unified-memory process values separately where applicable |
| Hardware traffic | Available DRAM/L2 counters separate from the standard latency benchmark; if unavailable, N/A instead of an estimate |
| Energy | Only if reliable power data are available; integral over runtime, report J/correct answer and the measurement limits |

Use CUDA events or synchronized wall-time measurement; keep compiler/warmup time separate. The profiler itself can change timing. Do not use the naive scan reference against an optimized transformer as the final runtime comparison. Consider training and inference metrics separately.

---
