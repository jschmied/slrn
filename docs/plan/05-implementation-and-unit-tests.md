## 5. Implementation tasks and unit tests

### 5.1 Repository and tooling

Proposed scaffold, not yet implemented. No change to TensorFold/vLLM and no self-written CUDA kernels in the pilot.

```text
slrn/
  README.md
  pyproject.toml
  configs/
    toy_A.yaml       # A-K
    toy_AT.yaml      # A-T
    toy_B.yaml
  slrn/
    model.py
    attention.py
    spectral_state.py
    matrix_state.py
    scan_ref.py
    scan_chunked.py
    train.py
  data/
    synthetic.py
    manifests/
  tests/
    test_data.py
    test_recurrence.py
    test_matrix_binding.py
    test_write_formula.py
    test_matched_read.py
    test_temporal_query.py
    test_real_lag_decoder.py  # both bases and θ=0 parity
    test_phase_permutations.py
    test_legendre_ldn.py
    test_cross_candidate_metrics.py
    test_spacing_and_randomnear.py
    test_feature_parity.py
    test_causality.py
    test_state_commit.py
    test_parity.py
    test_gradients.py
  eval/
    retrieval.py
    capacity_curve.py
    spacing.py
    extrapolation.py
    overwrite.py
    perf.py
  runs/<run_id>/
    config.yaml
    environment.json
    git_commit.txt
    data_manifest.json
    metrics.jsonl
    checkpoint.pt
    report.json
  reports/
    comparison.csv
    decisions.md
```

Start with PyTorch using standard tensor operations. Profile before optimizing. Check, document and pin an ARM64/GB10-compatible Torch/CUDA version. Use the matching actual system state, not a CUDA version number copied over blindly.

Proposed CLI after implementation:

```bash
python -m pytest -q
python -m slrn.train --config configs/toy_A.yaml --variant T0 --seed 11
python -m slrn.train --config configs/toy_AT.yaml --variant T0 --seed 11
python -m eval.capacity_curve --run runs/<run_id> --length 512 --pairs 1,2,4,8,16,32,64,128
python -m eval.extrapolation --run runs/<run_id> --lengths 2048,8192 --pairs 16
python -m eval.perf --run runs/<run_id> --batch 1 --lengths 512,2048,8192
```

### 5.2 Mandatory unit tests

| Test | Acceptance |
|---|---|
| Oracle / data | An exact dictionary solves A-K/B, a position-addressed array oracle solves A-T; query targets are absent from the query input and are never inserted into the sequence as answers. Fixed cases for filler, multiple queries, invalid query, overwrite. |
| Distance and leakage | The actual query-write lag is correct; future tokens and a distant value intervention do not change T1 logits (FP32 within 1e-5, short reference run). |
| Rotation | At a=1 and w=0, the norm over 1000 steps in FP32 stays within 1e-3 relative. |
| Decay | Reference curve for short and long half-lives; relative tolerance 1e-4 on representative values not close to zero. FP32 a<1 also at 4096. |
| D0 parity | Set only theta to 0: same projection, state and gate shapes; no hidden capacity change. |
| Write formula | Given deterministic feature vectors and matrices, check A0 additive / D0/D1 multiplicative exactly against Section 2.4; write norm ≤1, non-writes exactly zero. D0/D1 write before rotation bit-identical with identical weights and fixture features (not necessarily after independent training). |
| Matched read / Unbinding | A single write with deterministic bipolar factors yields, at q=k, the expected value factor before gate/projection (including write scaling and decay); tanh factors yield analytically a(k)^2 ⊙ b(v). Check parameter identity of U_k in write/read, and that different q actually produce different coordinate-wise masks before the rank-32 reduction. A0/D0/D1 same read form; D1-U keeps Unbinding. |
| Shared ridge lag decoder | Check the FP64/complex128 normal equation and residual for both bases; RMS(abs c)=1, abs(c)≤4 and finite for all lags 0–511, no additional dynamic state. θ=0 in the D1-L code reproduces D0-L (c_im=0; scaling commutes with Unbinding); identical λ for both bases. Fixture for known complex writes: before Unbinding/gate/projection, compare against Σ_d conj(c_j)a_j^d exp(iθ_j d) w_{t−d,j}; with a uniform gate and identical writes, against h_Δ(d). Check d=Δ, Δ±1 and young lags in particular; test sign/conjugation and double-rotation errors explicitly. |
| Legendre/LMU state | A_d, b_d and B_L against an FP64 ZOH reference; stable spectral radius, impulse response for d=0..511, the same normalized ridge read procedure, real-valuedness, Norm(b_d)=1, write norm≤1, 16×16 FP32 bytes. Single-/multi-write read against the analytical sum, query/filler without write, padding/reset, no additional history. Payload width 16; count natural parameters and static constants separately. |
| Cross-candidate and gain diagnostics | Seen 12, Hold-out 6 ordered pairs (diagonal excluded); median/maximum of abs(h_Δ(d))/abs(h_Δ(Δ)) against the unrounded reference for D0-L/D1-L both P, L16-L and plain phase; gain and near-lag diagnostics kept separate. Decompose frozen model forward contributions into target/candidates/rest; the sum matches the logged total read within tolerance before/after the linear read; no target IDs in the forward. |
| Spacing/RandomNear diagnostics | Basis responses over all 97 target lags, both sides, s=1…64, Table 2.4c; fixed FP64 reference and exact AT spacing pairs. Per history check N=2, both candidates, symmetric target choice, exact lag difference, constant t under query intervention, exclusion of the seven exact query offsets from training/validation and the main Hold-out, d_train and distance to the main Hold-out against the table in 4.2b, and the contrasts s=8/16 against s=32 including the fixed anchor target group; do not assume separation of the feature distributions. AT-RandomNear: fixtures with a forced candidate closer than the random write, younger/older random writes, ties and R=∅; bins/counts/pairing correct. |
| Frequency permutation and filter diagnostics | Check the two fixed arrays from 2.4a, not inverse, over all modes. Test at one lag each on both real/imaginary coordinates; archived h curves and metrics for both factors in FP64 against the reference (only coarsely against the rounded table entries, unrounded fixture with tight tolerance). Only known bases and public lags, no target data. Both permutations are configuration factors for A-T; no post-hoc seed change. |
| Time candidates / query intervention | Check m=min(N,3) admissible candidate writes in every split, target Δ uniform among them, remaining writes outside all admissible offset positions. A targeted change of Δ to another candidate with an unchanged history yields the correct other oracle value; no copies into the main sample. |
| Held-out offsets | Assert that the train/validation public offsets ∩ {144,176,208} is empty; separate RNG streams/manifest hashes, the same 512 context lengths and N bins, no training/checkpoint selection on Hold-out. D0-L, D1-L and L16-L compute Δ directly via the same ridge rule, none of the four seen classes. All nine model families and ten training configurations receive identical public query inputs. |
| Time addressing / phase correction | Oracle at t−Δ; exactly N preceding writes, whose key is always TIME. Single write at different known lags: the analytical plain-phase fixture (D1-T-phase, not the main decoder) after R(−Δθ) matches D0 before Unbinding/projection (FP32 within reference tolerance). A wrong offset leaves a relative phase; with two writes, compare against the analytical sum. At θ=0, alignment is the identity. A-K read independent of a hypothetical/private target lag; no leak fields in the forward. |
| Offset parity | T0/T1 and all memory variants receive the same public ell features, only in A-T at valid queries. A-K/B ell=0. A distant value intervention in A-T does not change T1 logits; changing the public query Δ makes a different valid target write the answer. |
| Feature parity | All memory variants receive the same separate input key/value/query features in A; with identical feature input, no target- or variant-specific extra fields. The B adapter reads only u. Same query positions and masks. |
| M0 binding | Store two orthogonal basis keys with different values; matching queries return their values exactly; a value permutation changes the matching readout. Check random keys and the RMS crosstalk approximation separately. |
| M0-d decay | Same weights/writes and state initialization as M0; at a_row=1 bit-identical to the M0 reference step, with a_row in the test the decay per matrix row equals the corresponding vector mode. |
| State budget | A0/D0/D1/D0-L/D1-L/L16-L/M0/M0-d each exactly 256 active FP32 coordinates per block = 1024 bytes, no hidden persistent normalizers/slots. Measure physical allocator costs in addition. |
| Capacity/extrapolation fixtures | Sweep N equals the reported number of written bindings; for A3-L/A4-L the lag and pair count stay as in A1-H1, for A3-D/A4-D only the agreed distance/length change; no answer leaks. |
| Scan parity | Sequential FP32 update vs. chunk scan: rtol=1e-4, atol=1e-5 for small tensors; check chunk/reset boundaries. |
| Gradient | Small FP64 finite difference vs. autograd (rtol=1e-3, atol=1e-5), no NaN/Inf. |
| Prefill/decode | Full-sequence and incremental processing give the same states/KV and logits within a calibrated tolerance; start with FP32, mixed precision separately. |
| Write / commit | WRITE exactly once, QUERY/FILLER no write, but time decay exactly once per block/position; independent sequences/reset masks. |
| Stability | 32K–128K update steps with bounded inputs; no NaN/Inf, record state/write norms and gate saturation. |

Also test batches with mixed lengths, padding masks and packed document boundaries. No state or cache exchange between sequences. Mixed precision must keep the same semantics and in particular the decay curve.

---
