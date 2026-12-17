## 3. Control models and fixed starting configuration

### 3.1 Comparison matrix in binding order

| ID | Variant | Decision |
|---|---|---|
| T0 | Transformer, global GQA | Tests whether the task is learnable in principle. |
| T1 | Identical Transformer, W=32 | Negative control for far retrieval, positive control for near retrieval. |
| A0 | Local attention + real state with separable additive Write, theta=0 | Mandatory control for explicit binding. |
| D0 | Like A0, but with a fixed, defined multiplicative Write, theta=0 | Control model for H2 and H-Bind. |
| D1 | D0 + fixed phase-rotating modes, identical multiplicative Write | First spectral test variant. |
| D0-L | D0 with shared ridge lag read (θ=0, 2.4a) | Mandatory: real-valued reference in A-T. |
| D1-L | D1 with the same complex ridge lag read, P1 and P2 separately | Mandatory: main candidate in A-T, two configurations. |
| L16-L | Order-16 Legendre/LMU (real coupled recurrence), ZOH, 16 payload channels, shared ridge rule | Mandatory strong time control already in the screening, 1024 B/block; not the same Write encoder. |
| D1-T-phase | D1 with v0.6 plain phase alignment | Optional decoder ablation, not in the mandatory screening. |
| M0 | Local attention + 16×16 outer-product state, FP32, without decay | Mandatory control, not a recall upper bound. |
| M0-d | Exactly M0 with the same decay grid on 16 matrix rows as D0/D1 | Mandatory control against decay confounding. |
| D1-U | D1 without active mode gating (uniform weights); matched Unbinding and, if applicable, alignment remain | H2a: isolates mode gating. |
| D1-T-noalign | D1 in A-T without analytic lag read, otherwise identical | After screening: separates ridge/phase read from rotation without alignment. |
| D0-I | Non-rotating, uncoupled real decay modes | Rules out an advantage caused by unfavorable D0 decay coupling. |
| LRU | Parameter-matched LRU-like control with complex diagonal states and linear readout | Mandatory before any novelty claim. |

T0/T1/A0/D0/D1/M0/M0-d form the binding screening in A-K; A-T comprises T0/T1/A0/D0/D0-L/D1-L/L16-L/M0/M0-d (nine model families, **ten training configurations** because of D1-L-P1/P2). D1 without ridge is tested in the time arm only as a mathematical phase-only reference or as a separately trained ablation later. D1-U, D0-I and LRU follow if there is a robust or unclear phase signal. D0/D1 already use a precisely defined multiplicative Write; A0 tests missing binding interaction, M0-d controls for decay. If D0/D1 are both at the floor and M0/M0-d work better, first examine readout and cross-talk/binding diagnostics, or a separate new control experiment, before further phase experiments are approved. If D1 loses but D0 is clearly better than T1, the readout can be investigated further separately; a phase advantage is then not supported. No conclusion from unmatched resources.

L16-L as the LMU/Legendre control already runs now (2.4b). Before language training, or before a publication-relevant novelty claim about the time arm: further state-byte-matched HiPPO-LegT and FouT/S4 with explicit lag read per 1.2. Beyond that: Griffin or Mamba-3 as a close hybrid/phase baseline, and Gated DeltaNet as a strong overwrite/retrieval comparison. RetNet optionally, for statements about damped KV retrieval. Mamba-2/Gated DeltaNet alone are not sufficient phase controls [5–9]. An LRU-like reimplementation must be labeled as such and must not be presented as a complete reproduction of the LRU paper.

### 3.2 Toy configuration

| Parameter | Starting value |
|---|---:|
| Model width d_model | 256 |
| Blocks | 2 |
| Attention heads / KV heads | 4 / 2 |
| Head dimension | 64 |
| SwiGLU hidden dimension | 768 |
| Key vocabulary | 4096 |
| Value classes | 256 |
| Types | WRITE / QUERY / FILLER (A-T: QUERY_OFFSET with TIME; B additionally marker tokens) |
| State modes M / channels C | 16 / 8 (D0/D1) |
| Matrix state M0/M0-d | 16 × 16, FP32, 1024 B per block |
| Legendre state L16-L (A-T) | 16 basis coefficients × 16 payload channels, FP32, 1024 B per block, ZOH window 512 |
| A0 / D0 / D1 Write | separable additive / multiplicative / identically multiplicative per 2.4 |
| M0 / M0-d decay | a=1 / a_row identical to the vector modes |
| Read/Write rank | 32 |
| Local window W | 32 incl. own position |
| State / decay / rotation | FP32 |
| K | 1 |
| Training length | 512 positions |
| Test lengths | 512 (H1/H2 primary, in-distribution); 2048/8192 (separately, E1) |
| Smoke | Seed 11, first 1M positions as an intermediate measurement, no architecture decision |
| Screening | Seed 11, 4M positions per variant **and task arm**; per arm, a shared step-up to 10M |
| Final candidate comparisons | Seeds 11, 23, 47 |
| Effective batch budget | 4096 positions (8 × 512) |
| Optimizer | AdamW, initial LR 3e-4, weight_decay 0.1 |
| Precision | FP32 reference first, BF16 model activations only after parity |

All variants share data order, embedding/head definition, query positions, loss masks and seed set. T0/T1 have exactly equal parameters; A0/D0/D1/D0-L/D1-L have exactly equal parameters (the L variants have additional fixed constants, no additional trainable parameters); M0/M0-d have exactly equal parameters. A0/D0/D1/D0-L/D1-L/L16-L/M0/M0-d are exactly state-byte-matched (1024 bytes per block); the matrix and vector projections, parameters and FLOPs differ. Between Transformer and hybrid, report both the natural parameter counts and, if needed, a parameter comparison matched to ±5% (e.g. via FFN width). Compare separately at equal position budget, active parameter budget, measured FLOPs and runtime. None of these matchings replaces another.

Proposed config (must be implemented):

```yaml
experiment: slrn_toy_v011
stage: A
task: A-K # second separate run: A-T
variant: D1
seed: 11
model:
  d_model: 256
  n_blocks: 2
  heads: 4
  kv_heads: 2
  ffn_dim: 768
  rope: true
memory:
  window: 32
  modes: 16
  complex_channels_per_mode: 8
  projection_rank: 32
  decay: fixed_logspaced
  half_life_range: [4, 4096]
  phase: fixed_logspaced_permuted  # D0/D0-L/A0: zero
  period_range: [4, 4096]
  frequency_permutation_seed: 314159
  readout: tied_key_hadamard_then_query_gated
  public_lag_alignment: false # A-T: true, A0/D0 theta=0
  offset_feature_dim: 3
  lag_decoder: none # A-T D0-L/D1-L/L16-L: shared_ridge_rule
  legendre_order: 16 # L16-L only
  legendre_window: 512
  legendre_payload_channels: 16
  legendre_discretization: zoh
  legendre_normalize_impulse: true
  lag_ridge_trace_fraction: 0.001
  lag_grid: [0, 511]
  lag_weight_norm: rms_abs_one
  permutation_algorithm: numpy_default_rng_PCG64
  time_phase_permutation_seeds: [314159, 271828]
  state_dtype: float32
  write_dtype: float32
  iterations: 1
  matrix_state_shape: [16, 16]   # M0, instead of vector state
  vector_write: multiplicative_tanh_product   # A0: separable_additive
  vector_write_max_norm: 1.0
  feature_interface_A: direct_shared_key_value
  feature_interface_B: post_local_context
  matrix_decay: none      # M0-d: matched_mode_rows
  key_normalize_eps: 1.0e-6
data:
  sequence_length: 512
  key_vocab: 4096
  value_classes: 256
  queries_per_sequence_max: 8    # A-K: min(8, n_pairs); A-T: exactly 1
  time_key: reserved_TIME
  time_primary_offsets: [128, 160, 192, 224] # train/val/seen
  time_heldout_offsets: [144, 176, 208] # test only, same context
  time_primary_write_counts: [2, 4] # N8/16+ secondary stress, all sweep points trained
  time_near_offsets: [8, 16, 24, 31]
  time_query_position_range: [384, 511]
  pair_counts: [1, 2, 4, 8, 16, 32, 64, 128]
  primary_lag_bin: [128, 255]
  answer_loss_only: true
  answer_tokens_in_input: false
train:
  effective_batch_positions: 4096
  total_positions: 4001792       # v0.11: 977 full updates (screening)
  smoke_checkpoint_positions: 1003520 # v0.11: logging threshold after full update 245, no split batch
  escalation_limit_positions: 10002432 # v0.11: 2442 full updates
  optimizer: adamw
  peak_lr: 0.0003
  weight_decay: 0.1
  grad_clip: 1.0
  warmup_fraction: 0.05       # v0.11: of escalation_limit_positions (10M) = 122 updates
  lr_schedule: warmup_then_constant # v0.11: no decay; 4M = prefix of 10M
```

One million positions at 4096 positions per effective batch are only about 244 updates, spread over eight pair counts and several lag bins. 1M is exclusively a smoke/learning-curve checkpoint. The screening is planned from the start with 4M positions per variant (about 977 updates); if the reference is insufficiently learned, increase jointly up to 10M (about 2442 updates). At 4M positions, A-T has only 7816 training sequences and thus 7816 query targets (977 full updates); at 10M, 19536 (2442 updates). Despite the extended screening, this is a weak signal and not a reason for rejection if T0/T1 learnability is missing. Distribute training sequences stratified over every pair count and lag group; log the actual sequence, query and update budgets per bin. Do not reject any architecture on the basis of an undertrained 1M checkpoint.

---
