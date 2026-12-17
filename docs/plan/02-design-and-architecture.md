## 2. Experimental design and architecture

### 2.1 Two consecutive experiments

**Experiment A-K – Isolated key memory (implement first):**

All models receive the same events, with separately accessible key and value fields. A Write event contains key and value together; this removes the extra task of locating them at separate text positions. **This does not yet solve the binding in the compressed state, however.** The Write operation must preserve exactly this relation. Query events contain only the queried key, never the target value. A filler event carries no answer information.

```text
WRITE(A,7) → WRITE(B,3) → FILLER → ... → QUERY(B)
                                             Target: 3
```

The input functor uses separate trainable key, value and type embeddings. For WRITE, the key and value embeddings are combined (e.g. concatenation and a shared linear projection to d_model); for QUERY, only the key is processed, together with the type embedding and a constant zero component for the missing value. The shared backbone input is defined identically for all variants. **In Experiment A, A0, D0, D1, M0 and M0-d access the same separate key/value embeddings directly for the Write.** The raw features are provided per model through the same input functor; no variant has additional key/value fields or answer information. The feature tables get the same model-seed initialization; after that, each model trains its own weights. Equal feature access is not a claim of identical learned embedding vectors. In A, the query/read feature is the same direct key embedding for all memory variants. The local residual path still processes u. The difference lies in the Write/read architecture, not in who may see the separate fields. No precomputed associative lookup table, no hash with target values and no answer as input.

**Experiment A-T – Isolated temporal memory (second, mandatory screening arm):**

All Writes carry the same reserved key TIME (no individual key), independent random values and regular event positions. The query contains TIME and an explicitly requested offset Δ, but neither the target value nor the identity of a Write slot. The target is the value at position t−Δ (Δ in event positions). For the pilot, the offset is known as part of the task statement, not as information added after the fact on top of a key query.

```text
WRITE(TIME,7) ... WRITE(TIME,3) ... QUERY_OFFSET(160)
                   ↑                     Target: 3
                   └── exactly 160 positions ──┘
```

Every memory variant receives the same key/value interface as in A-K; in particular, a(q), or q for the matrix models, is computed from TIME and is independent of Δ. All nine model families of the time arm receive the same public offset information. D1-L and D0-L additionally use the same analytic ridge lag decoder on their respective bases (2.4a). D0 without a lag decoder remains as a weaker ablation, and T0 with the same offset as a practical reference. D1-L is trained separately with both fixed frequency permutations; L16-L is the additional coupled Legendre control with the same ridge lag read (ten configurations). The time arm has its own models, manifests and learning curves; its results are not pooled with A-K. Generation details in 4.2b.

**Experiment B – Learned key-value binding (only after A-K and A-T):**

Same semantics, but separate key and value tokens in a causal sequence:

```text
[WRITE] [A] [7] [WRITE] [B] [3] ... [QUERY] [B]
                                             Target: 3
```

The model must bind key and value itself. For this, the key/value features of all memory variants are generated from a vector that has already been locally contextualized (after the local attention of the same block; see 2.4). In B, M0/M0-d also have **no** direct access to the hidden, combined fields from A. Only value positions are enabled for writing. A WRITE event spans exactly three positions; the local radius is sufficient for this binding. All models receive the same raw input, the same type markers and the same loss at the query key.

**Position convention:** A uses event positions, B uses individual token positions. Context lengths, distances, memory requirements and training throughput are given in the respective unit. Events/s is not automatically the same as language tokens/s.

### 2.2 Target architecture and causal reach

```mermaid
flowchart TD
    E[Event or token embedding] --> L[One local attention per block]
    L --> B[Locally contextualized state u]
    B --> W[State Write only at Write position]
    E -. A: direct identical key value features .-> W
    W --> S[Complex diagonal recurrence]
    B --> R[Matched read: key unbinding before projection]
    E -. A: shared key path and public offset .-> R
    S --> P[Phase alignment only in A-T]
    P --> R
    B --> F[Residual and FFN]
    R --> F
    F --> N[Next block or answer head]
```

Pilot: **2 blocks, one causal local attention per block, W = 32 including the current position.** For a purely local model with L layers and window W, the theoretical maximum raw positional radius is:

```text
max_lag = L * (W - 1)
receptive_field = 1 + max_lag

# 2 blocks, W=32: maximum lag=62, reach=63
# v0.1: 6 blocks, W=128: reach=763 (!)
```

The old toy setup (training length 512, reach 763) allowed a purely local information path through all layers and therefore could not cleanly identify H1/H2. In the new pilot, near queries are at lag 1–16/31, mid-range queries at 32–62 and distant queries at lag >62. Main far bin in training: 128–255, supplemented by larger lags up to the respective sequence limit. In B, the lag refers to the relevant value position.

This calculation assumes exactly one causal local attention per block and no other operations that mix across time. No global pooling operation, no cross-sequence normalization and no additional temporal convolution path. T1 and hybrid variants have the same local path; T0 uses global attention.

**Functional leakage check:** Change only the correct distant value in an otherwise identical sequence; the T1 logits at the query must not change in FP32. A change to a nearby input, by contrast, must have a measurable effect after successful near-range training. This intervention criterion applies in addition to the computed reach. A T1 far score above chance level is a warning sign of leakage, not automatically a good model.

### 2.3 Minimal spectral state

Each memory block carries a state S with shape [B, M, C, 2]. The last axis represents a pair of real coordinates; native complex tensors are not required.

```text
S[t,j] = a[j] * R(theta[j]) @ S[t-1,j] + w[t,j]

R(theta) = [[cos(theta), -sin(theta)],
            [sin(theta),  cos(theta)]]
```

For fixed a and theta and a zero initial state, this equals the sum of all Writes, each damped and rotated as a function of time. Rotation changes the lag signature and the interference of older entries, but at equal dimension it provides no additional storage bit.

- M = 16 modes, C = 8 complex channels in the pilot.
- Fixed decay times: geometric grid from 4 to 4096 event/token steps.
- Damping per mode: a[j] = exp(-ln(2) / half_life[j]).
- Fixed rotation periods: geometric grid from 4 to 4096 steps, with theta[j] = 2*pi / period[j].
- Decouple periods from decay times: canonical permutations P1 (314159) and P2 (271828) with the exact arrays from 2.4a. A-K: P1 primary, P2 as before as a robustness repetition. A-T: both as mandatory factors. Store the permutation lists in the run manifest; no assignment chosen after seeing test results.
- State, a, cos/sin and accumulation in **FP32**. At a half-life of 4096, a is about 0.999831; BF16 can round this value to 1. Mixed precision only as a separate, numerically checked ablation.
- Write and read projections with rank 32, **defined and frozen Write formula as in 2.4**. The Write norm is bounded to at most 1 per Write; a norm contraction of the linear part still does not guarantee a practically small total norm when a is close to 1. Log state norms, Write norms and gate saturation.

**D0 vs. D1:** exactly the same number of real coordinates including both components, same decay, same gates, same read/Write projections, same normalization, same parameter initialization per seed. The only difference is theta = 0 instead of the prescribed phases; in A-T the same alignment formula applies, for D0 as the identity. Both use the identical multiplicative bound Write. Same physical state data types and byte budgets. No reduction of D0 to half the channels. A0 shares the same factors/gates/readouts and non-rotating decays as D0, but differs in the *fixed* separable additive Write formula.

As an additional control, D0-I: 2M independently parameterized, or separately fixed-initialized, real decay modes with C real channels each. Same total number of real coordinates, similar fixed distribution of decay times. Match the projection structures as far as possible; report gate degrees of freedom and the parameter difference separately.

### 2.4 Exact bounded Write, readout and reference step

The function bounded_project_write from earlier plan versions is **fully specified** here. It is no longer a free implementation choice. D0/D1 use an explicit component-wise multiplicative binding; A0 is the additive ablation. This definition explicitly changes the meaning of D0/D1 compared with v0.3: they are now the fixed, defined multiplicative vector variants (corresponding to D0×/D1× in the old optional roadmap).

**Shared feature access:**

- Experiment A: k_f = e_key(k), v_f = e_value(v), q_f = e_key(q); the trainable feature tables have the same dimension d_model=256 and the same initialization across all variants. The shared backbone receives the same information in the event embedding. All state variants use these separate features at the Write or query, independently of u; no model receives additional raw fields.
- Experiment B: k_f = u, v_f = u at the value position, followed by different key/value generators; q_f = u at the query position. No hidden access to a complete Write event. The different projections must learn key and value from the causal context. The feature dimension stays the same.
- Non-Write positions produce exactly a zero Write (set k_f/v_f to zero there). In the toy pilot, the state is read out into the residual path only at valid query positions; all other positions receive a memory contribution masked to exactly zero. In A, q_f is the direct key embedding at the query (A-K: key ID, A-T: TIME), otherwise zero; in B, it is the locally contextualized u at the query, otherwise zero. This shared query read mask prevents differing filler/non-query read semantics; it does not anticipate the later general language model.

**Meaning of the parameter D:** D = 2*M*C = 256 real memory coordinates. All Write operations are executed in FP32. Apply a parameter-free RMS normalization to the respective features (epsilon=1e-6) before the projections. For D0/D1/A0, the key and value factors are parameterized separately at low rank:

```python
# U_k1/U_v1: [rank=32, d_model=256]
# U_k2/U_v2: [D=256, rank=32], no biases
a = tanh(U_k2(U_k1(rmsnorm_fixed(k_f))))
b = tanh(U_v2(U_v1(rmsnorm_fixed(v_f))))

# D0 and D1: explicit separable tensor/Hadamard binding
w_mul = (a * b) / sqrt(D)

# A0: exactly the same factors, additive individual representations
w_add = (a + b) / (2 * sqrt(D))

w = write_allowed * chosen_write
w = w.reshape(B, M, C, 2)
```

Both Writes deterministically satisfy ||w||₂ ≤ 1. No additional input-dependent gate, no clipping and no alternative Write function in the main test. Initialization: for all four matrices, independent zero-mean normal distributions with standard deviation 1/sqrt(fan_in); identical matrices for A0/D0/D1 at the same seed. Normalization and scaling stay the same, even if the actually measured Write norms differ. Record the RMS Write amplitude per variant; if it diverges strongly, a predefined later amplitude-matched control is permitted, but not an unnoticed change to the main configuration.

The Write is **additive in the state recurrence**, but multiplicative in the key/value features. A0, by contrast, has no interaction between the factors: it is a separable sum of the two features. With unchanged temporal dynamics and exact factor access, D0−A0 isolates the Write form (including its nonlinearity/scaling). Diagnose different typical amplitudes separately as a possible side effect. D1−D0 isolates rotation. The element-wise binding is no guarantee of lossless retrieval.

**Readout of the vector variants (v0.5: matched binding/Unbinding):**

A gate over 16 modes cannot replace an arbitrary key mask over 256 coordinates. The readout defined in v0.4 projected the bound state to rank 32 before this interaction; a later FFN therefore cannot reliably reconstruct the lost information. The rule now is: first optional phase alignment, then key-dependent element-wise correlation, then mode gating and projection.

The query passes through **the same two key matrices U_k1/U_k2 as the Write**, with no separate query projection and no new binding parameters. The readout is defined identically for A0/D0/D1, including the matched key step for A0. This way, D0−A0 compares the Write form and not an additional query-dependent read.

**Public lag features:** For all nine model families in A-T, `ell = (1, Δ/512, log1p(Δ)/log(513))` is computed in FP32 at a valid query. At all other positions and in A-K/B, ell is exactly zero. A shared bias-free trainable projection W_off: 3→256 is added to the event embedding at the backbone input (the same module and the same initialization per variant). A0/D0/D1/D0-L/D1-L and L16-L additionally use the same three features in the gate; W_gate has input dimension 259 and output 16 for all variants. Report inactive offset weights in A-K/B separately. In A, q_f itself remains the key feature without the offset. Do not pass absolute target positions, target lags or Write IDs from the evaluation metadata to the model.

```python
# q_f: key embedding of the public query (A), or u (B)
a_q = tanh(U_k2(U_k1(rmsnorm_fixed(q_f))))  # [B, D], tied weights
# state is S_t after the update at query position t.
# A-K / B: no target lag known; never oracle alignment.
aligned = state
if task == "A-T" and variant in ("D0-L", "D1-L"):
    # c from the same analytic ridge solution in both variants.
    # Multiply the real pairs by conj(c_j); no additional rotation!
    aligned = complex_scale_fp32(state, ridge_lag_weights(public_lag).conj())
elif task == "A-T" and variant == "D1-T-phase":
    # Optional v0.6 ablation: align phase only.
    aligned = rotate_fp32(state, -public_lag[:, None] * theta[None, :])
matched = aligned * a_q.reshape(B, M, C, 2)
gate_in = concat(rmsnorm_fixed(q_f), ell, dim=-1)
gate = softmax(W_gate(gate_in), dim=-1)  # [B, M]
weighted = gate[..., None, None] * matched
read = W_read_b(W_read_a(flatten(weighted)))
```

W_gate yields 16 mode weights; W_read_a/-b are rank-32 factors. Parameters, initialization, shapes and masks are matched across A0/D0/D1/D0-L/D1-L. For D0-L, c is real; the complex multiplication reduces to signed scaling and commutes with Unbinding. For D1-L, it must come before Unbinding. Per-batch lags are broadcast over the mode/channel axes; no B×B mixing. For D1-U, replace only the gate weights with 1/M; do **not** remove the Unbinding or, in the corresponding time-arm variant, the lag compensation or ridge decoding. All comparisons keep the same 1024-B state; query and phase tensors are temporary, but measure their compute and memory cost anyway.

The term a(q) ⊙ a(k) is a correlation, not an exact inverse for the trainable tanh factors. For an isolated non-rotating Write and q=k, before gate/projection it yields, per coordinate in mode j, the term a_decay[j]^Δ · a(k)^2 ⊙ b(v)/sqrt(D) (a_decay broadcast over the respective mode coordinates). For bipolar test factors ±1, a(k)^2 reduces to 1. For tanh factors, attenuation and crosstalk remain; no division by small key coordinates. This property is checked analytically and with a fixture before training.

**Why the two tasks have different phase predictions:** A Write at position s contributes the term a_j^(t−s) · R((t−s)θ_j) w_s to the query at t in mode j. In A-K, t−s is unknown. Unbinding alone does not remove R, and rotation can distort the aligned value factors per lag. Expectation H2-K: no advantage, or a disadvantage; this is not a proof of impossibility, because learned readouts could find stable codes. In A-T, Δ is public. R(−Δθ_j) exactly aligns the target Write; another Write at s' keeps the relative phase R((t−s'−Δ)θ_j). This allows interference to be separated better across the modes. Damping stays unchanged; in particular, no normalization by a_j^Δ and no time-dependent target value information. Whether the complex basis discriminates better with **the same** ridge decoding as the real basis is the subject of H2-T. Plain phase alignment is not the main decoder: it ignores amplitudes and sidelobes. D1-T-phase (v0.6) and D1-T-noalign are optional, separately trained ablations that further separate phase alignment from the ridge effect. A lead only over the plain D0 is mechanistically informative, because all TIME Writes carry the same key mask; it is not a passed main test.

Reference pseudocode for A0/D0/D1 and the L variants (shapes abbreviated):

```python
x = rmsnorm(h_in)
q_local, k_local, v_local = local_projections(x)
kv = append_once_and_trim(kv_prev, k_local, v_local, window=W)

# Including the current position, strictly causal.
u = h_in + local_attention(q_local, kv)

# In A from identical separate raw features,
# in B from locally contextualized u.
k_f, v_f, q_f = shared_feature_interface(stage, raw_fields, u)
a_feat = tanh(U_k2(U_k1(rmsnorm_fixed(k_f))))
b_feat = tanh(U_v2(U_v1(rmsnorm_fixed(v_f))))
w = ((a_feat + b_feat) / (2 * sqrt(D)) if variant == "A0"
     else (a_feat * b_feat) / sqrt(D))
write = write_allowed * reshape(w, B, M, C, 2)

# theta=0 for A0/D0/D0-L; fixed permuted phases for D1/D1-L and decoder ablations.
# Time update also on query/filler, but write=0 there.
state = rotate_decay_fp32(state_prev, a_decay, theta) + write

memory = query_allowed * spectral_read(q_f, state, ell, task, public_lag)
z = u + memory  # W_read_b projects to d_model; no further mixing operation
z = z + ffn(rmsnorm(z))
return z, state, kv
```

T1 ends without the memory branch, with the same local and FFN path. T0 changes only the window to global causal attention. In Experiment B, u at the value token can see the immediately preceding key; both generate their key/value factors from it. In A, no binding parser learned from u is required.

Training/prefill: u, or the raw features for this step, are independent of the block's own state after the read. With fixed decays and phases, the recurrence stays affine and can be executed as an associative scan:

```python
def compose(later, earlier):
    A2, b2 = later
    A1, b1 = earlier
    return A2 @ A1, A2 @ b1 + b2
```

A is block-diagonal, made of scaled 2×2 rotations; for A0/D0, the rotation is the identity. Do not materialize a dense A matrix. Start with a sequential FP32 reference, then a chunked scan. The naive Python loop is only a correctness reference.

**Limit of the approach:** Additive Writes alone do not guarantee key-value binding. With a separable Write and equal temporal weighting, (A→7, B→3) and (A→3, B→7) produce mathematically the same summed Write. Time-dependent weighting can preserve differences; therefore a general impossibility is not proven, even for A0. A0 controls for the absence of explicit binding. Element-wise multiplication in D0/D1 offers a direct interaction structure, but not a guaranteed collision-free dictionary. Under floor effects, first evaluate the capacity curve, Write amplitudes and matrix controls, instead of rejecting H2.

Neither an additive Write nor the defined multiplicative Write automatically supports key-selective erasure. Overwrite is a separate diagnostic, not an assumed capability.
### 2.4a D0-L and D1-L – the same analytical ridge lag decoder on a real and a complex basis

**D0-L** has the θ=0 recurrence of D0, **D1-L** the complex recurrence of D1. Identical 16 modes, 8 channel pairs, a_j, projections, parameters, gates, key Unbinding, Write dynamics, FP32 state and 1024 B/block. In both models the read receives the same public lags. No data about target position IDs, Write positions or values. The main difference is θ; in both cases the lag decoder follows **the same** mathematical construction and normalization.

For the fixed grid d=0,…,511, written with complex pairs:

```text
b_j(d) = a_j^d exp(i θ_j d),     j=1,…,16
B      = [b(0),...,b(511)]       # [16,512], complex128
G      = B @ Bᴴ
λ      = 1e-3 * real(trace(G)) / 16
c(Δ)   = solve(G + λ I, b(Δ))
c_norm = c / sqrt(mean(abs(c)^2))
h_Δ(d) = c_normᴴ b(d) / 16
```

c is the ridge solution of min_c ||Bᴴ c − e_Δ||₂² + λ ||c||₂², equivalent to minimizing the complex filter response against a real single tap (conjugate of the objective). θ=0 yields exactly the real v0.6 decoder D0-L (up to rounding; c is real). The quantity λ depends only on the known basis; since |exp(iθd)|=1, trace(G) is identical for both bases and all permutations. RMS normalization bounds |c_norm,j|≤4 and matches the mean squared multiplier strength, not the actual signal amplitude or SNR. No subsequent division by a_j^Δ and no frequency-dependent special regularization in the main test. A separate joint decay normalization/whitening ablation for **both** bases can be preregistered later; it is not added to this pilot.

```python
# Basis from known decays and phases, no data. Complex128, setup on CPU.
# a_fp64/theta_fp64: from the fixed grid (state update FP32).
d = arange(512, dtype=float64)
B = (a_fp64[:, None] ** d[None, :]) * exp(1j * theta_fp64[:, None] * d[None, :])
G = B @ B.mH
lam = 1e-3 * trace(G).real / 16
chol = cholesky(G + lam * eye(16, dtype=complex128))
# Query: public_lag is in the input; no indexed target value or state metadata.
# Computed at the requested lag, also for offsets outside the trained set.
b = (a_fp64[None, :] ** public_lag[:, None]) * exp(1j * theta_fp64[None, :] * public_lag[:, None])
c = cholesky_solve(b.T, chol).T # [batch,16]; T = transpose, NOT conjugation here
c = c / sqrt(mean(abs(c)**2, dim=-1, keepdim=True)).clamp_min(1e-12)
# FP32 read: transform both components for each mode pair.
c_re, c_im = c.real.float(), c.imag.float()
x, y = state[..., 0], state[..., 1]  # [batch,16,8]
aligned = stack((c_re[..., None]*x + c_im[..., None]*y,
                 c_re[..., None]*y - c_im[..., None]*x), dim=-1)
matched = aligned * a_q.reshape(BATCH, M, C, 2)  # Unbinding only now
```

Unlike D1-T-phase, the complex weighting is not just a rotation: both phase and magnitude come from the ridge inversion. Do not apply an additional R(−Δθ), since c already encodes the desired phase. After that, both models use the same W_gate, the same rank-32 read and the same masks. Uniform gates are only an analytical fixture or a separate ablation, not the main training configuration. A symmetric Cholesky solve is generalized to a Hermitian matrix; native complex128 is allowed for setup/reference, and the GPU implementation may realize it with real blocks but must reproduce the same solution. Constants (at most 4096 B for a 16×16 complex128 factor, D0-L included via shared complex code; shareable between blocks/sequences when decays/phases are identical), temporary query weights and setup/latency are counted separately. No additional dynamic sequence state. For performance tests, a deterministic table of FP32 coefficients precomputed on the **entire 0–511 grid** may be used, but only if both variants use the same table strategy and all static bytes (512×16×2×4=65536 B per unique basis) are reported. No cache specific to the test offsets, no answer data. Reference solve mandatory; no λ choice changed after the fact.

**Fixed frequency permutations, no winner picking.** Half-life grid H=geomspace(4,4096,16), period grid P=geomspace(4,4096,16), both ascending including endpoints. Assign P[perm] to the modes numbered in H order. Exact rule: numpy.random.default_rng(seed).permutation(16), PCG64; the following arrays are canonical (0-based, not inverse). This keeps the A-K permutation already stated in advance unchanged and makes it concrete; A-T targets both as separate fixed factors.

| ID | Seed | canonical permutation |
|---|---:|---|
| P1 | 314159 | [10,15,9,12,3,4,14,2,6,13,5,8,11,1,0,7] |
| P2 | 271828 | [5,8,10,1,15,4,3,12,13,6,0,2,9,11,7,14] |

D1-L-P1 and D1-L-P2 are mandatory standalone training configurations in A-T, already in the seed-11 screening, each with the same data, seed initialization and final budgets; D0-L is trained once per training seed and paired in both contrasts. P1 and P2 are crossed with all confirmation seeds. This is not an additional random repetition of the same architecture: assigning a θ to a long-lived mode changes the lag basis. No assignment changed after the test result. In particular, no selection of the better filter as the sole main test. A diagnostically optimized period/decay assignment would later be a separate, pre-specified third architecture variant with its own budget.

**Preregistered filter diagnostics and numerical prediction before training.** For all seven far offsets and the near offsets of each filter (D0-L, D1-T-phase-P1/P2, D1-L-P1/P2), compute and archive: h_Δ(d) for d=0…511 with identical scalar complex Writes in all modes and a uniform gate, h_Δ(Δ), cond(G), cond(G+λI), Re(h(Δ±1))/Re(h(Δ)), complex neighbor magnitudes |h(Δ±1)|/|h(Δ)|, peak lag, largest sidelobe magnitude max_{d≠Δ}|h(d)|/|h(Δ)|, the corresponding value for |Re h|, each also restricted to admissible Writes d≥1, magnitude at d=0, most recent lags 1…31, RMS of the sidelobes and width of the main peak. d=0 serves as a mathematical diagnostic and cannot occur in the actual A-T (the query does not write); for t<511 only lags 1…t are reachable. The condition number of the nearly singular unregularized real Gram matrix depends on rounding and LAPACK; comparing the regularized basis is more stable.

**Reproducible NumPy FP64 algebra check, 2026-12-16 (no training/test cases, no model measurement):** Exactly the grid above, both canonical permutations, the λ formula, RMS norm and h divided by 16. The table gives min–max over the seven far offsets 128,144,160,176,192,208,224 and, for neighbors, both sides. Phase-only c_j=exp(iθ_j Δ) as the v0.6 baseline. D0-L is real; for complex filters Im(h) can also enter the two real state coordinates, so the magnitude is the relevant conservative diagnostic, while Re(h) complements it with the projection reported by the reviewer.

| Filter | Re neighbor / target | Magnitude neighbor / target | max. magnitude sidelobe / target, 0…511 | max. magnitude sidelobe / target, 1…511 | target gain | RMS sidelobes (d≥1) / target |
|---|---:|---:|---:|---:|---:|---:|
| D0-L | 0.997–1.003 | 0.997–1.003 | 1.010–1.031 | 1.010–1.031 | 0.023–0.028 | 0.505–0.604 |
| D1-T-phase P1 | 0.779–0.805 | 0.844–0.862 | 0.889–1.325 | 0.851–1.325 | 0.400–0.474 | 0.333–0.414 |
| D1-T-phase P2 | 0.866–0.870 | 0.891–0.896 | 0.978–1.209 | 0.896–1.209 | 0.400–0.474 | 0.402–0.452 |
| D1-L P1 | 0.837–0.858 | 0.877–0.898 | 0.877–0.898 | 0.877–0.898 | 0.103–0.144 | 0.273–0.314 |
| D1-L P2 | 0.840–0.857 | 0.874–0.887 | 0.879–0.896 | 0.879–0.896 | 0.056–0.123 | 0.296–0.347 |

D0-L: regular condition number ~1.51×10⁴; the peak lag for Δ=176 lies at d=160. D1-L: after regularization cond≈3.07×10³ (P1) and 4.85×10³ (P2). d=0 for plain phase P1/P2 has a magnitude ratio of up to ~1.14; with ridge it drops to at most ~0.37 and ~0.35 respectively. In this computation the real-part sidelobes of the v0.6 filters are roughly 0.81–1.01 for P1 and 0.87–0.96 for P2; the different definition (real part vs. magnitude, max over admissible lags vs. all d) explains why these are not always exactly the reviewer's numbers. All rounded values serve only as a numerical basis diagnostic; the old v0.6 algebra check used an unaveraged filter response, in v0.7 the gain values are divided by 16.

**Primary algebraic prediction for N=2/4: cross-candidate interference.** The equal-ranked candidates forced at these loads lie in the same query set, not at Δ±1. For split Q and each ordered pair Δ,d∈Q, d≠Δ, define

```text
R(Δ,d) = abs(h_Δ(d)) / abs(h_Δ(Δ))
CC_med(Q) = median_{Δ∈Q,d∈Q,d≠Δ} R(Δ,d)
CC_max(Q) = max_{Δ∈Q,d∈Q,d≠Δ} R(Δ,d)
```

h_Δ is the uniform scalar reference response from 2.4a or 2.4b. Seen Q={128,160,192,224} comprises 12 ordered pairs, Hold-out Q={144,176,208} six. Weight all pairs equally in advance (with symmetric candidate selection, the marginal distribution of the other candidates is equal). Store the complete unrounded Δ×d matrix, median/maximum and optionally RMS per target; near split separately. For N=2/4 the primary filter diagnostic is CC_med/CC_max; Δ±1 and the remaining lags remain relevant secondary diagnostics for random distractor Writes from N=4 on. For m=3, additionally report the expected summed power of the two competing responses of the uniform model, without claiming accuracy from it.

**Reproducible pre-check in NumPy/SciPy FP64, 2026-12-17:** identical grids, permutations and ridge rule as v0.7; the additional Legendre basis from 2.4b. Rounded to three significant digits. Gain = |h_Δ(Δ)|, min–max over all seven far offsets; for L16-L note the input norm convention from 2.4b.

| Filter | Seen CC_med | Seen CC_max | Hold-out CC_med | Hold-out CC_max | target gain |
|---|---:|---:|---:|---:|---:|
| D0-L, non-rotating exponential basis | 0.879 | 1.001 | 0.897 | 0.997 | 0.023–0.028 |
| D1-L P1 | 0.321 | 0.459 | 0.417 | 0.460 | 0.103–0.144 |
| D1-L P2 | 0.444 | 0.606 | 0.505 | 0.578 | 0.056–0.123 |
| D1-T-phase P1 (diagnostic only) | 0.421 | 0.569 | 0.512 | 0.567 | 0.400–0.474 |
| D1-T-phase P2 (diagnostic only) | 0.580 | 0.687 | 0.614 | 0.685 | 0.400–0.474 |
| **L16-L, Legendre/LMU** | **0.151** | **0.266** | **0.156** | **0.208** | 0.033–0.052 |

The algebraic prior expectation is thus: D1-L better than D0-L on the admissible time candidates (not a surprise), P1 better than P2 in CC_med, and L16-L better than both in CC_med/CC_max on exactly these registered offset grids spaced in steps of 32 — despite low absolute gains. This ranking is **spacing-dependent**, see 2.4c; it is not a general resolution superiority and is not even monotonic for all larger spacings. At the low loads D0-L is likely to be close to the candidate guesser from 4.2b, **if** the trainable channels/gates do not compensate for the strong superposition and candidate values are reconstructable in principle. These 50.20 % (N=2) and 33.59 % (N=4) are explicitly not a mathematical upper bound of the model. The candidate responses are not equal to 1 in all pairs; the model can also learn other properties. D0-L−D0 tests whether the ridge rule helps in practice, hurts, or is replaced by learned components. P2's ridge cross-candidate selection is worse than the plain-phase P1 selection; still, do not select a permutation or decoder variant after the fact. The gain diagnostic prevents misreading a ridge floor effect as a general basis failure. No training data, no model accuracy: only known basis functions were evaluated for this.

**Gain and interference measurement on the trained model (mandatory, separated by seed, permutation, split, N and Δ):** Per block and valid query, up to a pre-fixed sample of 1024 paired eval sequences per primary test cell (all, if fewer exist), log: norm distribution of the Writes (including target and candidates), state norm immediately before the read, RMS and max weights, gate distribution/entropy, norm after lag read, Unbinding and rank-32 projection, local residual norm and the memory/residual ratio. In a separate offline FP32/FP64 diagnostic, reconstruct each contribution to the linear recurrence at the query time from the Writes actually executed and logged during the forward pass (for L16-L via A_d^lag; for D0/D1 via decay/rotation). Compute with the **frozen actual query factors/gates** through the linear part of the respective readout; keep the target contribution z*, the sum of the other admissible candidates z_C and the remaining distractors z_R separate. Store norms, target gain ||z*||/(||w*||+eps), ratio ||z_C||/(||z*||+eps), ||z_R||/(||z*||+eps), individual candidate/target ratios, combined interference and angle/correlation of the contributions before/after the projection; epsilon=1e-8, flag a practically zero target separately. For each block use the real Writes/features; do not claim that later block inputs would have stayed unchanged had an earlier Write been intervened on. The algebraic decomposition here is a diagnostic of one fixed forward pass, not a causal attribution of the whole network. The query oracle and logged target IDs may be used only by the offline evaluation script, never by the forward pass or training. If the gain is poor despite good relative cross-candidate values, first check target/Write/state and residual norms and the single-Write reconstruction instead of concluding "decoder fails". If interference ratios are high despite a good analytical filter, check the learned channel factors/gates. No decoder normalization changed after the test result.

**Prediction before training:** Plain phase has better near-lag discrimination than D0-L, but because of decay and alias sidelobes it selects weakly for older target Writes (some more recent Writes can be stronger than the target contribution). Ridge suppresses the strongest distant sidelobes, but in both permutations the neighbor responses stay large (~0.87–0.90 of the target magnitude) and the target gain drops, especially for P2. Hence neither perfect temporal selection nor an assumed practical advantage at N=16. At N=2/4 the complex basis is expected to separate the forced candidates better than D0-L; the stronger real Legendre control makes a serious competition test possible, H2-T remains a restricted replication/integration hypothesis; N=8/16/32… is a secondary capacity/floor-effect test. Before training, separately log the expected trends for N, lag and proximity of more recent distractors in advance; after training, run the same diagnostics with the observed Write norms, key factors, gates and target/interference signal. The scalar filter is a purely idealized diagnostic (same channels/Writes across modes): different learned channel factors and mode gates can improve or worsen the composite response. Neither the ridge filters nor these numbers guarantee recall or demonstrate model accuracy. Even after ridge, the second permutation has a different gain and crosstalk; the modal assignment is an explicit experimental parameter.

**Fairness of the findings:** D1-L−D0-L is the main comparison of the same decoding rule on a different basis, not plain phase vs. ridge. D0-L−D0 is secondary. If needed later, D1-L−D1-T-phase or −D1-T-noalign at equal θ, budget and features; this isolates the decoder. The new L16-L control is mandatory already in the screening, not only before a novelty claim. Before any further claims of advantage, T0 and the further byte-matched LegT/FouT/S4 comparisons from 1.2 apply.

### 2.4b L16-L – mandatory Legendre/LMU control in A-T (1024 B/block)

L16-L uses a real coupled Legendre Delay Network (LDN, the linear memory component of the LMU [15], equations 1–4), order 16, time window T=512 event steps, ZOH-discretized with step size 1. No additional ring buffer, no stored old Writes, no oracle in the forward pass. The orthogonally scaled Legendre basis serves as a control for the ill-conditioned, purely exponential D0 basis. Do not claim that the actually discretized, finite LMU basis is exactly orthogonal or separates every lag. What is measured is the **actual impulse response** of the recurrence; L16-L is a specific LMU-inspired hybrid baseline, not a full reproduction of an original LMU network architecture.

With i,j=0,…,15, r_i=sqrt(2i+1), in orthonormally scaled coordinates (diagonal similarity transform of the LMU formula [15]; d/dt of the memory over window T):

```python
# Setup in NumPy/SciPy float64, once per basis:
i = np.arange(16)
r = np.sqrt(2*i+1)
diff = i[:,None] - i[None,:]
sign = np.where(diff < 0, 1.0, (-1.0)**diff)
A_c = -r[:,None] * r[None,:] * sign / 512
b_c = r * (-1.0)**i / 512
aug = np.zeros((17,17))
aug[:16,:16], aug[:16,16] = A_c, b_c
exp_aug = scipy.linalg.expm(aug) # ZOH, dt=1
A_d = exp_aug[:16,:16]
b_d = exp_aug[:16,16]
# Fixed input normalization; the input impulse has Frobenius norm <=1.
b_d = b_d / np.linalg.norm(b_d)
B_L = np.empty((16,512))
B_L[:,0] = b_d
for d in range(1,512):
    B_L[:,d] = A_d @ B_L[:,d-1]
# Same ridge procedure and RMS normalization as 2.4a,
# with B_L instead of the exponential basis:
G_L = B_L @ B_L.T
lambda_L = 1e-3 * np.trace(G_L) / 16
chol_L = np.linalg.cholesky(G_L + lambda_L*np.eye(16))
# Query: c(Delta) = solve(G_L+lambda_L*I, B_L[:,Delta]), then RMS=1.
# With table precomputation: same 512 grid / same FP32 strategy
# as D0-L/D1-L, log all static bytes.
```

The impulse grid is computed once without training/test data. The known full lag grid 0–511 is thus defined as in D0-L/D1-L; no decoder table trained on Seen offsets. The rule λ=0.001·trace(G)/16 is identical, but the absolute λ values differ because of the different basis scaling. L16-L setup and solve in FP64, state update and read in FP32; with exact ZOH discretization and the normalization of the basis defined above, the pre-check gave spectral radius(A_d)≈0.9874, cond(G_L)≈114.7 and cond(G_L+λI)≈105.1. This is considerably better conditioned than D0-L and also than both D1-L bases. Numerical reference, not a performance benchmark. Additionally check the actually unrolled FP32 recurrence for stability and impulse response parity.

**State and payload (byte-matched, not unverified parameter-matched):** S_L has [batch,16 basis coefficients,16 real payload channels], i.e. 16×16×4=1024 dynamic bytes per block. For the standard LDN the same 16-dimensional payload is written to all basis coefficients, not independently per basis mode; otherwise the impulse basis computed above would not be the LMU read. Shared direct key/value/query feature access, the same tanh binding type, rank-32 factors U_k1/U_v1 as before, but U_k2/U_v2 with output_dim=16 instead of 256. L16-L thus has fewer trainable parameters in the Write/key path (difference at rank 32: 2×32×(256−16)=15,360 per block, assuming bias-free factors). The read stays 256→32→d_model, W_gate with 259→16 as in D0-L/D1-L, all other local backbone/FFN/head parameters matched. Report the parameter count and the natural training/FLOP differences openly; L16-L is to be tested as practically competitive under the same dynamic memory budget, not as an isolated basis change within the same network. A suitable parameter-matched additional control is only allowed in a preregistered follow-up run, not as an after-the-fact upgrade of a winner.

```python
# Write input / key and value factors as in 2.4, but dimension 16.
a = tanh(U_k2_16(U_k1(rmsnorm_fixed(k_f))))
b = tanh(U_v2_16(U_v1(rmsnorm_fixed(v_f))))
u = write_allowed[:,None] * (a*b)/sqrt(16) # ||u|| <= 1
# One update per valid event, including QUERY/FILLER decay. No write there.
state = A_d_fp32 @ state_prev + b_d_fp32[None,:,None]*u[:,None,:]
# A_d broadcasts over batch, state shape [batch,16,16].
# Skip on padding, reset independent sequences to zero.
c = ridge_lag_weights(B_L, public_lag)  # real, RMS=1, same rule as 2.4a
a_q = tanh(U_k2_16(U_k1(rmsnorm_fixed(q_f))))
aligned = state * c.float()[...,None]
matched = aligned * a_q[:,None,:]
gate = softmax(W_gate(concat(rmsnorm_fixed(q_f), ell, dim=-1)), dim=-1)
read = W_read_b(W_read_a(flatten(gate[...,None]*matched)))
# Query-only Read-Mask, shared residual and FFN path.
```

The actual scalar reference read with a uniform gate and an identical unit input u is h_Δ(d) = c_norm(Δ)^T B_L[:,d]/16. As in the 2.4a diagnostic, all filters use the same RMS normalization of the read weights; because of different payload and input-basis scaling, gains are **not** directly comparable as end-to-end amplitudes. The fixed normalization of b_d serves the matched Write norm bound ||b_du^T||_F≤1, not an after-the-fact SNR optimization. The shared-input construction has 16 instead of 256 independent Write coordinates and coupled state mixing; a denser recurrence costs 16×16×16 multiplies/block per valid step instead of a diagonal update. Fixed Ad/bd (FP32 about 1088 B), the ridge factor, any full offset table and temporary tensors belong to the model memory, not to the persistent context; measure latency, preflight and FLOPs separately. No silent dropping of L16-L when D1-L accuracy is positive.

**Mathematical limit of the comparison:** A real LDN can have complex conjugate eigenvalues; D1 is implemented as real 2×2 blocks anyway. The control question is not whether complex numbers are superior to real numbers, but how well a diagonally rotating exponential basis works as a time memory compared with a non-rotating exponential basis and an established real coupled state, under a common reconstruction principle and state budget. The cross-candidate values from 2.4a favor L16-L in the scalar basis diagnostic; this is no guaranteed model accuracy and no automatic verdict of superiority.

### 2.4c Preregistered spacing curve and resolution prior (v0.9, interpretation v0.10)

The previous candidate spacing of 32 lies roughly at the temporal resolution T/order=512/16=32 of the Legendre control. This is a heuristic size scale, not a mathematically sharp cutoff frequency for the discretized LDN. The recurrence from 2.4b, actually used instead of an ideal Legendre polynomial, has a broad main lobe; for Δ=176 its maximum magnitude response lies at lag 175. D1-L has narrower central lobes but non-monotonic alias sidelobes. H-T-Leg must therefore be interpreted as spacing-dependent.

**Fixed FP64 check (2026-12-17, reproduced independently in NumPy/SciPy, no model measurement):** Use the same B matrices, P1/P2, λ, RMS norm and h as 2.4a/2.4b. Spacings s∈{4,8,16,24,32,48,64}; target lags Δ∈{128,129,…,224} (all 97 integers, not only seven query offsets). From all 194 ordered pairs (Δ,Δ±s) per s (both sides weighted equally), compute the median of the magnitude ratio |h_Δ(Δ±s)|/|h_Δ(Δ)|. No learned gates or Write norm changes. Additionally archive for s=1…64 (not only the selected table points), per Δ, side and filter; median, maximum, quantiles and target gain. The 32 column uses a different aggregation than the CC_med of the actual Seen/Hold-out sets from 2.4a; therefore e.g. 0.172 and 0.151 for L16-L are not a contradiction.

| Filter | s=4 | s=8 | s=16 | s=24 | s=32 | s=48 | s=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| D0-L | 0.999 | 0.998 | 0.991 | 0.979 | 0.961 | 0.887 | 0.801 |
| L16-L | 0.981 | 0.928 | 0.735 | 0.460 | **0.172** | 0.188 | 0.153 |
| D1-L P1 | 0.690 | 0.782 | 0.416 | 0.298 | 0.436 | **0.173** | 0.238 |
| D1-L P2 | 0.765 | 0.785 | 0.593 | 0.532 | 0.517 | 0.311 | 0.370 |

Smaller values = lower relative response to a single, equally strong Write at a different time. At 4/8/16 both rotating bases separate better; at 24 only P1 does (P2 at 0.532 lies above L16-L at 0.460). At 32/64 L16-L leads over both; at 48 P1 is narrowly ahead again. P1 and P2 are separate factor levels, not a monotonic ranking or a universal crossover limit. Target gain, SNR, learned channel factors and multiple competing contributions remain to be measured. The nominal resolution of 32 steps explains the grid dependence but does not replace the impulse computation.

Reproduction core after constructing the four B matrices in 2.4a/2.4b (FP64/complex128):

```python
targets = np.arange(128, 225)
for basis_name, B in bases.items():
    G = B @ B.conj().T
    lam = 1e-3 * np.trace(G).real / 16
    C = np.linalg.solve(G + lam*np.eye(16), B)  # each column c(Delta)
    C /= np.sqrt(np.mean(np.abs(C)**2, axis=0, keepdims=True))
    h = C.conj().T @ B / 16
    for s in range(1, 65):
        gain = np.abs(h[targets, targets])
        ratios = np.concatenate([
            np.abs(h[targets, targets-s]) / gain,
            np.abs(h[targets, targets+s]) / gain])
        save(basis_name, s, ratios, gain)  # all pairs, with Delta and side
```

**Preregistered empirical consequence:** The existing main test AT2 stays unchanged (primarily D1-L vs. D0-L, not Legendre). H-T-Leg additionally tests the spacing dependence on frozen checkpoints (AT-Spacing in 4.2b) and the nearest random Write from N=4 on. Descriptively, a relatively stronger D1-L selection against L16-L is expected for closely spaced candidates; this is not a guaranteed accuracy ranking, especially at low gain. AT-Spacing is a resolution test, not an additional interpolation test: because of the continuous offset features, the formal disjointness of the exact query lags does not imply a relevant separation of feature distributions (see 4.2b). For AT-Spacing, additionally evaluate the exact candidate pairs of the new manifest algebraically (not only the aggregated medians above). No selection of new frequency grids, decoders, checkpoints, spacings or prediction directions based on the later test accuracy.

**Exact prediction for AT-Spacing (anchor 177, both sides and both query directions, four ordered pairs per s weighted equally, median / maximum):**

| Filter | s=8 | s=16 | s=32 |
|---|---:|---:|---:|
| D0-L | 0.997 / 1.009 | 0.988 / 1.013 | 0.955 / 0.997 |
| L16-L | 0.925 / 0.947 | 0.725 / 0.756 | 0.180 / 0.214 |
| D1-L P1 | 0.781 / 0.787 | 0.420 / 0.428 | 0.427 / 0.460 |
| D1-L P2 | 0.786 / 0.805 | 0.602 / 0.640 | 0.508 / 0.581 |

Computed from the same FP64 filter matrices. The ranking at close/very wide spacing thus also reproduces for the concrete new query pairs. Empirically, additionally measure the selection between the two values and the norms; the absolute accuracy does not follow from these numbers.

### 2.5 Matrix state M0 and M0-d as mandatory binding and decay controls

M0 and M0-d use the same backbone, local attention, feature interface (section 2.4), Write masks and query loss as A0/D0/D1. In each block, a real matrix of shape [B,16,16] is stored instead of the spectral vector.

```text
A0/D0/D1/D0-L/D1-L: 16 * 8 * 2 = 256 real FP32 values = 1024 bytes/block
M0/M0-d/L16-L:      16 * 16    = 256 real FP32 values = 1024 bytes/block
```

State row j of the matrix corresponds to a group of 16 real coordinates of vector mode j. M0-d can thus use the same decay factor a[j] for all 16 coordinates of this group.

```python
# Same feature access k_f/v_f/q_f as for A0/D0/D1
k = l2_normalize(W_key(rmsnorm_fixed(k_f)), eps=1e-6)  # [B,16]
v = tanh(W_value(rmsnorm_fixed(v_f)))/sqrt(16)        # [B,16]
q = l2_normalize(W_key(rmsnorm_fixed(q_f)), eps=1e-6)  # [B,16]

write = write_allowed[..., None, None] * (k[..., :, None] * v[..., None, :])

# M0:    a_row = ones(16), no forgetting
# M0-d:  a_row = exactly the same a[16] as for A0/D0/D1,
#        order mapped onto the 16 matrix rows
S = a_row[..., :, None] * S_prev + write

r = (q[..., None, :] @ S).squeeze(-2)  # [B,16]
z = u + query_allowed * W_out(r)  # same read mask, output to d_model
z = z + ffn(rmsnorm(z))
```

State update, decay coefficients, inner products and accumulation in FP32. W_key, W_value and W_out without biases; W_key is shared for key and query. Projections are initialized analogously from a zero-mean normal distribution with std=1/sqrt(fan_in). The key norm is ≤1 and the value has norm ≤1; the Frobenius norm of the Write is therefore ≤1, matching the norm bound of the vector Writes. No additional normalization state. In A-T, q and W_out stay as defined above; as in all models, the publicly known lag enters the backbone/FFN via W_off. M0/M0-d contain no phase decoding; with TIME they deliver time-independent or damped sums, so in A-T they are not strong reference ceilings. The decisive time comparison is D1−D0 (both with the same gate offset access); a stronger, explicitly offset-controlled matrix control would be a separately registered follow-up experiment. At the same seed, **M0 and M0-d are initialized exactly identically** and differ only in a_row. On query/filler the Write is zero; damping in M0-d happens at every valid position, exactly as in A0/D0/D1. On padding no time update, and on sequence reset state=0.

**Control logic:**

- M0 is an undamped outer-product memory; M0-d is the mandatory damped control with the same decay per 16-coordinate group as in the vector state. Both already run in the first screening. M0-d−M0 isolates the effect of damping within the matrix architecture.
- **M0 in A-T is structurally capped at N=2 (v0.11, swap test without training):** All A-T Writes carry the same TIME key, and M0 has no decay. With two far Writes the M0 state is therefore the same sum of two outer products, whichever order the two values were written in. If the two different values are swapped between the two Writes, with Δ fixed and the local context unchanged, the oracle flips but the M0 logits must stay identical in eval. At most one answer of each swapped pair is therefore correct; with iid values the population ceiling of this M0 cell is 1/2+1/512 = 50.1953125% (ties included). M0-d can break the symmetry through decay. Keep the swap test separate from the Δ intervention. G1 fixture (FP32 recurrence, seen offsets only): t=384, Δ=128, TIME Writes at 224 and 256, k=q=e₉ (zero-based row 9, H=256), projected values +0.125·e₀ and −0.125·e₀; update through the query. M0 reads 0 in either order. M0-d with FP32 a=0.9972960352897644 reads −0.007335919, and +0.007335919 after the swap. Check before W_out, with opposite distinct value labels.
- M0-d vs. D0/D1 is the relevant comparison for state structure at comparable decay. It still changes Write and readout structure at the same time and therefore does not isolate just a write operation. D0−A0 is the stronger ablation for the explicit binding Write.
- No additional key/value fields, persistent extra slots, normalizers, target values or idealized dictionary memories in M0/M0-d. If a normalized linear-attention control is added, count the normalizer in the state budget (e.g. 16×15 + 16 = 256 FP32 coordinates).
- State data type, bytes, total number of coordinates, local KV memory, data and parameter access are matched; matrix readout and vector gate still have different degrees of freedom. Log active parameters/FLOPs, actual Write RMS, hardware memory and runtime separately.

**Crosstalk – M0 is not a 16-pair recall upper bound.**

For an undamped outer-product memory and independently, randomly distributed normalized keys in d=16 dimensions, the expected square of a foreign key dot product is 1/d. For comparably large, independent value vectors, a simplified approximation gives:

```text
r(q=k_j) = v_j + sum_{i!=j} <k_j,k_i> * v_i
RMS(cross-talk) / signal ≈ sqrt((N-1)/16)
N=4: 0.43; N=8: 0.66; N=16: 0.97; N=32: 1.39
```

The assumptions do not necessarily hold for learned keys/values. Damping and position additionally change signal and noise. The calculation is not an accuracy forecast, but it explains why M0 can already develop substantial interference at 16 pairs. A better M0 does not mean "binding solved"; a poor M0 does not refute the binding hypothesis. Global attention T0 and the exact dictionary oracle keep the role of feasibility/data controls.

In addition to the capacity curve, record:

- Key Gram matrix on fixed independent examples: mean/RMS absolute off-diagonal value, rank/spectrum diagnostics; key, value and state norms.
- For M0/M0-d in the offline test, reconstruct the known, pre-stored target signal and the sum of foreign contributions in the readout; RMS crosstalk/signal ratio per pair count and lag. For M0-d, propagate the matrix Write contribution up to the query according to the row decays actually applied. This offline measurement never feeds information back into the model.
- Run an analytical sanity test with orthogonal basis keys (N≤16, a=1) and independent values: correct assignments must come back exactly before the trained LM head. Then check random non-orthogonal keys against the computed crosstalk approximation. Draw no conclusion from this about learned queries or language model quality.

M1 (matrix with spectral dynamics) is a later ablation: a controlled M0-d state against the same state with paired rotations. Rotation across key/value axes can impair retrievability in a lag-dependent way; an advantage is not assumed. No M1 training in the initial pilot.

### 2.6 Multiple latent iterations are deferred

The v0.1 design wrote once per token and block and read multiple times within that block. However, a different K value in an early block can change the input u and thus the Write of a subsequent block. The single-write guarantee holds only **per block and time step**, not as an invariance of all Writes with respect to K across the whole stack.

Later H3 architectures must either repeat a clearly delimited compute kernel on a frozen memory snapshot, or model and test this dependency explicitly. K>1, halting and latent iterations are not implemented in the pilot.

---
