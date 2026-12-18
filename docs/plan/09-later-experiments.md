## 9. Later experiments and research directions (not approved)

The following roadmap preserves the further architecture ideas, but it is **not a current coding or training assignment**. Approval only after G2 has been passed or clearly evaluated, and after a new budget decision.

### G2-Joint – Joint content and time addressing (after G2, new experiment decision)

A-K and A-T answer different questions on separate checkpoints and do not prove a joint flexible memory. In a later stage, the same state should store several values per key over time and retrieve the right values via the key *and* the time context. An exact global lag query already identifies the value when there is at most one write per position; an additional key field would then be redundant. Hence a genuinely two-dimensional task: two or more keys are written, with independently drawn values, in each of two or more publicly defined time windows. Exactly one write per (key, time window); order/position within the window is randomized. The query contains the key and the time window (public lag interval boundaries), not the exact write position. Several candidates share the key or the window; neither the key alone nor the time alone is sufficient.

Possible analytical starting point: ridge read for a target range D from the same basis with b_D=sum_{d∈D}b(d) (or a mean fixed in advance; afterwards the same RMS normalization), then, as before, tied-key Unbinding before the rank-32 read. Compare against key-only / time-only, query interventions with the same history for both fields, T0 with identical public features, and state-byte-matched VSA, matrix/PAM/SAM, Legendre and suitable Echo/SSM controls. All dynamic bytes count (including additional time- or key-dependent states); fix new target ranges/spacing and independent cases in advance. H-Joint must first be preregistered and budgeted; it is not an approved coding/training assignment. Only with genuinely joint selection does a multi-hop / latent-iteration test (G4) follow. This combination remains a research question and is not claimed as new: temporally structured bindings have also been studied in VSA/HDC.

### G2-Clifford – Geometric algebra in the latent state

**Plan v0.12 – possible addition, not approved, new decision after G2.** This applies to C0–C5, including every proposed test, threshold and budget below. The G0–G2 pilot keeps its 17 configurations, data, thresholds, statistical family and manifests, including the frozen v0.10 namespaces. Chapter 6 still counts full updates, giving 68,030,464 or 170,041,344 screening positions. The branch would require a separate decision, new manifests and its own budget. The draft's literature review dates from 2026-12-18.

**Research question.** Can multiplication in a small associative algebra help a fixed-size memory bind and retrieve relations and compose operations? Can it improve on equally large coupled real states? Comparisons with diagonal models alone cannot answer this. The potential benefit is an inductive bias that saves parameters or improves learning per unit of compute time. Neither ATG, prime numbers nor plasma physics establishes a language-model principle.

#### C0 – Prior work and limits on novelty

| Source | Prior work | Implication for SLRN |
|---|---|---|
| Aerts, Czachor and De Moor [28] | Geometric HRR uses the geometric product and superposition, with a matrix representation of the algebra. | Clifford binding has prior art. |
| Parcollet et al. [29] and Tay et al. [30] | Quaternion RNNs, LSTMs and Transformers. The authors report parameter reductions by a factor of up to 3.3 and by up to 75% respectively on their tasks. | The Hamilton product can share parameters. Training cost, state size and inference cost in SLRN need separate measurements. |
| Brandstetter et al. [31], GCAN [32] and GATr [33] | Clifford layers and Fourier operators for PDEs including Maxwell and Navier–Stokes, and geometrically equivariant networks for physical data. | Transferring those results to language would require evidence of a relevant spatial symmetry in text representations. |
| Huy and Hirst, Versor [34] | Cl(4,1) sequences with a recurrent rotor product and geometric attention. | A close alternative for latent dynamics. Accumulating rotors differs from adding key-addressed contributions. Check task and hardware comparability before using the benchmarks. |
| Ozcáriz Arraiza, Geometric Versor Memory [35] | Multivector state, geometric binding and unbinding, editing and order encoding. The preprint reports low or sublinear capacity under crosstalk. | Inverting one binding leaves the capacity question open. Exact deletion given an old contribution requires information that blind overwrite by key lacks. |
| Jia, NC-SSM / SO(3)-SSM / Cayley-SSM [36] | Norm-preserving, noncommuting transitions and group tracking. | Include a general real noncommuting control. Q8 tracking already has precedents. |
| Shikder et al., HyperSSM [37] | Representation theory of linear recurrent memories, real, complex and quaternion blocks, and group tracking beyond training lengths. | Close SSM precedent for quaternion dynamics and length extrapolation. |
| Mamba-3 Quaternion States, issue `#959` [38] | Community discussion and prototype for 4D states and group tracking. | Useful for implementation comparisons. The issue alone cannot establish official integration or production readiness. |

The draft draws on the abstracts of [36, 37]. Review the full methods, code, benchmarks, reproducibility and newer literature before making any novelty claim. None of the listed models was trained or reproduced here. The open question for SLRN concerns the **combination** of invertible binding, a continuously updated damped state, targeted key or lag reads and noncommuting transformations in a small local hybrid at equal state bytes. Its novelty remains open. A plasma analogy without a verifiable equation supplies no technical specification.

#### C1 – From complex modes to quaternions

In the real Clifford algebra Cl(p,q), the first p generators square to +1 and the other q to −1. Distinct generators anticommute. With n = p + q, a multivector has 2ⁿ real coefficients in the blade basis. The geometric product of two vectors adds their inner and exterior products. Reversion reverses generator order and gives a grade-r blade the sign `(−1)^[r(r−1)/2]`.

- **Cl⁺(2,0) ≅ ℂ.** For I = e₁e₂, I² = −1 and exp(Iθ) = cos θ + I sin θ. D1 already implements this special case in its linear update by left multiplication. Conjugation by a rotor would act trivially within ℂ. D1 retains its Hadamard binding. Only the proposed binding uses the geometric product.
- **Cl⁺(3,0) ≅ ℍ.** Use (1,i,j,k) with i = e₁e₂, j = e₁e₃ and k = −e₂e₃. Then i² = j² = k² = −1, ij = k and ji = −k. Reversion gives the conjugate and hence the inverse for unit quaternions. A four-dimensional channel makes no assumption about spatial directions in text.
- **Cl(3,0)** has eight coefficients. A general multivector can lack an inverse, and reversion need not invert it. Multiplication by even elements preserves parity, leaving some couplings unused. Adding grades without a task that needs them would redistribute channels.
- **Cl(4,1)**, the conformal algebra in [34], uses 32 real components per multivector and has indefinite signature. Stability in the Euclidean coefficient norm would need a separate proof for general conformal rotors.

| FP32 state per block | Modes | Channels per mode | Coefficients per channel | Dynamic bytes |
|---|---:|---:|---:|---:|
| D0/D1 or C2, Cl⁺(2,0) | 16 | 8 | 2 | 1024 |
| Q4, Cl⁺(3,0) | 16 | 4 | 4 | 1024 |
| G8, full Cl(3,0), later only | 16 | 2 | 8 | 1024 |
| CGA, possible later budget point | 8 | 1 | 32 | 1024 |
| M0-d / L16-L, existing references | 16 | 16 | 1 | 1024 |

The CGA example changes the mode count and cannot isolate the effect of the algebra. Count real coefficients. Wider products trade independent channels for structured interactions.

For fixed decay and rotation, Q4 would use the following recurrence from zero.

```text
r_j = cos(theta_j) + i sin(theta_j)       # fixed axis i, unit quaternion
S_t[j,c] = a_j * (r_j S_(t-1)[j,c]) + w_t[j,c]
S_t[j,c] = sum_{d>=0} a_j^d r_j^d w_(t-d)[j,c]
```

The transition is a real 4×4 linear map. Write q = z₁ + z₂j with z₁,z₂ in the complex plane spanned by 1 and i. Left multiplication by exp(iθ) is exactly diag(R(θ), R(θ)). Any fixed unit-quaternion left action admits such a pair of equal-angle rotations after a fixed orthogonal change of basis. **A fixed quaternion rotation therefore adds no transition class beyond suitably paired complex modes.** The proposed bias comes from product binding and, later, changing axes. Even then an exact real matrix representation exists. The comparison concerns structure, parameter cost and learning effort.

#### C2 – Controlled product binding (CG-K)

CG-K would be the first trainable branch after a separate decision. Keep A-K's separate public key, value and query features, causal local processing before the state update, two blocks, d_model=256, W=32, K=1, rank 32, FP32 state, 16 gates and 256 real state coordinates. Use the same data rules, capacity levels, fixed decays and P1/P2 from sections 2.3 and 2.4a. No lag feature or target lag enters the read. The four proposed variants are C2-0, C2-θ, Q4-0 and Q4-θ. Zero phase sets r=1 while retaining decay. Start with P1. P2 would be a fixed later robustness check for rotation, with no selection between permutations.

**Proposed write and read.** This pseudocode uses the same FP32 matrix shapes, fixed RMSNorm, tanh, rank and initialization rules as section 2.4.

```python
# d_alg=2 (C2) or 4 (Q4), C=256/(16*d_alg)
raw_k = tanh(U_k2(U_k1(rmsnorm_fixed(k_f)))).reshape(B,16,C,d_alg)
raw_v = tanh(U_v2(U_v1(rmsnorm_fixed(v_f)))).reshape(B,16,C,d_alg)
# g is the complex or Hamilton product in the canonical basis.
# safe_unit divides each channel by its L2 norm when the norm is >=1e-6.
# Otherwise use e0=(1,0,...). Log fallback frequency and gradients.
k = safe_unit(raw_k)
v = raw_v / sqrt(256)  # Frobenius norm <=1, no separate key scale
w = write_allowed * g(v, k)  # value on the left, key on the right
S = a * g(r, S_prev) + w     # rotor on the left, a and r per mode
# Update on valid fillers and queries too. Skip padding and reset to zero.
# Only WRITE contributes a nonzero w.

raw_q = tanh(U_k2(U_k1(rmsnorm_fixed(q_f)))).reshape(B,16,C,d_alg)
q = safe_unit(raw_q)         # reuse the key projection
matched = g(S, conjugate(q)) # right multiplication by the unit key's inverse
gate = softmax(W_gate(concat(rmsnorm_fixed(q_f), ell_zero)), dim=-1)
read = W_read_b(W_read_a(flatten(gate[...,None,None] * matched)))
# As in section 2.4, apply the query mask, residual, FFN, backbone and loss.
```

For vectors x,y in ℝ³ the Hamilton product is `(s,x)(t,y) = (st−x·y, s y+t x+x×y)`. Use ordinary complex multiplication for real-imaginary pairs. Conjugation reverses all imaginary signs. A unit key has an exact inverse in exact arithmetic, avoiding division by individual coordinates. Binding on the right matters. Associativity gives `r(vk)=(rv)k`, so the left and right actions commute even when r and k do not.

For one write with q=k and lag d the result before gating and readout is `a_j^d r_j^d v`. A unit key preserves the write norm and removes the isolated key's amplitude dependence, up to damping, rotation and rounding. Other writes leave factors such as `k′ conj(q)` and accumulate as crosstalk. The sum need not be invertible. Without a public lag, the phase is unknown. Single-write recovery leaves multi-write capacity open. Dividing by the state norm would break linearity in the contributions.

**Controls and hypotheses**

- Compare D0, D1, A0 and M0-d, plus M0/T0/T1 as needed for capacity and quality, on the same new cases and training budget. Reuse checkpoints only when splits, data, seeds, budgets and code protocols match. Keep the pilot thresholds tied to their original hypotheses. C2 versus Q4 compares product families. D0 versus C2 also changes key normalization. The 128 unit circles have 128 local degrees of freedom, while 64 unit quaternions have 192 despite identical raw width. Match parameters and FLOPs separately. Define a zero-phase real orthogonal 4D key lift with the same projection inputs before testing. A real 4×4 implementation of the Hamilton product checks numerical parity only.
- **H-CBind (primary)** would compare Q4-0 minus C2-0 on equally weighted A-K accuracy at N=4 and 16, context 512. Cross-component binding could help, while crosstalk and fewer independent channels could hurt. N=1 diagnoses the floor and inversion. Report N=2, 8, 32, 64, 128 and the full capacity curve descriptively. Report C2-0 minus D0 and Q4-0 minus M0-d as separate practical comparisons.
- **H-CPhase (secondary)** would compare Q4-θ minus Q4-0 and C2-θ minus C2-0. There is no positive prior for key-only recall without lag. The fixed-axis phases match in pairs. Report how the Q4 minus C2 contrast changes between zero and θ without choosing a winning phase.
- A capacity claim would require at least three paired seeds, fresh held-out cases, a common step budget and initially at least 2,000 cases per primary cell. Specify expansion for wide intervals in advance, independently of direction. The proposed practical criterion is a pooled estimate of at least +3 percentage points with a paired 95% lower bound above zero. To establish the magnitude itself, require a lower bound of at least +3 points. Equivalence requires the entire prespecified interval inside ±2 points. Correct the new simultaneous primary effects separately from H2, for example with Holm. Avoid post hoc selection across loads.
- Measure v, write, state and read norms, inversion, amplitudes, angles, per-mode crosstalk including `Re(k₁ conj(k₂))` and decoded wrong-key values, decay and phase contributions, and accuracy by lag and load. If normalization explains D0 versus C2, report a separate amplitude-matched control with a scale calibrated on training or validation and then frozen. A common floor or failed T0/T1 checks preclude a superiority claim.
- CG-K adds no required A-T training matrix. A later **CG-T** would use the known fixed i axis and section 2.4a's ridge decoder. Multiply by `conj(c_j)` in the complex i plane on the left and unbind with `conj(q)` on the right, with the original RMS normalization and a single compensation. Both complex pairs transform identically. Match depth, bytes, temporal tasks, P1/P2, L16-L, spacing diagnostics and public lags. G2-Joint still needs independent key and time candidates.

#### C3 – Noncommuting latent dynamics (CG-Order, independent of retrieval)

This question concerns computation between events. Replace the fixed rotor with an input-dependent unit quaternion `r_t,j`. The cumulative left action `r_t r_(t−1)…r_s` can depend on order when axes differ. Its homogeneous step scales the norm by a_j. Additive memory can still grow. Per mode, `‖S_t‖ ≤ Σ_d a_j^d ‖w_(t−d)‖` from zero, giving a bound of `1/(1−a_j)` for fixed a_j below one and write norms at most one. That bound can be large. No step normalizes the entire state. The discrete system admits a dissipative rotation interpretation without establishing a physical reasoning mechanism.

**Why CG-T and CG-Order stay separate.** A lag alone cannot specify a cumulative rotor with changing axes. A decoder cannot use hidden history for an oracle phase correction. Count trackers, prefix rotors, auxiliary states and caches in full.

**CG-Order-0 – analytical check.** Start at S=1 in Q8 = {±1, ±i, ±j, ±k}. For tokens i and j, set `S ← g(token) S` with a=1 and no additive writes. Define inverse and reset tokens separately. Reading i then j gives ji=−k. Reading j then i gives ij=k. Generate targets independently using an exact integer group table. Check all 8×8 products, associativity for 8³ triples, all sequences through length 8 and long balanced random sequences. The 16 B state solves this by construction. It contributes no learned result or novelty evidence.

**CG-Order-1 – learning probe.** Learn the generator transitions using only tokens and final group labels. No initialization may encode the Q8 solution. Start each independent sequence at identity. Use a linear eight-class head only at the end. Exclude local attention, intermediate FFNs and reads, additive writes and extra state counters. Use training lengths 8–32, fresh tests in that range and separate tests at 64, 128, 256 and 512. Balance classes. Pair sequences of identical length and token counts with different targets, including equal counts per inverse token. Test identity and resets separately, keeping resets out of the paired contrasts. Check for length, count and position shortcuts.

Transitions depend solely on the token. Use `r = safe_unit(raw_token_quaternion)` or the analogous complex normalization, initialized near identity with distinct values and no target information. Each simple model has four FP32 state coordinates, or 16 B per stream.

| Model | Transition | Role |
|---|---|---|
| Ord-C2×2 | Two independently learned complex unit phases starting from (1,1) before common normalization | Commuting linear multiplications at equal state width |
| Ord-Q4 | Learned left multiplication by a unit quaternion | Noncommuting 4D action, four raw parameters and three degrees of freedom per token |
| Ord-SO4 | Real orthogonal 4×4 action near identity, `Cayley(A)=(I−A)⁻¹(I+A)` for skew-symmetric A, six parameters per token | Strong real noncommuting comparison. The finite Cayley chart excludes eigenvalue −1. A separate matrix exponential control could be specified in advance. |
| Ord-RealQ | Exact real 4×4 representation of the same Ord-Q4 weights | Numerical parity only |

Match cases, optimizer, updates, starting features, initial norms and readout. Ord-C2×2 can start both entries at 1/√2. Report actual parameter differences. Ord-SO4 matches state bytes but has more parameters. A separate real control could use three independent fixed 4×4 skew generators if the matrices are specified first. Compare with NC-SSM and HyperSSM [36, 37] before claiming novelty. Use reproducible author setups where possible and distinguish literature results from new ones.

Commuting token-only multiplications with a fixed start give the same final state on equal-count pairs in exact arithmetic. The argument does not cover additive writes, time-dependent transitions, stacked models, nonlinear dynamics or attention. **H-COrder** expects Ord-Q4 to beat Ord-C2×2. That would reproduce a known distinction. There is no directional prediction against Ord-SO4. Compare quality, extrapolation, stability, parameters and time.

A proposed functional check would require ≥99% held-out accuracy including contrast pairs at training lengths, then ≥99% through length 256, with at least three paired seeds. Report class balance and the fraction of pairs with both answers correct separately. Record FP32 rotation drift against FP64. A miss calls for error analysis before any larger experiment. Solving Q8 alone says little about natural reasoning tasks.

#### C4 – Combined transformation and memory probe (CG-Joint, only after C2 and C3)

`WRITE(k,v)` stores v in Q8. `OP(i)`, `OP(j)` and inverse operations act from the left on every previously written value, leaving keys unchanged. `QUERY(k)` asks for the value transformed by the ordered operations since that particular write. Interleaving writes with operations gives distinct suffixes for different keys.

Use distinct keys, N=1, 2, 4, 8, 16, uniform initial values and query keys, random insertion and independent held-out cases. First isolate the effect without decay, then use C2's decays. Compare T0, T1, M0-d with the same information and an explicitly learned noncommuting update, input-dependent C2 and Q4 binding, and well-conditioned real SO4, matrix, Delta and SSM controls. Specify the value-axis action of the 1024 B matrix control separately before implementation. Count every extra state.

A write `v k` becomes `P_(s→t) v k` up to damping. Right multiplication by the matching conjugate key yields the desired `P_(s→t) v` directly. The decoder need never know or undo the operation history. Other keys still cause crosstalk. A Q8 basis code with prescribed operators checks functionality. In learning tests use comparable learned value and key paths and operator parameters. If an analytical arm receives known operators, provide the same information to all appropriate controls.

Test two query keys on one history with different answers. Also test two orders of the same operation multiset with different answers. Place some writes and operations beyond the local causal window (lag >62, preferably ≥128) and keep the final local tokens identical across contrasts. Interleave writes and balance queries over suffixes so a global count or group state cannot solve the task. T0 must work within 512 first. Test extrapolation separately. Exclude oracle start positions, target lags, missing operations and answers.

Success would require both interventions to work on mixed cases and a practical advantage in quality, bytes or latency against strong controls. Preregister H-CJoint, the generator, primary loads and thresholds before any runs. Compare this candidate for an SLRN-specific contribution against [28, 35–37] and related VSA and group models.

#### C5 – Numerical reference, stages and budget

**G-C0 would be CPU-only.** A separate reference module such as `research/clifford/ref.py` would implement the canonical Hamilton product, real matrices L(r) and R(k), an FP64 reference and then FP32 PyTorch. A full Clifford reference could use blade bitmasks, counting swaps for signs and applying the signature on repeated generators. This would give no approval to train Cl(3,0).

- Test identity and basis products, associativity, `conj(ab)=conj(b)conj(a)`, unit inverses, L/R orthogonality and commutation of left with right actions. Compare fixed-i rotation against two complex blocks through the complete additive recurrence.
- Check isolated writes with correct and wrong keys at several lags, multi-write crosstalk, masks, padding, reset, absence of query writes and full history accounting. Check gradients numerically including the near-zero key fallback. Test the switch separately from derivatives at the discontinuity.
- Suggested single-product tolerances on unit inputs are 1e−12 in FP64 and 1e−6 in FP32. Compare 8,192 unit steps without decay with an FP64 trajectory, requiring relative norm drift ≤1e−3 and separately preregistering the trajectory error limit. General multivectors may lack simple inverses.

**FP64 check reported in the draft (2026-12-18).** The draft describes a NumPy check with `default_rng(20261218)`, 1,000 random unit r,k pairs, Gaussian v, basis (1,i,j,k) and the naive Hamilton formula. It reports maximum absolute errors of 8.88e−16 for `r(vk)=(rv)k`, 1.33e−15 for `(vk)conj(k)=v`, 4.44e−16 for `L(r)ᵀL(r)=I` and 8.88e−16 for preservation of the norm of v under right multiplication by k. At θ=0.713 radians, `L(exp(iθ))` matched diag(R(θ), R(θ)) exactly in that check. The basis products gave ij=k and ji=−k. This small algebra check leaves the full test plan, FP32 stability, learned capacity and performance unverified.

| Stage | Proposed work and decision | Additional budget estimate, unapproved |
|---|---|---|
| G-C0 | Stop unless FP64/FP32 references, parity, shapes, gradients and masks pass. | CPU minutes to hours, zero GPU training positions |
| G-C1 | Four CG-K variants with one seed, A-K checks and capacity curve. About 4M positions per model, common escalation to 10M, 1M checkpoint for diagnosis only. | About 16–40M new positions plus 4–10M per retrained baseline. P2 and confirmation separate. |
| G-C2 | CG-Order-0 and 1, group checks and learning against C2×2 and SO4, parity and held-out lengths. | Proposed 100,000 training sequences per model at mean length 20, about 2M positions each. Initial ceiling about 6M per seed for three models. Define data, batches and steps separately. |
| G-C3 | Only after clear G-C1 and G-C2 results, paired confirmation and potentially CG-T and CG-Joint with strong controls and capacity curves. | Separate budget decision |
| G-C4 | Consider full Cl(3,0), CGA or Clifford-weighted linear projections only if extra grades or transformations meet a demonstrated need under fair ablation. Then consider G3/G4. | Separate budget decision |

Poor recall at G-C1 despite correct single writes would point to poor selectivity under load. Escalation to a full algebra or language-model training would require measurable gains against C2, matrix or SO4 controls. Q8 supports only a composition claim. CG-K and CG-Order could proceed separately if only one helps. Neither alone establishes CG-Joint.

**Efficiency on GB10.** Begin with a correct FP32 PyTorch reference. Compare real blocks and a fused Hamilton kernel separately at identical shapes, recording code and compiler revisions. A dense real 4×4 block has 16 parameters. Quaternion left multiplication uses four, or three degrees of freedom at unit norm, yet direct evaluation still uses 16 scalar multiplications and signed additions. Parameter savings depend on actually replacing dense weights. C2/Q4 retain the original low-rank projections and dense gates. Both use exactly 1024 persistent bytes.

Report temporary keys, rotors and activations, gradients, scan and kernel workspace, static tables, parameters, real FLOPs, memory traffic including unified memory, peaks and latency separately. The affine update `x → A_t x + w_t` admits associative composition `(A_b A_a, A_b w_a + w_b)` for a followed by b. Preserve this order. With `A = a L(r)`, the compact representation is (a,r). Benchmark against a serial FP32 step and a real block scan. Use exclusive GB10 access and a short throughput preflight per variant. Estimate total time from `Σ tokens_i / rate_i` using those rates. Parameter counts alone cannot predict throughput.

**Possible G3/G4 follow-up.** If CG-Joint demonstrates practical value, compare on language data and latent iterations under the same memory and compute controls. One option applies a shared structured operator K=1, 2 or 4 times inside a block with a single state commit. Compare on matched compute and parameter frontiers. Test quaternion weight sharing separately from state and binding changes. Evaluate correct answers on unseen instances per unit time and per FLOP. Extracting formulas from learned weights is a separate interpretation question. A successful run would provide no physical law.

### G3 – Small language model pilot

Compare T0, the best hybrid, D0/M0/M0-d, and a close established recurrent baseline. Conceivable start: d_model=768, 16 blocks, GQA 12/4, SwiGLU 2048, vocabulary 16384, about 113M transformer parameters, rank 128, M64/C16, W512. With 16 blocks, read/write projections and the gate can add parameters in the range of many millions; count the actual active parameters, and adjust the FFN for controlled parameter matching.

Shared tokenizer, documented data revision, separate document splits, and equal optimization/data search budgets. 10M/100M tokens at 16384 tokens per batch correspond to roughly 610/6104 updates; this is screening, not proof of mature LLM scaling. A loss tolerance of +0.10 nats/token from v0.1 means about 10.5 % higher perplexity and is to be treated as a possibly clear quality loss. Compare learning curves fairly by tokens, FLOPs and measured training time; exact recall and long contexts separately.

#### SIR – Spectral Information Retention

**Possible addition at G3, not approved, new decision after G2.** This concerns self-supervised learning from G3 onward and possible later G4 iterations. The supervised A-K/A-T pilot uses fixed decays and an explicit value target and remains unaffected. SIR adds no training, budget or GPU positions.

**Proposed design principle.** A latent reasoning architecture should preserve information according to its relevance to future computations, even when it is short-lived or hard to predict.

Chen [39, Theorem 1] constructs a stationary process with 10,000 slow background states A and 100 faster target classes B. The prediction operator weights the background U more heavily than the task component V. With interaction term I, the centered code satisfies `T(f−E[f]) = αU + βV + αβI` for 0 < β < α < 1. Every global minimum of the two specified scalar JEPA and LeJEPA objectives retains only background information. Accuracy on the next class is 1% versus 99% with full observations or a scalar code for B. Near-equal losses can preserve very different information. Finite precision could obscure a weak signal. With latent prediction alone, learned decay or mode gates could favor the background.

A synthetic probe would compare slow background and fast task information using real, complex and quaternion states.

| Variant | Objective |
|---|---|
| SIR-0 | Latent prediction alone |
| SIR-1 | Latent prediction with variance regularization |
| SIR-2 | Prediction of a fixed task-relevant target |
| SIR-3 | Query-dependent prediction |
| SIR-4 | Prediction with an explicit retrieval task |

Measure prediction loss, information retained per spectral mode, retrieval accuracy, robustness to noise and quantization, and retention of rare or short-lived information. Before approval, define the per-mode measure (for example, linear probes with preregistered ridge regularization), verify that SIR-2 retains B as a positive control, preregister a margin against SIR-2 and specify separate data, manifests and budget.

### G4 – Latent iterations

Compare a weight-sharing core K=1/2/4/8 against baselines with equal parameters and compute, and against explicit CoT. Define the state/KV commit per block/position exactly. For pure frozen reads, use a snapshot of the memory; no implicit repeated commit when K changes. First fixed iteration depths, then adaptive halting calibrated on validation. Demonstrate the benefit as correct answers per time/compute, not tokens/s. Reference: Huginn, COCONUT [10, 13].

### G5 – ATG-inspired information flow

Split the latent space into groups with explicit hand-over adapters. Do not equate abstract communication costs with physical GPU bytes. With a fixed top-k and a constant payload, the transferred bytes are constant, so a penalty on the byte count alone cannot learn cheaper routing. Actually variable effort (e.g. an adaptive number of active routes or different payload widths) or different, justified route costs are required. Real sparse/block kernels must save operations before a hardware gain can be measured.

Prime-number-based mode frequencies are not part of this roadmap without a separate new research proposal. An arithmetic feature channel could later be tested in isolation, if the more general memory architecture works convincingly.

---
