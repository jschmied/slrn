## 11. References

1. OpenAI, *Arithmetic tensor geometry*, edition 2026-12-11 (ATG preprint, communication costs): <https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026>.
2. Pengbin Feng, *Arithmetic Tensor Geometry and the Cost of Sharing Information* (2026): <https://arxiv.org/abs/2612.21913>.
3. Gu et al., *On the Parameterization and Initialization of Diagonal State Space Models* (S4D, 2022): <https://arxiv.org/abs/2206.11893>.
4. Orvieto et al., *Resurrecting Recurrent Neural Networks for Long Sequences* (LRU, 2023): <https://arxiv.org/abs/2303.06349>.
5. De et al., *Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models* (2024): <https://arxiv.org/abs/2402.19427>.
6. Lahoti et al., *Mamba-3: Improved Sequence Modeling using State Space Principles* (2026): <https://arxiv.org/abs/2603.15569>.
7. Dao and Gu, *Transformers are SSMs* (Mamba-2, 2024): <https://arxiv.org/abs/2405.21060>.
8. Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024): <https://arxiv.org/abs/2412.06464>. Hatamizadeh et al., *Gated DeltaNet-2* (2026): <https://arxiv.org/abs/2605.22791>.
9. Sun et al., *Retentive Network: A Successor to Transformer for Large Language Models* (2023): <https://arxiv.org/abs/2307.08621>.
10. Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn, 2025): <https://arxiv.org/abs/2502.05171>.
11. Arora et al., *Zoology: Measuring and Improving Recall in Efficient Language Models* (2023): <https://arxiv.org/abs/2312.04927>.
12. llm.mojo, published GB10 benchmark (different model, reference for the preflight budget only): <https://forum.modular.com/t/llm-gpt-2-training-in-pure-mojo-with-hand-written-cuda-and-metal-gpu-kernels/3304>.
13. Hao et al., *Training Large Language Models to Reason in a Continuous Latent Space* (COCONUT, 2024/2025): <https://arxiv.org/abs/2412.06769>.
14. Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (ICML 2020). Recurrent associative matrix state: <https://arxiv.org/abs/2006.16236>.

15. Voelker, Kajić and Eliasmith, *Legendre Memory Units: Continuous-Time Representation in Recurrent Neural Networks* (NeurIPS 2019): <https://proceedings.neurips.cc/paper/2019/hash/952285b9b7e7a1be5aa7849f32ffff05-Abstract.html>. Original paper, Eq. 1–4 (LDN and discretization): <https://www.compneuro.uwaterloo.ca/files/publications/voelker.2019.lmu.pdf>.
16. Gu, Dao, Ermon, Rudra and Ré, *HiPPO: Recurrent Memory with Optimal Polynomial Projections* (NeurIPS 2020; LegT/LegS and LMU relation): <https://arxiv.org/abs/2008.07669>.
17. Gu, Goel and Ré, *Efficiently Modeling Long Sequences with Structured State Spaces* (ICLR 2022, S4): <https://arxiv.org/abs/2111.00396>.
18. Gu, Johnson, Timalsina, Rudra and Ré, *How to Train Your HiPPO: State Space Models with Generalized Orthogonal Basis Projections* (ICLR 2023, in particular Fourier/FouT): <https://arxiv.org/abs/2206.12037>.

19. Tony A. Plate, *Holographic Reduced Representations*, IEEE Transactions on Neural Networks 6(3), 623–641 (1995): <https://doi.org/10.1109/72.377968>.
20. Danihelka, Wayne, Uria, Kalchbrenner and Graves, *Associative Long Short-Term Memory* (ICML 2016): <https://proceedings.mlr.press/v48/danihelka16.html>.
21. Frady, Kleyko and Sommer, *A Theory of Sequence Indexing and Working Memory in Recurrent Neural Networks* (2018): <https://arxiv.org/abs/1803.00412>; Wiener/MMSE read and forgetting.
22. Fu, Dao, Saab, Thomas, Rudra and Ré, *Hungry Hungry Hippos: Towards Language Modeling with State Space Models* (ICLR 2023): <https://arxiv.org/abs/2212.14052>.
23. Alam, Raff, Biderman, Oates and Holt, *Recasting Self-Attention with Holographic Reduced Representations* (ICML 2023): <https://proceedings.mlr.press/v202/alam23a.html>.
24. Vishwakarma and Agostino, *Phase-Associative Memory: Sequence Modeling in Complex Hilbert Space*, v1 (2026-04-06): <https://arxiv.org/abs/2604.05030v1>; detailed early architecture / negative finding on the vector state: <https://arxiv.org/html/2604.05030v1>.
25. The same authors, PAM v3 (2026-12-07): <https://arxiv.org/html/2604.05030v3>, in particular II-E and III-A/C (PAM vs. SAM); code <https://github.com/gowrav-vishwakarma/qllm2>. Different experimental configuration from v1; no measured superiority at 4.5B.
26. Sridhar and Johansen, *Echo: KV-Cache-Free Associative Recall with Spectral Koopman Operators* (2026-05-07): <https://arxiv.org/abs/2605.06997v1>.
27. Luo, Ullah, Gagné, Li and Morrissey, *MIRA: Mitigating Pole Geometry Bias in Recurrent Language Models* (2026-11-06): <https://arxiv.org/abs/2611.09412> (abstract researched; no independent reproduction).

**References 28–38 for G2-Clifford – possible addition, not approved, new decision after G2.**

28. Aerts, Czachor and De Moor, *Geometric analogue of holographic reduced representation*, Journal of Mathematical Psychology (2009): <https://doi.org/10.1016/j.jmp.2009.02.005>. Preprint <https://arxiv.org/abs/0710.2611>.
29. Parcollet et al., *Quaternion Recurrent Neural Networks* (2018): <https://arxiv.org/abs/1806.04418>.
30. Tay et al., *Lightweight and Efficient Neural Natural Language Processing with Quaternion Networks* (ACL 2019): <https://aclanthology.org/P19-1145/>.
31. Brandstetter, van den Berg, Welling and Gupta, *Clifford Neural Layers for PDE Modeling* (ICLR 2023): <https://arxiv.org/abs/2209.04934>. Code <https://microsoft.github.io/cliffordlayers/>.
32. Ruhe, Gupta, De Keninck, Welling and Brandstetter, *Geometric Clifford Algebra Networks* (ICML 2023): <https://proceedings.mlr.press/v202/ruhe23a.html>.
33. Brehmer, de Haan, Behrends and Cohen, *Geometric Algebra Transformer* (NeurIPS 2023): <https://arxiv.org/abs/2305.18415>; de Haan, Cohen and Brehmer, *Euclidean, Projective, Conformal: Choosing a Geometric Algebra for Equivariant Transformers* (2024): <https://arxiv.org/abs/2311.04744>.
34. Truong Minh Huy and Edward Hirst, *Versor: A Geometric Sequence Architecture* (2026, Preprint): <https://arxiv.org/abs/2602.10195>, <https://arxiv.org/html/2602.10195v1>. Code <https://github.com/VersorAI/Versor>.
35. Ignacio María Ozcáriz Arraiza, *Geometric Versor Memory and Geometric Attention: A Clifford-Algebra Substrate for One-Shot Binding, Editing, and Order Encoding* (2026, peer review unverified): <https://www.researchgate.net/publication/405454000_Geometric_Versor_Memory_and_Geometric_Attention_A_Clifford-Algebra_Substrate_for_One-Shot_Binding_Editing_and_Order_Encoding>.
36. Zeyu Jia, *Beyond Diagonal State Space Models: Exact Non-Abelian Group Tracking, Solvability Barriers, and Geometric Physical Manifolds* (2026, preprint, abstract only in the draft): <https://arxiv.org/abs/2610.00329v1>.
37. Anif N. Shikder, Ramit Dey, Jan Minac and Lyle E. Muller, *Symmetry in Time: A Representation Theory of Linear Recurrent Memory* (2026, HyperSSM, preprint, abstract only in the draft): <https://arxiv.org/abs/2611.17162>.
38. state-spaces/mamba, *[Mamba-3] Quaternion States*, Issue `#959` (2026, community discussion, no peer review): <https://github.com/state-spaces/mamba/issues/959>.

**Source for SIR at G3 – possible addition, not approved, new decision after G2.**

39. Tianhao Chen, [*Why JEPA and LeJEPA Can Fail at Every Global Optimum*](https://github.com/jsmy-CTH/why-jepa-can-fail/blob/main/paper/WhyJEPA.pdf). We have not verified the [Lean proofs in the repository](https://github.com/jsmy-CTH/why-jepa-can-fail).

Further foundations (from v0.1): RoPE <https://arxiv.org/abs/2104.09864>; Transformer gauge symmetries <https://proceedings.mlr.press/v282/wang26a.html>; Superposition <https://www.anthropic.com/research/toy-models-of-superposition>; Platonic Representation Hypothesis <https://arxiv.org/abs/2405.07987>.

---

**Version note v0.4:** Write operators fixed exactly before training: A0 separable additive, D0/D1 explicitly multiplicative as a Hadamard product of low-rank tanh factors, each with write norm ≤1. Uniform direct key/value/query feature access in A, uniform post-local access in B. M0-d with exactly matched row decay as the seventh mandatory screening variant; readout in the toy uniformly masked to query positions; crosstalk analysis instead of interpreting M0 as a perfect binding ceiling. 1M only as an intermediate check; screening at 4M per variant from the start, joint step-up up to 10M. Capacity curve 1–128 pairs, main tests H1/H2 at 512 and separate extrapolation from v0.3 kept unchanged. v0.1 to v0.5 remain available in the version history.


**Version note v0.5 (2026-12-16):** The v0.4 write gets a matching query Unbinding via the same key projection before the rank-32 reduction. A0 keeps exactly the same read; D1-U changes only the gate. Pure key addressing and explicit time addressing are trained and evaluated separately: H2-K expects null/negative, H2-T positive with analytically aligned phase. No lag oracle for key queries; for time queries, the same public offset for all models. Seven mandatory variants per arm, separate manifests, 56M–140M positions in the one-seed screening; 1024 bytes of state per block unchanged. No implementation or measurement done.


**Version note v0.6:** D0-L is mandatory in A-T (regularly inverted analytical real lag read from the known decays, same 1024 B/block state). Main comparison D1−D0-L instead of D1−D0. T0+offset is reported as the practical reference. Seen offsets and offsets strictly unseen in training/validation are evaluated separately with frozen checkpoints at 512; the time-addressed interpolation is not length extrapolation. H2-K stays unchanged; three H2 effects protected simultaneously. HiPPO-LegT/FouT, LMU, S4 and the necessary delineation from known theory added. 60M–150M positions screening, one seed; only a numerical baseline check, no model training or retrieval benchmark done.


**Version note v0.7:** A-K remains implementable unchanged. In A-T, an identical complex-formulated ridge lag decoder (D0-L θ=0 as a special case; D1-L complex), no double phase correction. P1/P2 as fixed, explicit factor levels with canonical arrays, an equally weighted time contrast and separate effect reports. Primary N=2/4; N=16 and the other capacity points secondary; seen/held-out unchanged. Preregistered filter diagnostics for both bases incl. plain phase, as well as complex magnitude and real-part side lobes, computed algebraically in advance. 64–160M positions screening (seven A-K and nine A-T configurations); Bonferroni family for three main H2 effects kept. The time generator requires several equally valid admissible candidate writes, so that the lower load does not create a trivial offset shortcut. No SLRN implementation, no model training, no accuracy/GPU measurement, only a NumPy baseline check.


**Version note v0.8 (2026-12-17):** Cross-candidate filter responses as the primary algebraic prediction for N2/4, computed reproducibly. H2-T explicitly a rotating vs. non-rotating diagonal exponential basis; the expected closeness of D0-L to the candidate heuristic is not an upper bound. L16-L (order 16, LMU/Legendre, ZOH, 16 payload channels, 1024 dynamic B/block, same ridge rule on the actual impulse basis) is now the tenth A-T training configuration, a mandatory secondary strong comparison; it shows algebraically lower cross-candidate interference than D1-L. Log gain, write/state/read/residual norms, and actual target/candidate/other contributions separately. A-K, P1/P2, N2/4, held-out and three formal H2 effects unchanged. Screening 68–170M positions (7+10 configurations). Only an algebraic FP64 check with NumPy/SciPy, no model training, no retrieval accuracy or GPU measurement.


**Version note v0.9 (2026-12-17):** Novelty delineation extended by HRR/VSA, Associative LSTM, Frady et al./Wiener read, H3, Hrrformer, PAM v1/v3 (SAM), Echo and MIRA. New FP64 distance curve reproduced: L16-L stronger on the 32 grid, D1-L-P1/P2 stronger at 4/8/16, at 24 only P1; 48/64 non-monotonic. New purely evaluative AT-Spacing test with three spacings, untrained anchor 177, symmetric target and independent manifests; AT-RandomNear separate from the distance to forced candidates. Test/run report and go/no-go extended accordingly. Joint key/time-window retrieval and state-byte-matched PAM/VSA/Echo controls as follow-up research; no approval of additional training arms. 7+10 screenings, 68–170M positions, 1024 B/block, main H2 family and tests in A-K/E1 unchanged. Only algebraic baseline computation and literature work, no trained SLRN, no retrieval accuracy or GPU measurement.


**Version note v0.10 (2026-12-17):** AT-Spacing remains a purely secondary resolution test; exact lag disjointness is not a separation of continuous offset features. Added a table of the nearest trained and main held-out offset, model-internal 8/16-minus-32 contrasts with an additional anchor stratum, and descriptive differences-of-differences. 32 is the smallest trained far-candidate spacing on a shifted query grid; the contrasts capture basis resolution plus a possible shift of the candidate structure, not a complete causal separation. All offsets, data, baseline computation, main tests, models, training/evaluation budgets unchanged; no training or model benchmark.


**Version note v0.11 (2026-12-17):** Five corrections from the G1 review, no new training configurations: (1) A-K: load per query logged, primary metrics on full-load cells, sequence-load curve secondary (4.1). (2) Memory-off control as a replay with memory reads masked from the start instead of a state reset before the query (4.3). (3) Swap test and structural ceiling of 50.1953125% for M0 in A-T at N=2, with an FP32 fixture (2.5). (4) H-Decay sign unified as M0-d−M0. (5) Confirmation CI across seeds and the outcome "precision not reached" fixed (7.1); learning-rate schedule over 10M with constant LR after warmup, 4M as a prefix (3.2, 6). Addendum after review: shared test manifest across seeds with joint resampling and a labelled precision estimate (7.1); budgets in full updates (4,001,792 / 10,002,432 positions), resume parity and a full-load T0 gate (3.2, 6); identifiers v011 and report fields for load policy and precision status (3.2, 8).

**Version note v0.12 (2026-12-18).** G2-Clifford – possible addition, not approved, new decision after G2. Section 1.3, chapter 9 (C0–C5) and references [28–38] extend v0.11. The draft separates right binding with unit keys, fixed phases and noncommuting transitions at equal state budgets. The reported FP64 check covers algebraic identities only. SIR [39] is a second possible addition at G3, not approved, with a new decision after G2. Both proposals leave the pilot unchanged and add no training or budget.
