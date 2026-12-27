# SLRN – Spectral Latent Reasoning Network

A research project on compact latent memory states: can a small, fixed state with explicit key-value binding store
and recall independent relations, and does a spectral rotation (a complex diagonal recurrence) help compared with
real-valued time bases?

**[Research atlas](docs/research/ATLAS.md)** — research dashboard, complete history index, external sources, negative results and linked hypotheses.

## In plain words

A language model remembers what it has read in a memory that grows with the text: twice the text, twice the
memory. We test a cheaper alternative: a model that only looks at the last few words directly, plus a small notepad
of fixed size (1 KB per layer) where it writes down facts as it reads. The question is whether that notepad can
recall a specific fact from far back as reliably as full memory can.

The twist is how the notepad is written. Each entry turns slowly like a clock hand, each at its own speed, and fades
at its own rate: some entries fade within a few words, others still hold most of their content after
thousands of words, far longer than the texts in this pilot. The hand positions then tell how long ago something was written. We test whether this helps for
questions like "what came 128 steps ago?", and whether it costs anything for questions like "what was stored under
key X?", where timing does not matter.

Everything is a small, controlled toy experiment: synthetic data, small models, one GPU. Each variant is compared
against normal attention and against simpler notepads of the same size. Pass and fail rules are fixed before
any run.

The longer-term goal is reasoning in that state: a small compute core that works on the notepad several times
before answering, compared with models that think out loud in text. That comes only after this memory pilot passes,
because a reasoning loop needs a memory it can rely on.

## Current status (2026-12-25)

**Autonomous routing remains the blocker.** The memory can update the right record when given a key.
The model still struggles to follow a chain of records and decide when to stop.

| Status | Evidence |
| --- | --- |
| Established | [M8](docs/track-b-m8-protected.md) protected stored values in CPU stress tests. [M8b](docs/track-b-m8b-selective.md) passed the learned selective-operation gate. At lengths through 512, the protected write solved both members of every test pair across nine runs. |
| Established within the benchmark | [M7b](docs/m7b.md) isolated interference in the shared readout, but only 2 of 12 fresh checkpoints passed with a selected lane. [M9](docs/m9.md) measured a 1.39–1.52× speedup from compilation. End-to-end speed remains untested. |
| Closed negative | [M1](docs/m1.md) showed no drop-in advantage. [M4](docs/m4.md) lost to learned Fourier timing. [M5](docs/track-b-m5-symplectic.md) gave no reliable long-range improvement. [Priority A](docs/priority-a.md) found no reliable Coherence Capital advantage over linear fits or lookup. |
| Inconclusive | [M6](docs/m6.md) missed the basic task needed to test curvature. [M7](docs/m7.md) promoted no learned S5 tracker. |
| Open | [E1 Gate 1](docs/e1a-3.md) is failing at depth 3. On the interim D4 grid, mastery stayed at stage 1 and strict accuracy on the middle-record intervention was at most 3%. |

See the [project history](docs/history.md) for seeds, controls, costs and failed runs, including
the earlier [key-value pilot](docs/results/ak-wide-2026-12-19/README.md) and
[adapter work](docs/adapter-stable-address.md).

Older plan pointers: Plan v0.12 (2026-12-18) in [English chapters](docs/plan/README.md) and the
[German original](docs/experiment-plan-v0.12.de.md); [screening guide](docs/screening.md).

## Questions

1. Does local attention plus a fixed latent memory state reduce persistent context memory compared with global
   attention, at mostly the same retrieval quality (within the training length)?
2. Does a rotating spectral basis help **time-addressed** retrieval, and what does it cost for purely
   **key-addressed** retrieval without a known lag?
3. How do the variants compare with additive binding, a matrix memory with and without decay, and an established
   Legendre/LMU time memory at the same state budget?

## First pilot: toy experiments

The first pilot is deliberately small: synthetic tasks, context 512, small models, one exclusive time window on an
NVIDIA DGX Spark (GB10). No language-model training, no adaptive latent iterations, no routing.

Two separate task arms, each with its own models, data and checkpoints:

| Arm | Task | Primary test |
|---|---|---|
| **A-K** | Key-addressed retrieval: key-value pairs, later queried by key, lag unknown | H1 (memory vs. quality), H2-K (no phase advantage expected) |
| **A-T** | Time-addressed retrieval: several writes with the same key, queried with a public offset Δ | H2-T (rotating vs. non-rotating exponential basis), Legendre comparison |

### Hypotheses

| ID | Summary | Comparison |
|---|---|---|
| H1 | A fixed latent memory saves context memory at mostly the same quality | D1 − T0, 16 pairs, context 512 |
| H2-K | Without a known lag, no practical phase advantage (expected ≤ 0) | D1 − D0, 4 and 16 pairs |
| H2-T-seen / -holdout | A rotating exponential basis separates the admissible time candidates better than a non-rotating one, under the same ridge decoding | D1-L − D0-L, 2/4 writes, seen and unseen offsets, both frequency permutations |
| H-T-Leg | Competitiveness against a Legendre/LMU time memory of the same size (no superiority claimed in advance) | D1-L − L16-L |
| H-Bind | Multiplicative binding stores more retrievable relations than an additive write | D0 − A0, M0-d vs. D0/D1 |
| H-Decay | Decay explains part of the matrix advantage | M0-d − M0 |

H2-T is deliberately narrow: a positive result would be an expected replication of known basis differences, not a
general finding that "complex beats real". Both implementations can be written in real arithmetic, and the ridge lag
read is the known Wiener/MMSE read of Frady, Kleyko and Sommer (2018).

The predicted ranking of L16-L against D1-L depends on candidate spacing: at the registered 32-step grid the Legendre
basis separates candidates better; at 8–16 steps both rotating bases do. A secondary, evaluation-only resolution test
(AT-Spacing, spacings 8/16/32) and an analysis by distance to the nearest random write (AT-RandomNear) cover this.

### Models

Every memory variant has **exactly 1024 bytes of dynamic state per block** (FP32).

| Name | Description |
|---|---|
| T0 | Global attention (quality reference) |
| T1 | Local attention only (window, no memory) |
| A0 | Additive write, same factors as D0/D1 |
| D0 | Real diagonal recurrence (θ = 0), multiplicative binding |
| D1 | Complex diagonal recurrence (16 modes, fixed permuted frequencies) |
| D0-L / D1-L | D0 or D1 with the same analytic ridge lag decoder (A-T only) |
| L16-L | Legendre Delay Network (LMU memory), order 16, window 512, same ridge decoder (A-T only) |
| M0 / M0-d | 16×16 matrix memory without / with matched decay |

A-K screens seven variants; A-T screens ten training configurations (D1-L with two fixed frequency permutations,
P1 and P2).

### Methodological guardrails

- Hypotheses, effect measures, thresholds (±3 pp practical, equivalence [−2, +2] pp) and the multiplicity
  correction (Bonferroni over the three H2 effects) are fixed **before** training.
- Paired cluster bootstrap over sequences; three confirmation seeds; no picking of curve points, permutations,
  offsets or regularisation after seeing test results.
- Equal training budgets per configuration (screening 4M positions, a shared step-up to 10M), leakage and
  feature-parity checks, and an intervention test for offset use.
- Filter diagnostics (target gain, neighbour, cross-candidate and spacing responses) are predicted algebraically
  before training and measured on the trained models afterwards.

## Prior art

The individual mechanisms are not new. The plan ([section 1.3](docs/plan/01-research-question.md)) positions SLRN against holographic reduced
representations and VSA (Plate 1995), Associative LSTM (Danihelka et al. 2016), sequence indexing with a Wiener read
(Frady, Kleyko and Sommer 2018), H3 (Fu et al. 2023), Hrrformer (Alam et al. 2023), Phase-Associative Memory and its
real-matrix counterpart SAM (Vishwakarma and Agostino 2026), Echo (Sridhar and Johansen 2026) and MIRA (Luo et al.
2026). A possible contribution is a quality / state-bytes / FLOP / latency Pareto comparison of a small,
multiply-addressable state, not a positive H2-T on its own.

## Earlier A-K result: sweep and replication (2026-12-19)

Superseded by the status above; kept for the record.

The [sweep](docs/results/ak-sweep-2026-12-19/README.md) selected Delta-b10.
In the [replication](docs/results/ak-replication-2026-12-19/README.md),
it improved overall accuracy by 6.29 and 6.59 percentage points over M0
on two more initializations. Accuracy for the oldest 16 writes fell by
3.01 and 2.61 points. The intervals for strict first-query switches
allow both signs. The fits shared the same training and evaluation streams.

## History

What was done so far, step by step, with results: [`docs/history.md`](docs/history.md).

## Planned layout

```text
slrn/
  README.md
  pyproject.toml
  configs/          # toy_A.yaml (A-K), toy_AT.yaml (A-T), toy_B.yaml
  slrn/             # model, attention, spectral_state, matrix_state, scan_ref, scan_chunked, train
  data/             # synthetic.py, manifests/
  tests/            # recurrence, binding, write formula, matched read, lag decoder, Legendre, leakage, ...
```

See the [screening guide](docs/screening.md) for the training driver, evaluation costs and resume checks.

## Roadmap

1. **G1:** reference implementation, data generator, unit tests, prefill/decode parity.
2. **G2a:** seed-11 screening of both arms at the same budget; plausibility (T0 solves, T1 at chance for far queries).
3. **G2b:** confirmation with three seeds, paired evaluation of the hypotheses, capacity curves 1–128.
4. Only then: length extrapolation (E1), mode gating (H2a), further baselines (HiPPO-LegT, FouT/S4, Griffin,
   Gated DeltaNet, HRR/VSA, PAM/SAM-style matrix), joint key-and-time retrieval (G2-Joint), latent iterations (H3).

## License

Apache License 2.0, see [LICENSE](LICENSE). Copyright 2026 Jürgen Schmied.

Code copied from other projects keeps its original notices and is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Only code under a licence compatible with
Apache-2.0 (for example MIT, BSD, ISC, Apache-2.0) may be copied in.
