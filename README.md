# SLRN – Spectral Latent Reasoning Network

A research project on compact latent memory states: can a small, fixed state with explicit key-value binding store
and recall independent relations, and does a spectral rotation (a complex diagonal recurrence) help compared with
real-valued time bases?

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

## Current status (2026-12-21)

The pilot has moved past the plan's first steps. In short:

- **Works:** a matrix memory recalls independent key-value facts and switches answers after an edit.
  Calibrated Delta-b10 (delta rule, write gate starting at 0.1) beats additive M0 overall at the same state size
  ([wide results](docs/results/ak-wide-2026-12-19/README.md)).
- **Its weakness:** Delta-b10 loses accuracy on the oldest writes. At 32x16 and 32 writes the oldest-eight gap
  against M0 is −2.31 points. Widening keys to 64x16 brings it within margin at 32 writes (+0.04 points,
  [capacity](docs/results/ak-capacity-2026-12-20/README.md)), but at 64 writes it returns: −2.05 points on the
  oldest quarter while overall accuracy is still +3.71 ([load and split](docs/results/ak-load-split-2026-12-20/README.md)).
- **Closed:** half subtraction (λ = 0.5) only trades recent for old answers
  ([retention](docs/results/ak-retention-2026-12-20/README.md)); fixed 8+8 delta/additive channel splits lose
  against it at 2,048 bytes per block. The spectral time-addressed arm A-T stays stopped
  ([history](docs/history.md)), and the shared S32 memory failed under competition.
  The G2-Clifford and SIR options of Plan v0.12 were never approved and are not planned.
- **SLRN-Adapter (started 2026-12-21):** transferring the memory into a frozen pretrained language model as a small
  adapter. Stage 0 checked that the frozen model can do the task with every fact in context. With natural questions
  both Qwen2.5-0.5B and 1.5B missed the 80% floors ([revision 5](docs/adapter-stage0-r5-results.md)). Asking with
  the fact's exact wording, 1.5B passed: 86–88% recall and 83–84% edit switches, and every adapter wiring check
  ([revision 6](docs/adapter-stage0-r6-results.md)). Stage 1, adapter-only training on frozen 1.5B
  ([design](docs/adapter-r6.md)), has not passed: the learned writes stored values but did not bind keys.
  A run of frozen development diagnostics then found the causes (scan overwrite of earlier slots, interference in
  the additive read). A 64 KiB ridge write with context-free stem addresses passed every gate under linear probes
  (about 91% recall, 83% edit switches, 2–3% collateral; [shared address](docs/adapter-stable-address.md)).
  Read through the language model, recall is still only 27–80 of 4,096 and edits do not switch; training had not
  converged, so a longer schedule comes next ([history](docs/history.md)). Test data stays sealed.
  The A-K training budget has 2,432 positions left.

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
