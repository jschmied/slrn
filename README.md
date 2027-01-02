# SLRN – Spectral Latent Reasoning Network

A research project on small latent executors: a compact recurrent core that reads records from a protected
associative memory, decides which record to visit next, applies an operation, and decides by itself when to stop,
all inside its latent state, without generating text.

**[Research atlas](docs/research/ATLAS.md)**: shared research memory for people and agents. Dashboard, every
hypothesis, internal result and external source, closed directions, and the current
[frontier](docs/research/FRONTIER.md). Agents start there ([AGENTS.md](AGENTS.md)).

## In plain words

Language models "think" by writing text, one token at a time, and remember by keeping everything they have read.
SLRN tests a different machine: a tiny core (a few hundred to a few thousand parameters) that keeps a small state,
looks things up in a memory of records, follows links from record to record, computes as it goes and stops when it
is done. The test tasks are synthetic graph programs: walk a chain of records, combine the group operations stored
along the way, and answer. Training uses short chains (depth 1-2); testing uses chains up to depth 8 with records it
has never seen.

The longer-term question is whether the *program* can live in swappable memory rather than in the core's weights,
so that loading a different memory changes what the frozen core computes ([RFC #134](https://github.com/jschmied/slrn/issues/134)).

Everything is small and controlled: synthetic data, one GPU, pass/fail rules registered before each run, strong
classical controls, and negative results kept.

## Current status (2027-01-02)

[Current direction](docs/plan/steering-2027-01-02.md) prioritizes learning
representations and discovering rules from limited observations.
[Active structure discovery](docs/research/ideas/r-033.md) remains open.
The [ladder](docs/results/i042-2027-01-02/README.md) found training gaps.
[Classical AS-1](docs/results/i043-2027-01-02/README.md) saved 8.4% of calls
at full recovery. [Development replay](docs/results/i044-2027-01-02/README.md)
found partial readout gains on all four frozen RD-J1 maps.
[Matched training](docs/results/i045-2027-01-02/README.md) met the training
target only on the hidden linear frame. In [noisy AS-1](docs/results/i046-2027-01-02/README.md),
greedy information gain used fewer calls than two-step planning at full
sample recovery on the free-C prior.
[Frozen rollouts](docs/results/i047-2027-01-02/README.md) isolated
one-step errors on square sensors. The hidden linear hybrid passed
with a privileged radius correction. On the same open fixture, a
[quadratic metric fitted from observed pairs](docs/results/i048-2027-01-02/README.md)
also recovered the full hybrid task with one stored scalar. A transition
refit left both square sensors below threshold.
[Square sensor checks](docs/results/i049-2027-01-02/README.md) recovered
calibration radius, but even the best nonnegative output scaling missed
all 20 hybrid restart gates.
[A direct bilinear fit](docs/results/i050-2027-01-02/README.md) in
the recovered coordinates passed both full square tasks. Projecting
the hybrid predictions into those coordinates still missed every
restart gate.
On [AS-2 intervention twins](docs/results/i051-2027-01-02/README.md),
greedy information gain, EC² and minimax qualified in all four layouts.
Two adaptive calls identified all four contingent rules versus two
for a fixed pair.
[Finite AS-4 extraction](docs/results/i052-2027-01-02/README.md)
verified all 60 eligible classical exports at fourteen calls.
At ten calls the two-sided prior made a unique wrong prediction
on an impostor with the same observations.
The [finite census](docs/results/i053-2027-01-02/README.md)
found that short-cycle checks matched the two-sided model on all
2,072 ten-call logs. The tie fails on an outside example.
With [two merged state pairs](docs/results/i054-2027-01-02/README.md)
the two-sided model recovered 252 more in-family rules than the
joint cycle fingerprint. These predictions depend on the prior.
[Action sequences](docs/results/i055-2027-01-02/README.md)
certified 23,879 of 29,032 rules. The rest had alternatives that
agree on every word. Optimal adaptation saved 2.574% of calls
over the best fixed order at two merges.
[Reusing sensor calibration](docs/results/i056-2027-01-02/README.md)
cut mean transitions from 19 to 17. A classical difference reader
matched the fitted reader. A single target cost more after calibration.
[Pooling earlier targets](docs/results/i057-2027-01-02/README.md)
gave the lowest unit cost under persistent sensor shifts. The source
readers saved repeats only on the first episode of some streams.
[Joint acquisition with composed sensors](docs/results/i058-2027-01-02/README.md)
Joint fitting solved 16/16 open worlds after a fresh action fit.
Conservation solved 13. An exploratory validation choice between
conservation and kernel solved 15. The sensor family was supplied.
[Verified finite rules in frozen X2 memory](docs/results/i059-2027-01-02/README.md)
The frozen core matched direct execution on 36,720 programs.
Editing B changed 900 answers per layout and preserved every unrelated
answer. Search was external and the program supplied stop flags.
[Multistart acquisition comparison](docs/results/i060-2027-01-02/README.md)
Joint and multistart conservation each solved 128/128.
All ten single-start conservation misses were recovered. The apparent
I-058 advantage disappears with multistart. STOP before confirmation.

| Status | Finding |
| --- | --- |
| Unresolved (RD-J1 / I-037) | [No blind pipeline passed](docs/results/rd-j1-2027-01-01/README.md) at either observation budget. Sparse extraction sped up individual queries on the same encoder but missed accuracy and total-cost gates. Native SLRN execution remains untested. |
| Harness pass (RD-J0 / I-036) | [Oracle recovery and planted refusals passed](docs/results/rd-j0-2027-01-01/README.md) on one paired CPU fixture. A disclosed-class fit also succeeded with per-cell calibration. Blind discovery and transfer remain open. |
| Established (synthetic graphs) | **Autonomous routing works with step-wise supervision.** Trained on depth 1-2, the core answers, routes and stops exactly through depth 8 on unseen records in 12/12 D4 seeds; an independent replay confirmed 0 mismatches over 39,960 decisions ([Exp 2+3](docs/results/exp23-long-grid-2026-12-26/README.md)). |
| Established (Stage 1 D4 swap) | **Zero-gradient swappable operation memory works on D4.** A 1,275-param core with no per-op weights passes held-out whole tables and byte-identical counterfactual answer and route swaps through d8 in 4/4 privileged and 3/4 answer-only seeds (100 % on passing seeds; weights-baked control 0 % post-swap); dual M8b ties hard slots at K_op = 8 ([E-C Stage 1](docs/results/ec1-stage1-2026-12-28/README.md)). |
| Closed-negative (Stage 2 unseen algebras) | **Stage 2 gate NOT met (`1/4` `cayley-B`, `1/4` `group-only-B`, `0/4` `cayley-A`, `0/4` `gru-cayley-B` vs `>= 3/4`).** Outcome was bimodal: both passing `891501` fits reached 100 % on unseen Q8, Z4xZ2, and the sampled d1–8 panel covering 52 loops overall under frozen dual M8b (even for `group-only-B`), while post-hoc replay showed all 14 failing fits already failed `d2` on their own training distribution; all 5 stores matched on joint and pair-joint counts and gate outcomes (one 891503-cayley-B d5 side-A answer-only difference), with `slot-factored` smaller and faster to build than M8b ([E-C Stage 2](docs/results/ec2-stage2-2026-12-28/README.md)). |
| Mixed (Stage 3 eval-only, `run_valid=false`) | **Frozen Stage 1 cores compose generator-only D4 cartridges but fail unseen groups and zero-bit HALT.** No registered pass claimed (`weights-baked` novel-key collisions hit 128–140/510 vs locked `< 25%` bound; post-hoc key-only model matches 4/4 seeds). Descriptively, all 7 eligible cells hit 510/510 branch-free (424/424 unstored, 6/6 omitted elements) and 1,728/1,728 routed on `K_op = 2` D4 generators (`m8b == m8b_slot_op == slot`, no M8b edge), failed out-of-span Q8 and Z4xZ2 changed-action words, and scored 0/144 on native zero-halt-bit HALT ([E-C Stage 3](docs/results/ec3-stage3-2026-12-28/README.md)). |
| Established (Phase B unseen algebras, `slot-factored`) | **Forcing hop-0 slot `0` lifts unseen order-8 algebra transfer to `8/8` fresh seeds on both privileged `-B` and strict answer-only `-A` (`220p` `B6b` and `324p` `B0-start0`).** All `32/32` forced-start Stage 2 cells scored `100.0%` (`0` errors) across fresh `d1/2` and all `8` transfer + `2` diagnostic panels through `d8` on unseen `Q8`, `Z4xZ2`, `52` non-associative loops, and counterfactual swaps, vs controls `B0-B` `4/8`, `B0-A` `2/8`, and `gru-cayley-B` `0/8` (`2/8` fresh `d1/2`, `0/8` transfer). Executed start slot `0` separated all `48/48` linear cells (`38/38` vs `10/10`); Stage 2b dual-`m8b` parity deferred/unrun, no M8b edge claimed ([E-C Phase B](docs/results/ec4-phaseB-2026-12-28/README.md)). |
| Established (Phase C / X1 semantic HALT readout, `slot-factored`) | **The preregistered primary `33p` similarity halt readout (`H-sem`) on frozen `220p` `I-032` cores passes `8/8` across the eight `I-032` Stage 2 seeds through `d32` with zero stored halt bits.** Trained with supervised `d<=2` first-hit labels on `4` goals, `H-sem` matched `decoded-sym == gold-sym` across `24,064` trials/mode (incl. `1,024` seen-goal diagnostic rows, both pair sides, and repeated ladder caps) on primary `B6b-B` (`8/8`, chosen before X1 results) and secondary answer-only-trained `B6b-A` (`8/8`, same Stage 2 seeds, distinct `H-sem` weights; `GRU-sem`/`H-count` shared across arms, no pooling), with monotonic budget-ladder gains (`64..320/320`, mean reads `1.0..5.1`, `68.125%` saved at `T=16`), `H-bit-zero` `0/10,752` stops, `H-count` `0/8`, and `GRU-sem` `5/8` (`1,053p`). Establishes a `33p` learned similarity readout on an already exact near-simplex state code, not added multi-step search or recovery ([E-C Phase C / X1](docs/results/ec5-x1-2026-12-28/README.md)). |
| Closed-negative (Phase D / X4 rule induction at `4k` budget) | **All five learned neural inducers (`16k–26k` params) passed Stage A and B on `0/8` seeds per learned arm at the registered `4,000`-step budget (`run_valid = true`, `exact-solver` `8/8` at `100.0%`, all `13` controls valid).** Neural arms remained abstain-dominated on unseen `Q8`, `Z4xZ2`, and `52` loops (`<= 1.69%` mean D1 commit; `0.00%` on `d2_hop1..4` except `flat-mlp-inducer` `d2_hop3` `2/1,536` [`0.13%`, `1` right]; `0.03%–0.85%` frozen `B6b-B` downstream joint, `0` retained regressions). A separate train-family-only CPU diagnostic (`a4c3dba`, seed `891601`) confirmed all `12` tested wiring snapshots passed (`0/32` post-4k matched-pair flips), showed `d1_7of8` plain CE alone hits `510/512` at `4k`, and showed exact `4k -> 40k` mixed CPU continuation of `transformer-inducer` escaped only after `20k` (`94.34%` abstain) to `0.6777` overall / `201/344` det at `40k`, leaving held-out convergence and multi-hop extrapolation unproven ([E-C Phase D / X4](docs/results/ec6-x4-2026-12-29/README.md)). |
| Train-family pilot (X4-R / I-034b) | **Both dev seeds escape the abstain plateau and converge on every train-family check slice; lock `H_final = 100k`.** `d2_hop1` (one join on a two-operation word) forced accuracy jumps `0.36 -> 1.00` at `12k–20k` (891691) and `0.28 -> 0.95` at `40k–50k` (891692); `99–100 %` abstention on ambiguous slices at `100k`. Not solved: the untouched `d1` query in the d2 binding-swap pairs (`0/32`, `6/32` whole pairs). Held-out generalization untested; confirmation on hold ([X4-R pilot](docs/results/x4r-pilot-2026-12-30/README.md), [pre-lock](docs/results/x4r-prelock-2026-12-30/README.md)). |
| Descriptive (I-032n, Phase B plateau stop) | **The 1k plateau stop was harmless for the eight stopped Phase B cells at 3,000 and 12,000 updates.** Rerun without early stop, no cell qualifies (s3k combined `B0-B 0/4`, `B6r-B 1/4`, `B1-Urand-B 1/4`; x12k rerun-only `0/8`); first-1k traces identical in `8/8` cells per tier. Scoped to these cells and endpoints; the I-032 verdict is unchanged ([I-032n](docs/results/i032n-2026-12-31/README.md)). |
| Diagnostic (X4-R / I-034c, train families) | **The untouched-query failure is evidence-format interference.** Replacing three unrelated two-op words with equivalent direct records restores the untouched 7-of-8 query by `32` and `25.5` net pairs of `32` (format flag met on both seeds); with distractors present the model loses value ranking, not only commitment, and makes high-confidence wrong commits in determined contexts. Mechanism unresolved; neither early-learning variant met the registered rescue rule ([I-034c](docs/results/i034c-2026-12-31/README.md)). |
| Closed-negative (X4-R / I-034d, train families) | **Off-query two-operation words in training do not restore the untouched query.** At 13 records the W3 gain was `+1.00` and `0.00` of `32` (needed `>= 8`), and zero-word performance fell (W0 `20.50` vs `32.00`, `0.00` vs `30.25`): NOT SUPPORTED. Descriptively the trained models solve 20-record binding contexts with or without words; record count, filler facts and slot order change together there ([I-034d](docs/results/i034d-2026-12-31/README.md)). |
| Sensitivity (X4-R / I-034e, frozen I-034c checkpoints) | **The distractor failure is sensitive to word-slot access.** Blocking the query token's direct attention to the three word slots restores the untouched query at 100k `0 -> 32` and `6 -> 32` of `32` pairs at 13 records (`0`/`7.5 -> 32` at 20); the W3 query-only anchor and filler controls move it by `-1.75` to `+0.25` across snapshots (all-row anchors `+2.5` at 100k on 891692). Relay through other records is not excluded and no causal label is assigned ([I-034e](docs/results/i034e-2026-12-31/README.md)). |
| Established (M7 S5, endpoint tracking) | **Parity-supplied O4 learns S5 tracking at 47x M7's schedule.** Both runs pass every panel 8-256 (`3,840/3,840` individual, `1,920/1,920` strict); at 1,250 updates it had failed. O5 `1/2`; no unprivileged arm passed (SO5 `0/2` despite a faithful SO(5) action). Schedule and exposure change together ([I-015c stage B](docs/results/i015c-stageB-2026-12-31/README.md)). |
| Inconclusive (Phase E / X5 / I-035 Stage 1 + I-035s screen) | **Stage 1 is inconclusive on every view, and the equal-capacity screen separates only the built-in product from the learned bilinear law on SO(3).** V1: neither competitor (D-best, U) reached the `>= 7/8` seen-d4 eligibility threshold in any view (passing seeds `1/0`, `0/0`, `0/0`); V2: L-orth passes absolutely on `4/8`, `8/8`, `8/8` seeds but wins only `3`, `2`, `0` paired comparisons in T1_SO2 / T2_SO3 / T2_SU2 (needs `>= 7/8`). I-035s (128 bits, V_val, 2 seeds): R composes on both views; SU2 consistency margin over L-bil-n `2.7/3.5 deg` (< 5, unresolved), SO3 separates; U and D-best optimization-limited ([Stage 1](docs/results/ec7-x5-stage1-2026-12-31/README.md), [I-035s](docs/results/ec7s-i035s-2026-12-31/README.md)). |
| Audit (X5 / I-035o, frozen L-orth checkpoints) | **On T2_SU2 all `8/8` L-orth seeds carry an SU(2) left action on the sampled V_val families, with correct decoding.** Held-out intertwiner p95 `<= 0.014`, operator law `<= 0.0173`, d64 p95 `2.0–3.4 deg`. On T1_SO2, `6/8` carry an approximate frequency-1 plane, short-depth evidence only: 64-step error exceeds `5 deg` on `7/8` seeds, cause not isolated. Stage 1 verdict unchanged ([I-035o](docs/results/i035o-2026-12-31/README.md)). |
| Established | **Stopping is solved for these tasks:** hard absorption at the first HALT signal; without it, running on flips 98 % of answers ([Exp 5](docs/results/exp5-halt-2026-12-27/README.md)). |
| Mixed | **Protected memory (M8b) recalls perfectly where additive memory collapses, but hard slots are cheaper for small clean tables** (K <= 32) ([Exp 4](docs/results/exp4-capacity-2026-12-25/README.md)). |
| Answer-only training | On eight fresh D4 seeds, combined selector controls improved scalar from 2/8 to 8/8 and MLP from 0/8 to 8/8. Positive initialization alone reached 8/8 for scalar and 3/8 for MLP ([E-B](docs/results/eb-selector-2026-12-28/README.md)). |
| Speed gate failed | All twelve arms passed quality at K = 40. On noisy reads, static M8b with scalar-B took 8.4% longer than scalar hard slots and 75.6% longer than the fastest explicit interpreter ([Exp 6](docs/results/exp6-lookup-2026-12-28/README.md)). |
| Classical controls | None of the four classical executors passed the D4 depth gate under either supervision regime, including at width 12 ([E-A](docs/results/ea-executors-2026-12-28/README.md)). |
| Earlier milestones | M8/M8b protected memory and M7b/M9 established within their benchmarks; M1, M4, M5 and Priority A closed negative; M6, M7 inconclusive. See [closed directions](docs/research/CLOSED.md) and the [history](docs/history.md). |

Real language tasks, advantages at scale and architectural necessity remain open.

## Prior art

The individual mechanisms are not new. The plan ([section 1.3](docs/plan/01-research-question.md)) positions SLRN against holographic reduced
representations and VSA (Plate 1995), Associative LSTM (Danihelka et al. 2016), sequence indexing with a Wiener read
(Frady, Kleyko and Sommer 2018), H3 (Fu et al. 2023), Hrrformer (Alam et al. 2023), Phase-Associative Memory and its
real-matrix counterpart SAM (Vishwakarma and Agostino 2026), Echo (Sridhar and Johansen 2026) and MIRA (Luo et al.
2026). A possible contribution is a quality / state-bytes / FLOP / latency Pareto comparison of a small,
multiply-addressable state, not a positive H2-T on its own.

## History

What was done so far, step by step, with results: [`docs/history.md`](docs/history.md); indexed in the
[atlas](docs/research/HISTORY_INDEX.md).

## First pilot (2026-12, completed): fixed-size memory vs attention

The project started with a memory question, kept here for the record. Plan v0.12 (2026-12-18):
[English chapters](docs/plan/README.md), [German original](docs/experiment-plan-v0.12.de.md),
[screening guide](docs/screening.md).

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

### Questions

1. Does local attention plus a fixed latent memory state reduce persistent context memory compared with global
   attention, at mostly the same retrieval quality (within the training length)?
2. Does a rotating spectral basis help **time-addressed** retrieval, and what does it cost for purely
   **key-addressed** retrieval without a known lag?
3. How do the variants compare with additive binding, a matrix memory with and without decay, and an established
   Legendre/LMU time memory at the same state budget?

### Setup

The first pilot is deliberately small: synthetic tasks, context 512, small models, one exclusive time window on an
NVIDIA DGX Spark (GB10). No language-model training, no adaptive latent iterations, no routing.

Two separate task arms, each with its own models, data and checkpoints:

| Arm | Task | Primary test |
|---|---|---|
| **A-K** | Key-addressed retrieval: key-value pairs, later queried by key, lag unknown | H1 (memory vs. quality), H2-K (no phase advantage expected) |
| **A-T** | Time-addressed retrieval: several writes with the same key, queried with a public offset Δ | H2-T (rotating vs. non-rotating exponential basis), Legendre comparison |

#### Hypotheses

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

#### Models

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

#### Methodological guardrails

- Hypotheses, effect measures, thresholds (±3 pp practical, equivalence [−2, +2] pp) and the multiplicity
  correction (Bonferroni over the three H2 effects) are fixed **before** training.
- Paired cluster bootstrap over sequences; three confirmation seeds; no picking of curve points, permutations,
  offsets or regularisation after seeing test results.
- Equal training budgets per configuration (screening 4M positions, a shared step-up to 10M), leakage and
  feature-parity checks, and an intervention test for offset use.
- Filter diagnostics (target gain, neighbour, cross-candidate and spacing responses) are predicted algebraically
  before training and measured on the trained models afterwards.

### Earlier A-K result: sweep and replication (2026-12-19)

Superseded; kept for the record.

The [sweep](docs/results/ak-sweep-2026-12-19/README.md) selected Delta-b10.
In the [replication](docs/results/ak-replication-2026-12-19/README.md),
it improved overall accuracy by 6.29 and 6.59 percentage points over M0
on two more initializations. Accuracy for the oldest 16 writes fell by
3.01 and 2.61 points. The intervals for strict first-query switches
allow both signs. The fits shared the same training and evaluation streams.

### Layout (pilot plan)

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

### Roadmap (pilot plan)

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
