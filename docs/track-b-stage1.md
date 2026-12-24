# Track B stage 1 · Does the next address use the first read?

Proposed first native experiment on SLRN main `659c36d`. Run only after
Exit 2b, both recounts and its CPU diagnostics close. The synthetic pilot
has separate data, seeds and outputs. No adapter checkpoint enters it.

## Research question and order

Build an attention-free system from scratch with persistent memory M
and a fast, transient state s. Read rₖ = Read(M, sₖ, relationₖ), update
sₖ₊₁ = Φ(sₖ, rₖ, x), then decode after K steps. The initial symbol x enters
through s₀. Train the memory interface, Φ and decoder jointly on final
answers. Keep the system below one million parameters. Stage 1 asks
whether changing the address based on a previous read helps at identical
read count. A pass establishes a useful assay for comparing Φ. It cannot
establish a spectral advantage.

The [native history](history.md) records 92.71% M0 vs 25.45% D0 at 16 far
writes with calibrated gains. D1 stayed near chance even in isolation.
The [64-write comparison](results/ak-load-split-2026-12-20/README.md)
found b10 up 3.71 points overall and down 2.05 on the oldest quarter.
Half subtraction and static channel splits traded one error for another.
The current delta implementation already skips filler. A separate
selective-write study would need competing real writes, observable
reliability cues, equal admission rates, missed overwrites and old-key
retention. Leave that out of the first comparison. External SpinorFlow
claims are unverified and set no thresholds here.

## Fixed pair

Both arms train independently from identical weights and in identical
example order. B0 uses the first updated state to form the second query.
B0-cut trains from the start with s₀ supplying that address. Both use s₁
in the second cell and both know the requested second relation. Nothing
else changes. A test-time cut on trained B0 measures reliance on the
path. It cannot replace the separately trained control.

| Active component | Shape | Scalars |
| --- | --- | ---: |
| E symbol embeddings | 8 × 32 | 256 |
| A relation projections | 3 × 32 × 32 | 3,072 |
| V values | 8 × 16 | 128 |
| U recurrence, W read input, one shared bias | 32 × 32 + 16 × 32 + 32 | 1,568 |
| ReLU output head, both biases | 33 → 32 → 8 | 1,352 |
| Total per arm | FP32 | 6,376 |

Use unit(v) = v / max(‖v‖₂, 10⁻⁶). For each write (r, x, y), add
unit(E[x] Aᵣ)ᵀ tanh(V[y])/4 to the zero-initialized 32 × 16 matrix.
Use one batched matrix product for the sum. Check the result and
gradients against chronological updates. One frozen snapshot costs 2,048
bytes per bank. Each s costs 128 bytes per request, 512 for four in
parallel. Projections, read vectors, input IDs, optimizer buffers, training
activations and diagnostic copies are additional allocations. No attention,
residual access to facts, vocabulary feedback, cross-request state,
implicit commits or history cache. Reset the workspace for each query.

At each step q = unit(s Aᵣ), r = q M, s′ = tanh(U s + W r + b).
The cut substitutes s₀ only in q at the second step. Append a single
public operation bit to the final state before decoding. The XOR task
therefore tests a **head-only** transform. Stage 1 uses a plain tanh cell.
A learned gate is the first later change to Φ. See
[`Reader`](../slrn/track_b.py) for the initial scales. A single
[`linear`](../slrn/matrix_state.py) convention is shared with the pilot.

## Public events and scoring

Each independent bank has three random functions on eight symbols. Draw
all 24 values independently, uniformly with replacement. Shuffle all 24
unique writes. Sample two distinct keys for direct recall, another for
XOR with 1, and one x with a uniform ordered permutation F,G,H of the
relations for G(F(x)). Shuffle the four request slots. Only written keys
and values enter M. The reader receives start keys, the public task
schedule and required relation IDs. Never feed an oracle intermediate
into training or the primary pass. Each direct and XOR request takes
one step, each composition two. No intermediate losses.

[`data/track_b.py`](../data/track_b.py) generates packed events and
replays the answers with an independent dictionary. The tests also check
all direct bindings against the existing A-K oracle. Reject any repeated
bank contents across training, evaluation and its three separate edit
sets, even under reordered writes. Use the same query order for both
arms. A tie for maximum logit is a miss. Report top-1 hits, denominators,
accuracy and full eight-class NLL. All rates in JSON are fractions.

- **Interventions.** Change F(x) by a random nonzero shift modulo 8.
  Keep all pairs. Report the fraction where both answers are correct,
  then restrict the strict switch denominator to changed answers.
  Separately edit G(F(x)) at its source or an unused H key. Count both
  correct on the former and any predicted argmax flip on the latter.
- **Address mediation.** Transplant the twin first state only as the
  source of q₂. Keep the original bank and original residual s₁.
  Score original-correct AND transplant-correct against the new answer.
  Repeat in reverse using the twin bank and residual. Use all changed
  pairs for each denominator. Replay the same address and a source from
  another bank as controls. The trained cut must be invariant to swaps.
- **Other controls.** Zero the snapshot, then separately roll the full
  batch of banks by one under unchanged prompts. Independent no-memory
  chance is 12.5%. Report two-hop accuracy separately on F(x) = x
  and F(x) ≠ x, and by age quartile for each write (1 is newest).
  The trained cut can read mixtures. For instance, a shared key per
  relation can expose its histogram in one read. There is no 23.44%
  point-lookup ceiling for this control.
- **Locate errors.** Contrast isolated first write, full first lookup,
  direct G at true F(x), two explicit discrete calls and forcing only
  the second address to use E[F(x)]. For the untrained third hop
  H(G(F(x))) force only its final address in a separate replay.
  Compare projected s₁/s₂ cosines to the corresponding true-symbol
  addresses alongside forced accuracy and actual address cosines.
  The cut always addresses from s₀ beyond hop one. Training never
  requires s₂ to address a third fact.
- **Stability.** Check one read reused for both updates against two
  reads. Hold the final read fixed for 1, 2, 4 and 8 final cell updates
  including the original. Record accuracy, flips, RMS pair distances,
  covariance effective rank and RMS divergence after a 1% relative
  norm perturbation to s₂. This is separate from semantic depth.
  Confirm the bank is unchanged. Check identity across 72 idle events
  at depths two and three. For M0 this is a structural invariant.
  Neither stable loops nor longer empty gaps imply better capacity.

## Decision fixed before the screen

Use one paired seed and 4,096 new evaluation banks, one two-hop request
per bank. Compute B0 minus trained B0-cut on these same requests. Use
10,000 paired whole-bank bootstrap draws, NumPy PCG64, two-sided
2.5/97.5 percentiles with linear interpolation. This interval conditions
on the two fitted models. Other breakdowns are descriptive.

An oracle, split, numerical, snapshot, reload or file integrity error
stops the run. Reject incomplete results. An intact run with zero or
shuffled accuracy above 15% for any task in either arm is `invalid`.
Otherwise `screen_pass` requires all of the following.

| B0 measure | Required |
| --- | ---: |
| Direct / head-only XOR / two-hop | ≥95% / ≥90% / ≥85% |
| Strict F edit switches on changed answers | ≥75% |
| Unused-key flips | ≤5% |
| Address intervention joint success in each direction | ≥70% |
| Two-hop gain over trained cut | ≥5 points and lower 95% bound >0 |
| Change under inference cut | Strict accuracy drop |

Otherwise report `screen_miss`. Diagnose direct failures using one
write vs all writes. If direct works but forced addressing rescues
composition, investigate the address update. If both arms reach ceiling,
change the task. If the causal edits fail, abandon the claim of mediated
retrieval. A pass warrants two **new** paired replications with consistent
sign before expanding. No automatic follow-on fit, hyperparameter search
or language modeling.

## Execution and audit

Run from the source root with the repository's Python 3.12 environment.
Set PIN to the reviewed digest and OUT to a fresh directory outside the
checkout for each command that creates a run. Keep earlier attempts.
The pin includes this registration and the implementation. Use the
printed report digest from the producing log for verification.

```sh
python -B -m pytest -q tests/test_track_b.py
python -B -m slrn.track_b_run pin
python -B -m slrn.track_b_run smoke --out "$OUT/smoke" --source-sha256 "$PIN"
python -B -m slrn.track_b_run probe --out "$OUT/probe" --source-sha256 "$PIN"
# Review parity, throughput and receipts before scheduling the pair.
python -B -m slrn.track_b_run screen --out "$OUT/screen" --source-sha256 "$PIN"
python -B -m slrn.track_b_run verify --out "$OUT/screen" --report-sha256 "$REPORT_SHA"
```

| Mode | Device | Updates × banks per arm | Eval banks | Seed base |
| --- | --- | --- | ---: | ---: |
| smoke | CPU | 4 × 8 | 64 | 508000 |
| probe | GB10 | 32 × 64 | 256 | 508100 |
| screen | GB10 | 1,024 × 64 | 4,096 | 508200 |

Add offsets 0 through 4 for CPU initialization, training banks, eval
banks, perturbation and bootstrap respectively. Only screen can issue
a research verdict. Smoke and probe are disposable diagnostics. Fixed
FP32, deterministic algorithms, mean CE over 256 answers per screen
update, AdamW (0.003, β = 0.9/0.999, ε = 1e−8, weight decay 0.01 on
all parameters), clip gradient norm at 1, no schedule. Each fit sees
1,572,864 writes and 262,144 supervised answers. Train sequentially.
Reload both final checkpoints before scoring, no validation selection.

For batch 64 the forward dense products per bank cost 384 multiply-adds
for a shared key table, 12,288 for writing, 5 × (1,024 + 512 + 1,536)
for addresses, reads and updates, and 4 × 1,312 for decoding. Total
33,280 multiply-adds or 66,560 FLOPs per bank, equal in both arms.
This excludes normalization, gathers, nonlinearities, backward and
optimizer work. Report the observed fit and replay times separately,
peak allocation, and two-hop correct answers per replay second including
controls. The latter is a diagnostic throughput measure. A GB10
[prior run](results/ak-capacity-2026-12-20/README.md) took 20–21 s per
977 M0 updates on a different architecture. At an assumed 10–50 ms
per step plus checks, plan for roughly 1.5–5 GB10 minutes for the
first pair. Replace this range with probe measurements. Record all GPU
minutes including preflight and interrupted jobs using dispatcher logs.

Watch stdout and `progress.jsonl`. Archive the whole directory and log.
`plan.json` pins inputs, software and sources. `banks.npz` holds the
evaluation events. Each arm saves final weights, training trace, raw
logits and diagnostic states in pickle-free NPZ. `fits.json` holds
timings and digests. `scores.json` contains the repeated disk recount.
`report.json` seals the files. An interrupted attempt or missing final
report has no verdict. Offline verify checks the external report digest,
regenerates both data streams, checks seals, and recounts the array
evidence. Floating summaries allow 1e−10 relative and 1e−12 absolute
roundoff across hosts. Decisions and counts must agree exactly. This
does not rerun training or inference.

## Paired replications after the original screen

Registered after the initial screen at `00c3098` and before either new
fit. Use the same architecture, schedule, sample counts, controls,
bootstrap, nine checks and verdict for each pair. The replication ID
selects a fresh seed base for all five streams.

| Screen setting | CPU init | Train | Eval | Perturbation | Bootstrap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, flag omitted | 508200 | 508201 | 508202 | 508203 | 508204 |
| `--replication 1` | 508300 | 508301 | 508302 | 508303 | 508304 |
| `--replication 2` | 508400 | 508401 | 508402 | 508403 | 508404 |

A new output path alone repeats the original seed. Generate independent
splits per pair and share them within the pair. Report each verdict and
paired interval separately. Consistent direction requires a positive
B0 minus trained B0-cut two-hop gain on both new valid pairs. Report any
other failed gate even when the sign agrees. Keep every attempt and
avoid seed substitution. These replicates test adaptive addressing on
the registered task. The next comparison needs headroom on a new task.

Run the two commands sequentially with the new reviewed source pin.
Supply the two printed report digests for verification.

```sh
python -B -m slrn.track_b_run screen --replication 1 --out "$OUT/r1" --source-sha256 "$PIN"
python -B -m slrn.track_b_run screen --replication 2 --out "$OUT/r2" --source-sha256 "$PIN"
python -B -m slrn.track_b_run verify --replication 1 --out "$OUT/r1" --report-sha256 "$REPORT_R1"
python -B -m slrn.track_b_run verify --replication 2 --out "$OUT/r2" --report-sha256 "$REPORT_R2"
```

The verifier reconstructs the protocol from the sealed ID. Supplying
the ID to `verify` also checks it against the requested run. Starting
with this revision, every mode that fits models seals `B0-initial.npz`
and `B0-cut-initial.npz` immediately before each fit. Both must match
the common tensor fingerprint in the plan and fit receipts. These
files allow exact reload across hosts even when local seeded CPU
initialization differs at the bit level. Verify the original 11-file
probe and screen with their producing revision `00c3098`. This revision
expects 13 sealed files.

## Later questions, one change at a time

| Axis | Next controlled comparison | Evidence needed |
| --- | --- | --- |
| Persistent M | With qualified Φ, compare M0, paired-row decay and the same decay plus SLRN rotation ([M1](plan/02-design-and-architecture.md)). | This is static-gap robustness. For temporal benefit use a separate latest-write task with controlled age, edits and old-key survival. |
| Fast Φ | Hold the memory interface fixed. Start with a real gated recurrent cell, then test coupled spectral, SU(2)/geometric, bounded LLG-like rotation and conservative plus dissipative mixtures in separate comparisons. | Compare each against the simpler real operator at matched state, parameters and compute. Separate radial bounding, real coupling, damping and precession. Retain only replicated functional gains. |
| Task ladder | Associative recall → multi-hop retrieval → modular expression evaluation → state tracking. | Require actual repeated computation with headroom before changing Φ. Sweep K at fixed read count and separately vary semantic depth. Train at short depths and test larger K and unseen depths. |
| External benchmark | Small causal attention model with the same public events, matched trainable parameters, examples and compute. | Report full context/cache bytes, FLOPs and correct answers per second. If matching is infeasible, show cost frontiers and withhold attribution. |

Only the first M0 pair is in this runner. The external attention baseline
stays outside the native architecture.
