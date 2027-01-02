# R-018 · Can a typed record improve semantic transfer inside Qwen?

**Proposal on b5d6ceb, 2027-01-01. No draw or fit.** Follow the
[recovery plan](recovery-2026-12-31.md) and [R-018](../research/ideas/r-018.md).
The first comparison is a carrier. A single conditional receiver fit is
specified below. All thresholds and budgets are proposed. Freeze this plan,
code, controller and manifests before reserving data for execution.

## Five questions from the [Atlas](../research/ATLAS.md)

1. **Goal.** G3 application and G1 reuse. Can a fixed LM act on a retrieved
   record when the queried word never appears in its receiving prompt?
2. **Capability.** The same record must yield both an exact copy and the
   right category, and reverse both answers when the record changes.
   This tests one retrieval followed by a semantic decision. Retrieval
   training, novel law discovery and general reasoning remain open.
3. **Rivals.** Hold words, placement budget, teacher, optimization and
   information fixed. Separate late steering, label priors, wrong retrieval,
   a change in vocabulary, repeated access and receiver adaptation.
4. **Cheapest decisive comparison.** Check tokenizer, masks and identity
   controls first. Compare two one-epoch fits on identical examples, then
   intervene on read sites without refitting. Pay for a third fit only on
   the registered branch.
5. **Direction.** A clear carrier gain supports a new replication with the
   receiver frozen. A LoRA-only gain prioritizes receiver plasticity. Two
   valid misses retire this carrier and rank budget. Neither warrants a
   sweep. Superior performance over explicit text has a separate bar.

## Evidence and nearest alternatives

**Measured in SLRN.** [I-006 and I-007](../research/DASHBOARD.md#i-006)
limit what a readout or forced-choice win establishes. In I-008 the
[two-turn text gate](../history.md?plain=1#L3260-L3287) failed before
latent evaluation. [Frozen latent K/V transplant](../history.md?plain=1#L3356-L3418)
copied 0/480 and solved 0/240 quartets. The token-backed diagnostic
solved 147/240. Here the source is a *trained* reconstruction from two
late taps, with a fixed record type and selective reads in the existing
single-turn format. No copied source cache or decoded middle word enters it.

[tfb2f](../adapter-stage2-trained-foldback-v2.md) scored 181/240 historically.
[I-008s](../results/i008s-2026-12-31/README.md) measured 152/240 for the
same epoch-1 weights on changed nouns, 160/240 for semantic selection
and 216/240 for TEXT-CHAIN. Category errors touched 77 of 80 epoch-12
misses. Keep [selection closed](../research/CLOSED.md). **152 is historical
context, with no paired interpretation against new items.** The paired
reference is the concurrent epoch-1 tfb2f fit. Its final bridge write is
**after block 10 at slot 44**. Block 28 and head-only interventions below
are distinct tests.

**Reported external mechanisms.** [Prefix tuning](https://arxiv.org/abs/2101.00190)
and [P-Tuning v2](https://arxiv.org/abs/2110.07602) establish continuous
and layerwise conditioning. [xRAG](https://arxiv.org/abs/2405.13792)
projects a retrieved representation into an LM. [Cache-to-Cache](https://arxiv.org/abs/2510.03215)
learns cross-model cache fusion and layer gates. [COCONUT, S-008](../research/sources/s-008.md)
refeeds hidden states. [LoRA](https://arxiv.org/abs/2106.09685) supplies
the low-rank alternative. [S-005](../research/sources/s-005.md) concerns
memory/runtime and [S-009](../research/sources/s-009.md) representation
alignment. Neither establishes semantic use. The proposed contribution
is a controlled within-model comparison of selective record access and
receiver updates with the same latent source, paired reversals and charged
retention. There is no priority claim for latent communication or K/V injection.

## Pin the inputs before exposure

Use the [I-008 protocol constants](../../slrn/adapter/stage2_trained_foldback_v2/protocol.py)
and [input code](../../slrn/adapter/stage2_trained_foldback_v2/inputs.py)
at the base commit. Offline Qwen2.5-1.5B-Instruct revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Verify all snapshot shards,
tokenizer, model state and buffers, the pinned diagnostic and RES-RECON
digests before and after each arm. Require P1. Use eval BF16 SDPA,
deterministic algorithms, highest FP32 precision, no TF32. Freeze embeddings,
norms, LM head, H1, reconstruction and teacher. The only parameter exceptions
are explicit below. Verify [configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
locally, including 28 blocks, width 1,536, 12 query and two KV heads of
width 128. Use one-based block IDs and zero-based token indices throughout.

**Seed requests, subject to collision check.** Reserve **891857** for one
shared training draw including validation, **891858** for one disjoint
evaluation draw. Leave both untouched until approval. Use 891823 solely
for synthetic smoke with different words. Bind named PCG64 streams by
SeedSequence([root,18,tag]), training tags 1 vocabulary, 2/3 arrangements,
4 validation, 5 initialization, 6 dropout, 7 shuffle, 8 LoRA initialization.
Evaluation tags 1–4 noun assignments, 5 options, 6 swaps, 7 bank bootstrap,
8 retention windows, 9 retention bootstrap, 10 novel relations. Derive and
log each Torch seed from the first 63 low bits of one stream uint64.
Use the [one-use lock](../../slrn/frozen_study.py) separately before each
generation. Freeze both model recipes, all controls, thresholds, costs and
conditional code before training. Save manifests once. Open evaluation only
after the first two fits, reload checks and continuation forecast are sealed.
Never regenerate either draw. No historical adapter load or I-008s replay.

**Training draw.** Use the tfb2f token filter and regular/irregular exclusion
rules on both [old pools](../../slrn/adapter/stage2_semantic_slot/inputs.py)
and [I-008s pools](../../slrn/i008s_inputs.py), the inventory below,
the original 80 validation words, all labels and their plurals, prompt terms,
P1 distractors and the 256 RES-RECON training words. Apply case-folded and
single-token ID exclusions before truncation. Take the first 8,000 eligible
by token ID, sort lexically and permute once. First 4,000 train. From the
remaining words exclude inflections of train, then take 80 without replacement
by tag 4 for fixed validation. Two arrangements per word, 1,000 four-word
banks each for train and 20 each for validation. Use the existing P1 distractor
rotation, bank numbering, 8,000/160 contexts and the original semantic teacher
prompt. Training and validation have no target category labels. Semantic
distillation can convey indirect category information. Require disjoint
surface forms and token IDs across train, validation and evaluation.
Freshness refers to this fit and the two earlier evaluation inventories.
Earlier training corpora and LM pretraining can contain these words.

### Fixed evaluation inventory

**Tokenizer-only check.** The pinned tokenizer.json SHA-256 is
`c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`.
Checked 120 distinct space-prefixed single tokens, Answer boundaries,
nine-token short donors and both 67-token task renders at record 700
for all 24 label orders. Index 44 carried the target. No overlap with
the old evaluation pools, old validation or Step-2 training words.
Recheck every rendered context and neutral counterpart with the real
offline chat template before fitting. SHA-256 of the UTF-8 words in row
order joined by one ASCII space, no trailing newline, is
`cf392498361d7ebfedf555206995bd25a5867d40efd2810b9469006acb727d1a`.

| Label | Thirty words in fixed order |
|---|---|
| anatomy | ankle artery bladder forearm abdomen cheek chin elbow throat forehead heart heel hip jaw kidney knee tendon lung muscle neck toe retina shoulder skull spine stomach thumb eyebrow vein wrist |
| food | spaghetti taco ham stew pie tuna mint cinnamon basil pea chili tofu sugar dough pastry toast seafood wheat bun gravy meat cucumber oats vanilla vinegar popcorn sesame salsa pancakes bean |
| occupation | attorney biologist diplomat physician vocalist translator poet illustrator publisher pharmacist politician therapist veterinarian psychologist sheriff senator novelist lecturer referee prosecutor technician drummer guitarist curator columnist interpreter tutor courier investor educator |
| building | shed bunker cabin cathedral chapel church courthouse cottage garage cinema lodge hut inn mansion monastery mosque restaurant theatre prison stadium temple warehouse casino greenhouse motel hostel villa synagogue tavern farmhouse |

**Design choice.** Replace animal and vehicle by anatomy and building to
avoid relying on ambiguous transport terms, makes or a third use of old
nouns. This changes two labels. Keep the four-way format and compare every
arm on the same panel. Score the intended senses of heart, mint, lodge,
publisher and all other words even if another reading seems plausible.
Report each label and pairing, including food versus anatomy. No score-based
filtering or lexical repair. A failed tokenizer or inventory check stops
before exposure.

Shuffle each row independently into 30 banks, one noun per label. Cycle
the three complementary pairings of four labels ten times. Randomize
physical slots and base option order independently within bank with tag 5.
Keep the same neutral receiver, number 700–729 and options for opposing
members. Use all four cyclic rotations, both tasks, both endpoints and
two pairs per bank. Thus 120 H1 queries give 960 H2 predictions. A quartet
is both endpoints correct at full-vocabulary top 1 on both tasks for the
same rotation. Eight quartets per bank, **30 paired units**. Count invalid
text intermediates as misses. Emit one unmasked greedy token. Ties and
nonfinite logits fail integrity. No forced-choice credit.

**Pre-draw scoring amendment (2027-01-01, #7474).** Project the final
normalized BF16 state against the frozen tied embedding in FP32 for every
scored prediction, including validation, text, controls and retention.
FP32 ties or nonfinite scores stop the run. Count BF16 top ties resolved
during smoke. Training losses keep their original precision. I-008 and
I-008s scored BF16 logits, so historical 181 and 152 also differ on this
axis and serve only as context.

## Three fits at most

**Shared source.** Keep the [tfb2f sender](../adapter-stage2-trained-foldback-v2.md)
unchanged. Four nine-token donors, RES-RECON at block 10 in the neutral
66-token H1 bank, slots 36/41/46/51. Read position 65 after blocks 26 and
28 before final norm. H1 never calls the head or decodes. Compute one
record per query, reuse byte-for-byte across the two tasks and four orders.
No label, order, task ID, answer or H2 suffix can enter that record.
Reuse the [FP32 dual-tap bridge](../../slrn/adapter/stage2_trained_foldback_v2/bridge.py)
with separate LayerNorms, 3,072→1,536 affine map and rank-256 residual GELU
branch. Call the output z. At H2, use the actual neutral task prefix with
`unknown` at 44. No additional tokens or sequence positions.

**B, matched tfb2f.** Write z in BF16 over position 44 of the post-10
residual. Run the entire remaining receiver. This is the protocol reference
on the new draw. Use the same training recipe below for B and C.

**C, primary hypothesis.** Separate the evolving record at slot 44 from
what the suffix may read. Initialize that slot exactly as B. Preserve
causal self-attention for the record on positions 0–44. In each block
11–28 compute the slot's native per-head pre-RoPE K and V from the current
normalized record state. Keep the receiver's native query, GQA grouping,
projection biases, scaling, mask and output projection. Supply only the
following pair at column 44 to queries **strictly after** the slot.

- In closed blocks, use the exact slot K/V of a separate neutral run.
  No prefix or suffix storage alias with the record. A prior read may
  persist in the suffix. Closing the column cannot erase that history.
- In open blocks **11 and 19**, expose one type, `word`, constant across
  all categories, tasks and arms using C. Cache frozen reference K/V for
  the literal slot `word` and for `unknown` at that block and record
  number on the identical prefix. For each of the two KV heads form
  `a = K_record + K_word − K_unknown` in FP32 before rotation. Write
  `K = a × ||K_record||₂ / ||a||₂` and `V = V_record`. Reject zero or
  nonfinite norms. Cast once to BF16, rotate K once at position 44,
  never rotate V. No free scalar, extra slot or answer-type bit. Recompute
  the record pair at the second site from the same donor trajectory.
  Thus type can change K direction while preserving native K/V norms at
  the same site. Log norms and attention mass separately from causal gains.
- Implement using the full-sequence attention pass with the suffix-visible
  column, replacing just the slot's attention output before the output
  projection with its independently computed ordinary self-read over
  0–44. Earlier queries are causal. Keep gradients through z and the
  slot trajectory. No future token sees the donor except via an open
  column or an already affected suffix state. Never replace the residual
  of the answer position in C.

**Mathematical checks.** By induction on blocks, prefix positions cannot
see 44 and slot 44 cannot see the suffix. Opening every column without
the type offset therefore implements B at fixed weights. Closing every
column implements the neutral suffix. At a single open block 28 there
is only the last attention and positionwise processing left. Compare
against an independent split-stream implementation on smoke and 16
training rows before updates. Check all-open untyped against B, all-closed
against neutral, and gradient flow at both reads by separate detach tests.
Require exact token winners, maximum absolute FP32 logit discrepancy
≤0.05 for BF16 path comparisons and relative L2 gradient discrepancy
≤0.01 against the split implementation, with nonzero finite norms.
Require bit identity for identical execution paths including closed runs
under donor swaps, cached prefixes, reordered rows and disabled adapters.
Reject a planted off-by-one mask, a duplicated rotation and a leaked
post-slot donor residual using traced addresses and tensor comparisons.

**L, conditional receiver LoRA.** Return to B's ordinary slot write.
Reduce its residual rank to 128. Apply rank-16 LoRA to H2 q_proj and
o_proj only at blocks 11–16, additive `(16/16) BA`, Kaiming-uniform A,
zero B, zero adapter dropout, no bias update and no merge. Enable it at
all H2 positions, including retention, and disable it for H1, the targets
and teacher. Save factors separately. The narrow bridge has
`5,906,176 − 128 × 4,609 = 5,316,224` parameters. Twelve pairs of
`1,536 × 16` and `16 × 1,536` add 589,824, for **5,906,048**.
B and C each have **5,906,176**. Accept within 0.01% (actual mismatch
128 or 0.00217%). Count all trainable tensors, no padding. Compare L
with LoRA disabled at the same bridge weights too. L changes capacity
allocation and the receiver together. A gain alone cannot isolate rank.

### Matched fitting and accounting

Use the original six centered FP64 ridge candidates and training-only
target at post-10 slot 44. Minimize validation copy CE on the shared B
path, smaller λ on exact ties. Freeze that one initialization for all fits,
including zero residual up-map. Reuse shared initial tensors and paired
example permutations. Use first 128 channels of the initial down-map for L.
Charge the entire ridge search to every standalone arm. No evaluation
category prompts or category targets in selection or training.

Run **epoch 1 only** (125 updates, effective batch 64) with the first
125 values of the original 1,500-step schedule, 75 warmup steps. Use
[the original loss and optimizer](../../slrn/adapter/stage2_trained_foldback_v2/experiment.py),
AdamW 0.0003, β=(0.9,0.999), decay 0.05, clip 1, bridge dropout 0.15.
Keep both differentiable H2 paths over all 18 remaining blocks with
the same cached input depth. Optimize cosine distance and relative squared
error of z against the true-word slot, plus 0.25 times copy CE and 0.25
times the semantic loss (teacher→student full-vocabulary KL at T=2,
scaled by 4, plus post-norm cosine distance). Use FP32 losses. No
checkpoint competition. Save and reload, verify logits, exact update
count, trainable names, frozen byte hashes, zero gradient on the teacher
and only allowed changes. Report the legacy validation guard (≥80/160
copies, <16/160 old-gold wrong queries, exact reorder). A weak B makes
the comparison inconclusive. A valid but weak candidate cannot deliver.

**Compute gate.** Identical contexts, sequence lengths, two forwards,
backward paths and updates. Trace actual matrix shapes including cache
generation, extra slot attention, LoRA gradients and checkpoint recompute.
Count two FLOPs per multiply-add. Include H1, semantic teacher, ridge,
validation and optimizer once per standalone fit. Report forward, backward,
attention, scalar ops, traffic, peak bytes, host time, GPU events and
synchronized wall separately. Require training FLOPs including shared
work **and** update-only FLOPs each within ±5% of B. Require steady-state
fit wall within ±25% of B on the same exclusive allocation. Check before
draw on smoke and again on full fits. No padding or silent truncation.
Record per-query latency and bytes for a single record and the full batch,
including retrieval, prompt work, caches and any emitted text. A slower
deployment path gets no speed claim.

## Controls and blind decision

**Post-draw amendment (2027-01-01, #7495, before score inspection).** Correct the erroneous NULL single-endpoint veto to the registered zero complete quartets (0/240), zero pairs complete across four rotations (0/60) and exact opposing symmetry. Single endpoints are descriptive. Resume only from the hashed evidence without a redraw.

Run all controls on the identical paired panel. B, C and any triggered L
receive the common legacy battery in [the registered order](../adapter-stage2-trained-foldback-v2.md#integrity-gates-validation-selection-verbatim-tfb1-floors-and-verdicts).

- Frozen neutral LM N, literal TEXT-H1, GOLD-H2, TEXT-CHAIN with the actual
  intermediate and invalid mask, ORACLE-U, NULL-H1, newly permuted H1
  records under fixed queries with remapped truth, WRONG-Q with opponent
  truth and original truth. Verify the eight-way byte reuse, NULL symmetry
  and all original integrity ceilings. Use the new labels and new resamples.
- C at **11 only, 19 only, 28 only, 11+19**, with one frozen C checkpoint.
  Report paired changes for 11+19 versus each single read, early versus
  middle and both versus last. Include untyped 11+19, all-open untyped,
  all-closed and type-only (neutral donor) paths. A read-site contrast
  identifies dependence of this trained model on that site. It cannot
  rank independently optimized placements.
- For each learned arm remove the record, then substitute the opposing
  member's complete record without changing the prompt. Score both original
  and replacement labels. Verify logits against the corresponding opposing
  run. Swap each C read separately too. Those mixed records are diagnostics.
  Head-only sends z directly through final norm/head as in I-008s. Also
  test the stronger cue-aware control by adding z rescaled to the neutral
  last-position residual norm immediately before final norm in H2. No
  remaining attention. Show joint and per-task results for both controls.
- Diagnostic novel relation transfer uses a fresh bijection of four labels
  to the four single-token P1 placeholders per bank. After the slot give
  the four mappings as text and an unrelated fifth mapping `shape → metal`.
  Ask for the code of the word's category. Pair each example with the same
  prompt and swapped record. Recompute identical text and frozen controls.
  Report both endpoints and literal text ceiling by bank. No training on
  codes, no branch choice or primary credit from this separate test.

### Unrelated language is a gate

Stage offline UTF-8 bytes from `https://www.gutenberg.org/cache/epub/N/pgN.txt`
with the same numeric N twice. **Input checks, SHA-256 of raw bytes**.

| Book | Digest |
|---|---|
| [1342](https://www.gutenberg.org/ebooks/1342) | `db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883` |
| [1661](https://www.gutenberg.org/ebooks/1661) | `8417d4bcf8c291e91523e0c54b1e968a997070e3259673a86e7563b2faff8070` |
| [11](https://www.gutenberg.org/ebooks/11) | `000e2fb0cf1059f6ae6fd45269c4ea1c878f98ba5f4360f7d21abff2dd172b09` |
| [2701](https://www.gutenberg.org/ebooks/2701) | `b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d` |

Verify bytes before the training draw. Strip through the unique START
marker line and from the END marker line, join splitlines with LF, encode
without chat or special tokens. Skip the first 2,048 tokens. Sample 32
disjoint full 128-token chunks per book from a fixed nonoverlapping grid
without replacement. Score 127 next-token positions each. No records,
task wrappers or teacher updates. Compare frozen logits to deployment
with no record, **keeping L active**. B and C require exact bypass identity.
Also require exact identity on disabling L. With L on, require paired
upper bounds ≤0.02 nats/token NLL increase and ≤1 percentage point top-1
accuracy loss, and mean frozen-to-active KL ≤0.02 nats. Report per book,
token disagreement and worst chunk. Use 200,000 paired within-book chunk
resamples and equal book weights. These are narrow prose safeguards.

### Exact trigger and conclusions

Compute 200,000 paired whole-bank bootstrap draws, 30 banks with replacement
per draw. Share indices across every arm, rotation and contrast. Use
empirical inverse-CDF quantiles. Report conventional 95% intervals.
For the two possible opportunities use **0.0125 lower and 0.9875 upper**
endpoints in the gates below, including retention. This splits a one-sided
0.025 budget across the pre-fixed fits. All tests within an opportunity
are conjunctive. Report wins, losses and ties on the original rows. This
is conditional evidence on one fit and one panel.

A candidate **delivers** only if all of these hold.

1. Clear validation, compute, integrity and retention. Meet the legacy
   PASS floors with the above bounds. Copy and category lower bounds
   each ≥80%, joint and PERM-H1 joint each ≥70%, paired joint lower
   bound versus TEXT-CHAIN strictly above −15 pp, exact WRONG-Q reorder
   and fewer than 12/240 original-gold WRONG-Q quartets correct.
2. Gain **at least 12 net quartets** (5 pp) over B with paired joint
   lower bound strictly positive. Improve category by at least 12/480
   net with positive paired lower bound. Paired copy lower bound ≥−2 pp.
   Let M be missed quartets and E those misses containing any category
   error. Fail for persistent category dominance if **E ≥36 and 4E ≥3M**.
   A handful of remaining errors alone cannot trigger the second fit.
3. Joint lower bound of the paired gain over N, record absent and each
   head-only control strictly positive. Swapped-to-new-target joint lower
   bound ≥70%, old-target <12/240. For C also require positive paired
   gain over block 28 alone and type-only. Report the untyped contrast.
   Claim a type benefit or repeat benefit only descriptively unless
   independently confirmed.

**Order matters.** Invalid shared data, broken controls, nonfinite states,
resource failure, leakage or parity failure give UNRESOLVED. Stop with
receipts. If C delivers, stop and omit L. On a valid efficacy, validation
or retention miss by C, run L automatically once at its precommitted
configuration. A blind controller releases only that bit. The fitter
can read only the original training and validation artifacts. Hash its
reloaded weights before the evaluator reopens the *saved* panel. No human
review of scores between arms. No new draw, rewritten task, fallback epoch
or hyperparameter rescue. Compare L against the same B with the same rules.
If L misses, close both variants. A win is scoped improvement over the
matched latent reference. **Promotion over explicit text** additionally
requires a strictly positive paired joint lower bound versus TEXT-CHAIN,
then independent replication. This plan grants no replication draw.

## Feasibility and stop

**Pre-draw accounting amendment (2027-01-01, #7481).** On the integrated
GB10, gate the host on peak sampled process PSS at every guard including
update boundaries. Record peak RSS separately as a diagnostic. Keep the
16 GB host and 32 GB device ceilings and also gate their sum at 48 GB.
Apply the same 25% forecast margin. Never subtract an allocator peak
from an unrelated RSS sample.

**Planning estimates.** CPU intake and audit 10–20 min total. Exclusive
dispatcher GB10, 90–150 min total including smoke and the possible L,
16 GB host and request 32 GB device (24 GB only if projected to fit).
I-008s used about 1,720 s and 16.50 GB allocated for a different full
trajectory. Do not extrapolate it as one twelfth for these jobs.

- Before loading real inputs, inventory parameter, optimizer, gradient,
  workspace, cache, full-vocabulary logit and checkpoint bytes. Keep
  one fit live. Stream logits and retention chunks. Hash all staged assets.
  Budget 10 GPU min smoke, 15 shared preparation, 20 per fit, 25 controls
  and evaluation including L, 10 audit. These 120 min estimates with 25%
  headroom reach the 150 min ceiling.
- On 891823 use synthetic disjoint records of the actual lengths and
  vocabulary shape. Exercise all three backward paths, teacher, ridge,
  reload, attention identities, masks, retention, full control batch
  and writer. Two warmups then ten synchronized full updates per fit.
  Try microbatch 64, then 32, 16, 8 in that order on smoke only, using
  the largest common feasible one with exact accumulation to 64.
  Pre-screen by live bytes before allocating. A failed runtime or
  unverified gradient stops. Verify the LoRA-off and no-record cases.
- Forecast each phase from measured setup plus p90 service time multiplied
  by its full count, including both H2 paths, 125 updates per fit, all
  controls, transfer, synchronization and independent recount. Add 25%
  to remaining time and peak measured host PSS and device usage including
  context, reserved memory and projected full caches. Recheck actual
  elapsed plus remaining worst branch before **each** draw. Do not draw
  on a failed forecast. Preserve partial evidence and stop on cap breach.
  Do not omit L's budget on an expectation of carrier success.
- Keep environment and file hashes, stream manifests, exposure events,
  prompts and token IDs, weights, validation, loss and cost curves,
  interventions, raw predictions with gold IDs, logit digests, retention
  deltas, all resample indices, blind branch receipt and per-bank tables.
  Independently recount controls, gate and branch from disk before release.
