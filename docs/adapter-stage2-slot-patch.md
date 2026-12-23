# Stage 2 · S1 · Can later instructions use one patched word position?

Register on `61e1b20f0d1f0ebd78990a42d3b16b14ac0faa88` before drawing the
panel, coding the experiment or scoring. Run after the held-out value
and tiled writer studies. Their scores do not select prompts or sites.

The [equality pilot](adapter-stage2-composition.md) stopped at its text
reference. Here we first ask whether frozen Qwen can answer two different
questions about the same word. Then we give it just one residual vector
from the factual prompt at the word position. Can later tokens still use
the word when the instruction changes? Test both depths even if one works.

A success establishes a route through existing positions and later
frozen blocks on a spelling task. It gives no evidence yet for a learned
reader, general reasoning, novel vocabulary, or inserting new attention
rows. The [replicated KV reference](adapter-stage2-replication.md) used
hard external lookup followed by a head-side projection.

## Lock the inputs

One offline GB10, Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Verify every
`stage0.PINS["1.5"]` file by size and SHA256. Use the same frozen BF16
SDPA path as the [text probes](adapter-stage2-decomposition.md), eval,
no gradients, no cache, no sampling. Pin Torch 2.15.0+cu132,
Transformers 4.57.3, tokenizers 0.22.1 and safetensors 0.7.0. Require
28 blocks, width 1536 and the bare-model fingerprint
`f148f39a30cf652d3f348b9aa3f3e2b4217fc7add1d357801f38014f5e15faa3`
before and after, using `stage2_composition.experiment.fingerprint(model, {}, {})`.
Inputs are the pinned snapshot, source and this registration. No prior
prediction, fitted parameter, bank, teacher, training, prompt search,
test or confirmation split. Use a fresh private output directory.

Use `slrn/adapter/values.txt` SHA256
`b99f7ccef88dda49b3da980ba9483c8ef02ac717e7883a69e53e1a3c8af548b7`.
The static vocabulary and tokenizer boundaries were inspected before
registration. No model outputs were used. This is a standalone development
panel with one numeric record identifier per background and no R6
histories. It neither consumes nor extends the historical key-set ledger.

1. Require 512 distinct lowercase ASCII words and distinct space-prefixed
   single IDs. Keep words whose first and last letters differ. In order
   of lengths 4, 5 and 6 form pools in file order. Expect 162, 132 and
   97 eligible words. Shuffle each once with Python `random.Random`
   seeds 160, 161 and 162 respectively.
2. Within each pool take its first remaining word and the first later
   word such that the four first and last letters are distinct. Remove
   both, retaining their order as A and B. Stop at 56, 42 and 30 pairs
   respectively. A missing partner is an invalid draw. No substitutions.
3. Concatenate in that order. Use one `Random(163)` to shuffle the 128
   pairs once, then in shuffled order reverse a pair if the next
   `rng.randrange(2)` is 1. Assign decimal record number 100 + i for
   zero-based pair index i. Count 256 distinct words used exactly once
   each. No model-guided exclusions. Publish no raw prompts externally.

Within each record use A first, A last, B first, B last in that order.
Each word is probed under both instructions. The four targets are distinct
within a record. Report letter counts by instruction and length. Letter
frequencies need not be uniform. The unit for uncertainty is one record
with its word pair and both instructions intact.

## Exact prompt

Use the Qwen chat template with `continue_final_message=True`, no added
special tokens, LF separators, no leading indentation or trailing LF.
The system message is

    Read the record. Reply with exactly one lowercase letter.

The user message is

    Record {number}
    Word: {word}.
    What is the {instruction} letter of this word?

Continue the assistant message at `Answer:` with no trailing space.
Use literal lowercase `first` and `last`. The neutral receiver replaces
the single space-prefixed word token with ` unknown` (9788). Its own
spelling may bias responses. It provides the same receiver for both
donors within each instruction. Score it against both intended answers.
The model sees neither a list of options nor any appended answer.

Check the full template against the literal envelope used by
`stage2_decomposition.inputs.prompt`. Require a common unpadded width,
start position zero and increasing unit positions. Locate slot s by
the boundary after `Word:`. The true and neutral IDs differ only at s.
Changing instruction changes exactly one later ID (1156 to 1537).
All tokens through s are identical across instructions for a given word.
Appending a space and any letter a–z must extend the unchanged prompt
by one distinct token. Obtain gold from the first or last ASCII character,
then independently parse and check the rendered input and appended ID.
Seal prompts, IDs, positions, ends, slot indices, word indices, golds,
neutral mapping, batch order and file hashes before model evaluation.
Require 512 distinct true strings and 256 distinct neutral strings, each
neutral string used exactly twice. No answer suffix enters a forward.

## What changes at the boundary

Use eight fixed batches of 16 consecutive records × four rows. Match
the exact 64-row shape and ordering across arms. Use causal
`s1_model.blocks`, final RMSNorm and the frozen head at the last real
token. Take logits in FP32 for scoring. Cache no past keys or values.

First run the unmodified true text T and neutral N. Retain their BF16
residuals immediately after one-based blocks 14 and 26, before the next
input norm. Boundary 0 means the embedding output. At every boundary
check that changing the later instruction leaves the entire prefix
through s bit-identical, and changing the word leaves the prefix
strictly before s bit-identical. Require duplicated neutral rows to agree.
A causality or execution mismatch invalidates the run.

* **P14 and P26.** For depth d clone the whole neutral residual at d.
  Replace just position s with the corresponding true word's residual
  at s. Use the donor from the first-instruction row for both instructions
  after checking prefix equality. Retain the receiver's instruction.
  Recompute **all positions** through blocks d+1 to 28 (14 or 2 blocks).
  Begin both arms independently from N. No other donor position, attention
  tensor, future state, answer or label enters the continuation.
* **Positive control P0.** Replace only the neutral word embedding from
  T and run all blocks. Require bitwise equality to T's full logits.
* **Identity controls.** Use the same replacement and continuation
  machinery with N into N and T into T at 14 and 26. Require bitwise
  equality to each unmodified arm's full logits. Verify off-slot bytes
  unchanged and inserted bytes equal the source at every patch.
* **Counterfactual.** Within each instruction, switching donors A ↔ B
  keeps every receiver byte fixed. The two endpoints are already in the
  grid. Count both-correct pairs and score each endpoint against the other
  donor's target as a wrong-donor check. Do not count the same intervention
  twice. Switching the instruction holds the donor vector fixed.

Complete and seal the text and neutral screen first. On a valid text
miss stop before the patch arms. On a pass run all controls and both
sites, without selecting a winner in between. Use only the neutral
receiver for later token positions at the patch boundary.

## Outcomes and gates

Full-vocabulary next-token top-1 is primary, with exact ties resolved
by lowest token ID. No case folding, offset fitting or forced rescue.
For T, N and each completed patch site give the following.

- Correct out of 512, by instruction out of 256, by A/B and length,
  and complete quartets out of 128. Count a quartet only if all four
  answers are correct. A predictor that ignores either factor can
  answer at most half the rows and zero complete quartets.
- Both endpoints correct, changed predictions and wrong-target hits
  for donor changes within each instruction and instruction changes
  within each donor role (128 pairs per stratum). Give their full
  joint hit tables. Report responses matching the neutral word's own
  spelling and the opposite endpoint of the same word.
- Gold NLL, margin over the strongest other token, tie counts, answer
  mass on the 26 permitted tokens, and forced lowercase-letter accuracy
  from those logits. These diagnose spelling and response format.
  Report paired P14 minus P26 and patch minus T differences, with
  two-sided descriptive 95% intervals. Give overlap of all-four wins
  and losses. No depth-superiority claim or assumed text upper bound.

For each of T, P14 and P26 use the same five requirements. Use 100,000
paired bootstrap draws of 128 whole records with replacement. Generate
one shared index matrix with NumPy `Generator(PCG64(164))` and draw
`integers(0, 128, size=(100000,128), dtype=int64)`. For each rate average within
record before averaging sampled records. Compute paired differences
inside the same draws. Use linear quantiles and unrounded proportions.
Use the lower quantile 0.05/15 for all fifteen one-sided checks, even
on an early stop. Require all five lower bounds for a pass at that arm.

| Metric | Required lower bound |
| --- | ---: |
| First letter accuracy | ≥ 0.80 |
| Last letter accuracy | ≥ 0.80 |
| All four correct | ≥ 0.50 |
| First letter accuracy minus N first | > 0 |
| Last letter accuracy minus N last | > 0 |

These are operational screen thresholds on this development panel.
The bootstrap describes sensitivity to the sampled record mix. It
does not account for all possible vocabularies, prompts or models.
A patch passing these floors is sufficient to nominate that site.
Relative superiority over block 26 is a separate question.

## Evidence and interpretation

Record the plan, source and manifest SHA256s, base, runtime, device,
snapshot, starting and ending state, timing and memory peaks. Store
per-batch input and full-logit digests, raw BF16 word-slot vectors for
T and N at each tested depth, pre/post patch and off-slot digests,
donor indices, prefix equality checks and full-logit control checks.
Preserve per-row full top ID and logit, tie count, strongest non-gold
ID and logit, 26 letter logits, gold, log-sum-exp, NLL, margins and
forced outcome. Keep raw paired rows, all counts, bounds, gate failures
and stop reason. Independently rebuild the manifest, check transformations,
recount from saved rows and reconcile the decision before completion.

One offline invocation. Estimate 2–6 minutes with a 600 s hard parent
wall including staging, checks, scoring and sealing. Log progress per
batch. Keep partial evidence on expiry or error. Hash linked outputs,
record completion and report digests, and return the private output,
stdout, stderr and exit code. Any broken invariant, nonfinite value,
missing required arm or incomplete receipt means invalid or interrupted,
never a scientific miss. Mark unrun sites explicitly on a text stop.

- **Text misses.** Review the task and format first. The model's ability
  to use an injected value remains untested.
- **Text passes, both patches miss.** Review slot placement and the
  distributed text path, then consider real attention rows. A late
  replacement cannot restore earlier propagation to other positions.
- **One or both patches pass.** Report exactly which sites qualify for
  follow-up. Propose matched copy-only fits with transforms withheld.
  No fitting, additional prompts, scale changes or automatic next run
  are part of S1.
