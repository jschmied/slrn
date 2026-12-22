# Stage 2 · Can a frozen backbone use a late memory signal?

Base `669af7f`. One development screen. The [load study](adapter-p3-load.md)
found correct clean slot selection on all 5120 questions with explicit
BF16 KV, yet many answers still missed. Hold retrieval fixed to isolate
what the last blocks do with a retrieved value. All result tables include
the frozen KV reference. Report its actual slot accuracy on these draws.

## Cost before execution

Budget 4–13 GB10 minutes including shared initialization, checks and
feature extraction (1–4), A (0.1–0.5), B (0.3–1), C (2.3–7 including
about 1.2M teacher positions at an assumed 3.5–10k/s), and the KV
reference (0.1–0.5). These are estimates. One offline process, 1200 s
hard wall including startup. Require 1 GiB free disk. Before the screen,
time a training batch through the teacher and each disposable update,
verify stock-hook equivalence, reset, measure peak CUDA memory and
project remaining seconds. Stop if the estimate with 25% margin exceeds
the remaining budget. Save preflight and interruption records. No sweep,
adaptive checkpoint choice, continuation or automatic reruns.

## One frozen input path

Use the pinned Qwen2.5-1.5B-Instruct from Stage 1, eval BF16, SDPA.
Keep the P3 COMMON value head and centering, isolated pre-value address
encoder and all 16 explicit BF16 key/value pairs (8192 bytes/history).
Search by FP32 dot product and first maximum. Recompute the complete
causal write on edits and wrong assignments. A suffix sees only its own
tokens and positions plus one retrieved 128-vector at its delimiter.
No true slot enters retrieval. No teacher at inference.

Use revision 6 exact stems, both foils, 512-position gap without gap
compute, eight isolated questions and one changed fact. Draw 512 ordered
seed-61 train histories, 64 seed-60 train-pool calibration histories
and 256 **fresh** dev histories with the dev pool and per-index RNG
`slrn-s2/85/dev/{i}`. Check disjoint histories against Stage 1 and
the P3 load anchor. Shuffle dev once with seed 86. Keep adjacent pairs
intact for donors and inference. Pin the case and isolated writer
digests. Test and confirmation stay sealed.

- **KV** uses the frozen Stage 1 COMMON-H2 projection, 236 prior
  updates and zero new parameters or updates. It benchmarks the complete
  retrieval and answer path. Its prior budget differs from this screen.
- **A** fits the Stage 1 H2 linear bridge after final RMSNorm, with
  the frozen COMMON-H2 scale. Use full-vocabulary cross-entropy (CE).
- **B** inserts the same linear map after block 26 of 28, before the
  last two frozen blocks. Match A's initial delta/residual norm ratio
  locally on calibration delimiters. Freeze that scalar. Use CE.
- **C** starts identically to B. Add mean (1 − cosine similarity)
  with weight 1 to CE. Compare post-final-RMSNorm delimiter vectors in
  FP32. Teacher inputs concatenate each original training write and
  one question, jump the gap in position IDs, and end before the answer.
  Use the same frozen backbone without injection. Cache detached targets
  only for these training examples. Report CE and alignment separately.

Each fit has 196608 trainable FP32 entries, initialized from the first
128 columns of block 15's attention output projection. Apply the delta
once in BF16. Reset model-independent seed 61 and AdamW (0.9, 0.999,
epsilon 1e-8, matrix decay 0.01) per arm. Use two identical ordered passes
of 32 batches × 16 histories, 8192 labels per fit. LR at zero-based
step i is 0.0005 × (1 + cos(π i / 64)). Training tokens and steps match,
with C's additional frozen teacher work accounted separately.

## Readout and decision

Record stepwise CE, gradient norm and LR. Score dev full-vocabulary
top-1 and CE at 0 and every eight steps through 64, repeating the fixed KV row. At 64
also score the edited write and four substitutions against original gold.
Wrong memory deranges value tokens before writing. Shuffled memory
rotates the stored values by one slot with keys fixed. Zero removes the
signal. Other-history swaps complete adjacent banks before lookup.
Check zero matches bypass. Keep raw target IDs, assigned labels, slot
indices, predictions and losses. Strict means both old and new targets
correct on the changed query. For each side in **write order** count all
unedited flips and originally correct answers lost, with denominators.

Use 100000 shared paired bootstrap draws of 128 whole history pairs
(seed 65). Report two-sided descriptive 95% intervals for clean accuracy
and strict edit differences B−A, C−A, C−B and A/B/C−KV. The decision
uses final clean accuracy only. For each of B−A, C−A and C−B
require a positive clean lower bound and an upper bound below +1 pp
on the same contrast under **each** substitution. The 1 pp tolerance
defines disappearance of a material gain. Non-significance alone is
insufficient. Also require positive clean minus substitution lower
bounds for B and C for all four controls. Use 23 one-sided bounds at
0.05/23 each (3 clean, 12 substituted, 8 within-arm). Include control
scores for A and KV as well.

If all pass, propose multi-fact reasoning and paraphrased questions.
If every point estimate clears its threshold but a bound touches or
crosses it, mark borderline and propose one new seed at the same
horizon before deciding. Otherwise localize loss during write, carry
or read-out before more training. No follow-up is automatic. A failed
integrity check invalidates the screen. Report interval endpoints and
distance to threshold. A bound that straddles the threshold leaves
that difference unresolved. With 128 paired clusters the uncertainty
depends on discordance, and a single seed cannot establish between-fit
reproducibility. No compression, rotation or alternative memory algebra.
