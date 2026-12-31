# I-034e · Frozen paired sensitivity study of the X4-R distractor failure

**Frozen CPU diagnostic, no training.** Owner steering 2026-12-31 ("SLRN Research Steering — X4-R and X5 L-orth", P1 Stage
A; GB10 ledger GO.md). Scope cleared #6894, #6898. Atlas: R-030, R-011, R-012, S-026, I-034, I-034c, I-034d. The I-034
verdict, the I-034b hold, the I-034c results and the running I-034d stand; nothing here trains or changes a status.

## Question

[Measured, I-034c] On binding contexts whose untouched query is forced by the seven direct records on the query operation
(the "line"), replacing the three two-operation words by equivalent direct records restored the untouched query (0/32 ->
32/32 on 891691, 5/32 -> 30.5/32 on 891692 at 13 records). Which input properties carry that sensitivity: the composed format
itself, key overlap with the query, the number of visible records, slot position, or word count; and how do the model's
outputs change (value rank, abstention, wrong commits)? This is a **paired sensitivity study**: it reports which input
changes move the outputs, and it does not assign causal failure labels (selection / binding / readout). Attention and
hidden-state similarity are descriptive only; any item may be "mixed" or "unresolved".

## Inputs (pinned before the panel draw)

The two I-034c regenerated transformer-inducer runs `A-891691-11` and `A-891692-11` (`run-b42daab`), every snapshot bound to
`docs/results/i034c-2026-12-31/manifest.json` (sha256 fceeb826...) by sha256. **Primary snapshot 100k**; descriptive: all
other 11 manifest snapshots (1, 4k, 12k, 20k, 28k, 40k, 50k, 60k, 70k, 80k, 90k). Models are built with the explicit init seed
891823 (weights overwritten), every tensor's key, shape, dtype and finiteness checked before a strict load; unmodified logits
must match the model's own forward to < 1e-6 before any intervention. Panel seed 891822 (train-family
binding pairs via the pilot check builder, 32 pairs); smoke and tests 891823. Fingerprints: no panel input, in every variant and as
actually visible under padding, may collide with the pinned I-034c `fingerprints.json` (891691/891692 pools, pilot check
891695, I-034c panel 891673) or the I-034d panel fingerprints including the offq-format singles (891817); any collision
aborts. Every constructed context has <= 40 records (validated before encoding; `encode_episodes` silently
truncates at M_MAX = 40), both pair sides are certified by the exact solver with no record disclosing the query, and every
exclusion is logged with its reason.

## Variants (per binding pair side; matched to the side's own base)

The base is the I-034c 13-record binding context: 7 line directs, 3 other directs, 3 two-operation words (x, [a, b], y) with
retained anchor (x, [a], t) and b != q_op. "Rewrite" replaces a word by the direct (t, [b], y) it implies, with t recomputed
from the anchor on that side.

- **F1 format.** Words composed (W3) vs the same facts as directs (W0), with the same anchors on both sides; masks for 1 and
  2 words descriptive (I-034c masks).
- **F3 count, fillers and slots.** `encode_episodes` uses one slot per record, so a word adds no tokens. One permutation of
  the 13 original slots is drawn per draw (not the n-dependent I-034c permutations) and reused at every size; the 7 certified-
  irrelevant fillers (I-034c `_fill_keys`) are appended after it. Contrasts at W0 and W3: (a) visible fillers vs fillers
  masked as padding at the same slots (count and content change jointly; masked fillers must reproduce the 13-record logits
  exactly, a parity control); (b) placement: the same 13 visible keys packed in slots 1-13 vs spread over slots 1-20 with
  padding gaps (fixed gap pattern).
- **F4 position.** Words (W3) or their rewritten directs (W0, the matched slot control) in slots 1-3 vs 11-13; both groups
  keep their relative order from the draw's permutation; fixed slots take priority over the common shuffle. Moving the words also moves the
  directs, which is part of the contrast. Position ablation zeroing `pos_emb[:, 1:]` (the query slot keeps its embedding) at W0
  and W3.
- **F5 count and depth.** Word count 0-3 via masks (I-034c). Three-operation words: each word (x, [a, b], y) becomes
  (x, [a, b, c], y') with c the smallest op != q_op not used by the word, y' = table[c][y] from each side's own base table,
  no records added (the word's own anchor stays), both sides solver-certified; a word with no valid c is excluded and logged. They
  use input channels `obs_x[..., 2]` and `obs_x[..., 28:36]`, zero on every training episode: reported separately as
  **unseen input-channel OOD**, descriptive only, never pooled with seen-channel composition depth.
- **F2 key overlap (descriptive stratification).** By field, on the fields that vary in these contexts: word start x == q_s,
  anchor output t == q_s, word output y == the target (the value missing from the line). Each pair is counted once per
  declared stratum; per-stratum W3 -> W0 paired effects with n, no constructed overlap variants.
- **F6 final-op match at equal redundancy.** Base: W0 (13 directs: the 7 line directs and the 3 rewritten directs
  (t_j, [b_j], y_j) plus their 3 anchors). Append one word at slot 14 on a matched anchor (s_j, a_j) chosen by original key
  order with t_j != q_s on both sides (first eligible j): arm A (s_j, [a_j, q_op], line[t_j]) vs arm B (s_j, [a_j, b_j], y_j).
  Both words are redundant (their facts are already direct records), with identical 13 directs, anchor, start, first op and
  slot. Changing the final op at fixed t also changes the output symbol under the Latin constraint, so the contrast measures
  sensitivity to that joint change. Pairs without an eligible j on both sides are excluded and logged.
- **Masking probe.** Fixed-slot key masking of the word slots (all three) for (i) all queries in both layers, (ii) the query
  token only in both layers, (iii) a matched control mask with the same query scope and layers: at 13 records the only
  non-line, non-word slots are the 3 anchors, so that control is reported as an **anchor mask** (hiding anchors can change
  what the remaining words imply); at 20 records the control is filler slots 14-16. Each at W3 and W0 (at W0 the masked slots
  hold the rewritten directs). Layer 1 can relay word information through other records, so (i) and (ii) are reported
  separately. Seven-line-only input (all non-line records removed) is a **model
  control** (it can do worse than the full context), not a ceiling.

Orders: raw, 4 common and 4 independent draws per I-034c (common orders paired by original keys); repeated measures are
averaged within base pair per seed before any count.

Roles are disambiguated per slot (line, anchor, other direct, word, rewritten direct, filler, padding); key IDs are retained
through W0 so every variant maps back to its base slot; roles with zero count report null, not 0.

## Readouts (per seed, per snapshot; primary 100k, common orders, untouched query)

Both-correct is computed on each matched A/B draw before averaging (per base pair, then summed over pairs, out of 32); for each
side separately: exact, forced (top value = target), abstention with correct top value, wrong commit, high-confidence wrong
(nine-class probability >= 0.80), target rank among the 8 values (ties ranked pessimistically) and target margin (target
logit minus best other value logit). Rescue = both-correct in the variant and not in the reference on the same matched draw;
harm the reverse; averaged per base pair. Descriptive: per-head attention of the query token by record role (line, other direct, word,
filler, anchor, self) as mass divided by the role's record count, from a replay with `need_weights=True,
average_attn_weights=False` that must reproduce the logits to < 1e-6; per-layer cosine of the query-token state to the
matched W0 variant.

## Pre-locked contrasts (reported per seed, no pooled verdict)

Per gated contrast, Delta = variant - reference (both-correct of 32; margin; each side's forced count), with the count of pairs
moving up / down:

| contrast | reference | variant |
|---|---|---|
| F1 format | W0 | W3 |
| F3a fillers | 20 slots, fillers masked | fillers visible (W0 and W3 separately) |
| F3b placement | 13 packed | 13 gapped over 20 (W0 and W3) |
| F4 slots | words in 11-13 | words in 1-3 (W3; W0 slot control alongside) |
| F4 positions | W3 | W3 with pos_emb[:, 1:] zeroed (and W0) |
| F6 final op | arm B (b_j) | arm A (q_op) |
| access masks (16) | unmasked context | target slots (words at W3, rewritten directs at W0) or the matched control (anchors at 13, filler slots 14-16 at 20), each for all rows and query row only, at 13 and 20 records |

**ASSOCIATED** if |Delta_both| >= 8 and both sides' forced deltas are nonzero with the sign of Delta_both. **SMALL OBSERVED
EFFECT** if |Delta_both| <= 2 and |Delta_margin| < 0.1 x |margin(W3) - margin(W0)|. Otherwise **MIXED**. If the reference
both-correct is 0 and the variant cannot go lower (or 32 and cannot go higher) the contrast is reported as **ONE-SIDED**;
support below 32 eligible pairs (F6 exclusions) is **UNRESOLVED**. A word-slot mask that rescues while its control does not is
reported as "word-slot access sensitive" and nothing more. F2, intermediate word counts, F5 and the seven-line-only control
are descriptive. Results feed the
minimal Stage B design (owner steering deliverable 3); no intervention is chosen here.

## Operation

Code `slrn/i034e.py` (reuses `i034c_probe` and `i034c`) + tests on 891823, reviewed before the single CPU draw of 891822
(exposure ledger lock as in I-035s-L). Results in `docs/results/i034e-<date>/`. I-034d checkpoints are not part of this
registration.
