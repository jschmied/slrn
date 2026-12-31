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
`docs/results/i034c-2026-12-31/manifest.json` by sha256. **Primary snapshot 100k**; descriptive snapshots 4k, 12k, 20k, 40k,
50k, 60k and 90k (the exact `.pt` files the manifest lists). Models are built by `i034c.create_model` and loaded strictly;
unmodified logits must match the model's own forward to < 1e-6 before any intervention. Panel seed 891822 (train-family
binding pairs via the pilot check builder, 32 pairs); smoke and tests 891823. Fingerprints: no panel input may collide with
the 891691/891692 train pools, the historical pilot check (891695), the I-034c panel (891673) or the I-034d panel (891817);
any collision aborts. Every constructed context has <= 40 records (validated before encoding; `encode_episodes` silently
truncates at M_MAX = 40), both pair sides are certified by the exact solver with no record disclosing the query, and every
exclusion is logged with its reason.

## Variants (per binding pair side; matched to the side's own base)

The base is the I-034c 13-record binding context: 7 line directs, 3 other directs, 3 two-operation words (x, [a, b], y) with
retained anchor (x, [a], t) and b != q_op. "Rewrite" replaces a word by the direct (t, [b], y) it implies, with t recomputed
from the anchor on that side.

- **F1 format.** Words composed (W3) vs the same facts as directs (W0), with the same anchors on both sides; masks for 1 and
  2 words descriptive (I-034c masks).
- **F3 count, fillers and slots.** `encode_episodes` uses one slot per record, so a word adds no tokens; record count, filler
  evidence and slot position are separate factors: (a) 13 vs 20 records with 7 certified-irrelevant filler directs (I-034c
  `_fill_keys`) at W0 and W3; (b) the same 20 records with the fillers masked as padding (count control at equal content).
- **F4 position.** At W3, words in slots 1-3 vs slots 11-13 with all other records in key order; and a position ablation
  that zeroes `pos_emb[:, 1:]` (record slots only, the query slot keeps its embedding) at W0 and W3.
- **F5 count and depth.** Word count 0-3 via masks (I-034c). Three-operation words (x, [a, b, c], y) use the input channels
  `obs_x[..., 2]` and `obs_x[..., 28:36]`, which are zero on every training episode: they are reported separately as
  **unseen input-channel OOD**, never pooled with seen-channel composition depth.
- **F2 key overlap (descriptive stratification).** Each base word is classified by whether its start x equals q_s, whether
  its final op b shares the anchor op, and whether its keys overlap a line record; per-class W3 -> W0 paired effects are
  reported with their n, no constructed overlap variants.
- **F6 relevance vs similarity.** A word ending in q_op whose anchor output t leads to an already present line fact
  (x, [a, q_op], y) with (t, [q_op], y) in the line: **redundant**, it adds no evidence. A q_op-ending word whose anchor gives
  the missing answer would disclose the query and is excluded (logged). Contrast: one redundant q_op-ending word vs one
  b != q_op word with matched slot, side and pair, where both can be constructed and certified; otherwise the contrast is
  marked unidentified for that pair. (`_anchors` rejects b == q_op in the I-034c bases, so these words are constructed here.)
- **Masking probe.** Fixed-slot key masking of the word slots (all three) for (i) all queries in both layers, (ii) the query
  token only in both layers, (iii) a matched control mask of three non-line, non-word slots (other directs, fillers at 20),
  each at W3 and W0 (at W0 the masked slots hold the rewritten directs). Layer 1 can relay word information through other
  records, so (i) and (ii) are reported separately. Seven-line-only input (all non-line records removed) is a **model
  control** (it can do worse than the full context), not a ceiling.

Orders: raw, 4 common and 4 independent draws per I-034c (common orders paired by original keys); repeated measures are
averaged within base pair per seed before any count.

## Readouts (per seed, per snapshot; primary 100k, common orders, untouched query)

Both-correct count per pair (out of 32); for each side separately: exact, forced (top value = target), abstention with
correct top value, wrong commit, high-confidence wrong, target rank among the 8 values and target margin; paired rescues and
harms between matched variants. Descriptive: per-head attention of the query token by record role (line, other direct, word,
filler, anchor, self) as mass divided by the role's record count, from a replay with `need_weights=True,
average_attn_weights=False` that must reproduce the logits to < 1e-6; per-layer cosine of the query-token state to the
matched W0 variant.

## Pre-locked contrasts (reported per seed, no pooled verdict)

For each factor the paired difference in both-correct pairs and in mean target margin at 100k, with the count of pairs that
move up / down. A factor is **associated** on a seed if its both-correct difference is >= 8 of 32 with the same sign on both
sides' forced counts; **not associated** if the difference is <= 2 and the margin moves by less than 10% of the W0 -> W3
margin change; otherwise **mixed**. The masking probe is read the same way against its matched control mask; a word-slot mask
that rescues while the control mask does not is reported as "word-slot access sensitive" and nothing more. Results feed the
minimal Stage B design (owner steering deliverable 3); no intervention is chosen here.

## Operation

Code `slrn/i034e.py` (reuses `i034c_probe` and `i034c`) + tests on 891823, reviewed before the single CPU draw of 891822
(exposure ledger lock as in I-035s-L). Results in `docs/results/i034e-<date>/`. I-034d checkpoints are not part of this
registration.
