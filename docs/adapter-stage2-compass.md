# Stage 2 · Do partial compass answers finish correctly?

Registered on `8e815fc18b79333e4cca559292de82763780e229` before drawing
either panel or implementing this diagnostic. The [text-only search](adapter-stage2-task-search.md)
recorded one next token. On 3B, 400 of 745 off-list tops were literal
prefixes of the required string. Test whether such starts actually
become complete answers on fresh examples. Preserve the earlier miss.

## Lock inputs and order

Admit the completed #89 ts1 no-pass receipt, linked files, sources,
all four sealed misses, fingerprints, registered plan and parent chain.
Verify these SHA256s.

| Artifact | SHA256 |
| --- | --- |
| ts1 report | `0790781a3a2b2a13ce75bd82a62305e20a424c6cb689e8f97500daf6be1e5c12` |
| ts1 plan | `27f874650a6a8fe9e8d68c5d3522ab5f1a4f857873bb43e619589f4980b49b5d` |
| ts1 canonical inputs | `c13ab7c5e1ed601479d53eca83c847d9e1b00d2bb1c63868da4da7a69b51252e` |
| Sorted union of 14,192 prior key sets | `8258f3a81fa48f55a430f68aca4e1b7a2d4f40495fbcacdb73449a9417ec796f` |

Keep #89's verified local Qwen2.5-Instruct snapshots, tokenizer, runtime,
GB10, frozen fingerprints, BF16 SDPA and evaluation mode. Run 1.5B
(panel p = 0), unload it, then 3B (p = 1) regardless of the answers.
One fresh panel per size. No memory, fitting, examples, teacher, prompt
changes, historical rescoring, test or confirmation access.

Reconstruct the ledger through vp1 as in #89, then include all four #89
panels. For each p draw i = 0…95 in order with
`bench._draw(16, i, "dev", Random(f"slrn-s2/108/dev/{p}/{i}"))`.
Use #89's compass background renderer unchanged with panel argument
2p + 1. Require 14,384 distinct unordered key sets, no repeated prompt
within or between panels or against #89. Stop on collision. Verify the
same chat template, direction tokens and single-token gold appends.
Hash both ordered panels, offsets, masks, targets, union, registration,
source and model pins before scoring. Each background contains the four
vertical × horizontal assignments in both move orders. Keep the system
request for one lowercase compass word and the assistant prefix ending
at `Answer:` without trailing whitespace.

## Native greedy continuation

Use 12 batches of eight backgrounds (64 independent rows) per panel.
Step zero uses the #89 forward path and that panel's maximum prompt
width. Retain #89 full and forced diagnostics from these same logits.
Never use the forced answer or a target to decide the continuation.

- Take the lowest-ID maximum over all logits, unmasked and unmodified.
  Append the actual ID, without decoding and retokenizing. Stop each
  row at the first chat end (151645) or text end (151643), or after
  **six generated IDs including any terminator**. No sampling, cache,
  answer list, stop at whitespace, or early stop on a recognized string.
- Recompute each active prefix causally from its original start position
  (write length + 512). At step t use right padding with 0 to initial
  width + t. Keep all 64 rows in place, freezing ended rows and ignoring
  their further logits. Stop the batch once every row ends or hits cap.
- Save generated IDs, lengths, top and runner-up logits and IDs, tie
  counts, per-step logit digests, stop reasons and raw decoded strings.
  Replay the first batch of each model once at identical shapes, require
  identical finite outputs and digests, count it only once and log the
  repeat separately. Check before/after model fingerprints.

## Score complete replies

Decode all IDs before the terminator together, preserving special tokens
and whitespace without cleanup. Strip only outer ASCII whitespace for
comparison. Require termination within the bound. Count capped rows as
unresolved misses even if the visible text looks complete. Keep empty,
extra-text, malformed and off-list replies in every applicable denominator.

1. Primary exact word is the entire lowercase target northeast,
   northwest, southeast or southwest.
2. Separately count the corresponding entire abbreviation ne, nw, se
   or sw, accepting ASCII case variants. Never pool with word hits.
   No punctuation removal, translation, internal space normalization
   or prefix credit in either measure.

Report both measures, first-token full and forced hits, and stop counts
overall, by order and by target within order. For each measure include
perfect eight-row backgrounds, both-correct pairs by changed axis, and
paired order gains and losses. Use the #89 compass gates on exact words
as a descriptive reliability benchmark per model (692/768 overall,
327/384 per order, 82/96 per order × target, 154/192 both correct
per axis within each order, 58/96 perfect). No alternative scoring can
rescue an exact-word miss.

Record the first-token to final-string counts. Within off-list first
IDs separately identify nonempty strict literal prefixes of the exact
space-prefixed gold string, with no trimming. Give denominators and
word, abbreviation and capped counts there and on other off-list rows.
Show first-token hits lost to extra output and misses recovered by
completion. Compare within each panel only. Even reliable completion
may reflect lexical concatenation. This cannot establish spatial
reasoning, cross-model differences or a working latent interface.

## Budget and return

One idle offline GB10, one new output directory, **600 seconds total**
under a parent deadline including startup, checks, both models, recount
and output. Estimate 110–220 seconds from #89's 3.7 and 6.8 seconds
for the two single-step panels, up to six forwards each and setup.
After each retained batch require 1.25 × (remaining batches for this
model × larger of first and running mean synchronized batch seconds
+ 30 seconds) to fit. Recheck the deadline before the model change.

Seal each panel before proceeding. Recount from saved rows. Any drift,
missing evidence, invalid control, nonfinite logit, failed admission,
timeout or interruption stops inconclusive with partial evidence.
Return the complete plan, manifest, rows, digests, decoded replies,
progress, controls, budgets, peak memory, decisions, report or
interruption, stdout, stderr and exit code privately. Stop for review
on every outcome. No writer experiment starts here.
