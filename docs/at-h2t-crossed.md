# A-T frozen diagnostic of requested lag and value order

## Question

For a fixed two-write history, does changing **only** the public lag
reverse the preferred value in both orders of the same two bytes?
The [swap test](at-h2t-gain.md) held the request fixed. The original
[matrix](at-h2t-matrix.md) intervened on the request without exchanging
values. Neither requires all four answers on the same history.

In an exploratory comparison of just the two exchanged labels at 256×,
D1-L P1 followed the exchange in 61 of 255 effective swaps across two
and four writes. Eight flipped the wrong way. P2 had 23 and three,
D0-L zero and one, M0 zero and zero. Among the two-write P1 cases
the correct flips included 20/57 older and 17/70 newer targets,
covering every lag pair in both directions across different histories.
No model got both full-vocabulary answers right. Comparing two known
labels privileges the observer. It cannot establish recall.

## Freeze the cases and the four interventions

Regenerate the original seed-13 matrix seen stream and verify its
ordered fingerprint SHA-256
`b826f5922f875eebedadd38d30222432b39a360146afc24fc044cdcdc47c3510`
and all original stream and cell commitments. Only N=2 enters the
cross. Rank separately by original requested lag in stream order.
Keep the first 32 per lag as a separate exploratory replay. Use
the other 872 histories for the primary diagnostic. These also come
from an earlier screen. No new or held-out data enter this test.

| Lags | Primary distinct | Primary equal | Replay distinct | Replay equal |
| --- | ---: | ---: | ---: | ---: |
| 128, 160 | 173 | 0 | 17 | 0 |
| 128, 192 | 137 | 1 | 19 | 0 |
| 128, 224 | 133 | 1 | 21 | 0 |
| 160, 192 | 147 | 0 | 25 | 0 |
| 160, 224 | 133 | 0 | 22 | 0 |
| 192, 224 | 147 | 0 | 23 | 1 |

Let a < b be the two lags, x the byte at a and y the byte at b.
Use a fresh empty cache for each forward.

| Values at a,b | Request | Correct | Competing |
| --- | ---: | --- | --- |
| x,y | a | x | y |
| x,y | b | y | x |
| y,x | a | y | x |
| y,x | b | x | y |

Change only the request lag and the indicated write values. Check the
query position, candidate positions, masks, keys and all other inputs
against the source. Derive answers from the final write tensors
independently. Equal-byte swaps must leave logits exactly unchanged
for each fixed request. Retain them only for integrity checks. No redraws.
One history contributes one outcome. Never count four independent cases.

## Models and controls

Use the original FP32 final checkpoints at 977 updates. Verify the
pinned matrix report, summary, identities, manifests, checkpoint bytes,
progress, state hashes and finite logits as in the gain test. Add a
separate verified T0 loader using the same binding checks. Keep the
existing frozen loader intact. No training, checkpoint selection,
holdout, replication, spacing, gain search or G2b decision.

- D1-L P1, D1-L P2, D0-L and M0 each use both 1× and 256× in both
  blocks at the same projection sites as the gain test. T0 has no
  projected memory read and runs once at native scale.
- Require native and 1× query logits to agree exactly for each distant
  input and the first near batch. Compare identical inputs in identical
  batch slots. Require T0 to answer every distinct quartet correctly.
- M0 may respond to the requested lag. For each fixed request require
  its logits to agree across value orders within absolute 1e−4 plus
  relative 1e−5 using the unswapped value as reference. Report all raw
  tie-sensitive wins. An M0 reversal beyond that envelope invalidates
  the diagnostic. Report the two permutations separately.
- Replay the original 8,000 near histories in order at every model
  setting, with the original requests and batches of 32. Require native
  counts to reproduce the matrix per load and lag. Check the four
  amplified models against the previous near counts at both gains.
  No amplification applies to T0.

## Score and decide before looking

For each row retain the target minus competitor logit and the target
minus largest other logit over all 256 classes. A strict win requires
a positive margin. Report raw wins and robust wins separately. For
robust wins require the margin to exceed the sum of the two logit
error allowances, each 1e−4 + 1e−5 times its absolute logit. For a
full win require this against every other class. Ties fail. Use robust
wins below. Report the minimum margin in each quartet and the counts
with zero through four correct answers for both scores.

1. For each model and gain report four-of-four pairwise wins, four
   reversed pairwise decisions, and four-of-four full wins by lag
   pair. Give the six rates equal weight and also give raw totals
   over 870 histories. Report the 127 replay histories separately.
   Also count histories favoring the same lag in all four rows and
   those favoring the same byte in all four. Keep all other patterns.
2. Call the two-label signal consistent only if both D1-L permutations
   at the same gain have more four-way correct than reversed outcomes
   in **each** pair and a higher equal-weight correct rate than both
   D0-L and M0. Report each gain independently. This is a descriptive
   screen. If only this passes, investigate competition with other
   labels. Do not claim successful recall or escalate training.
3. For each model report paired four-way full wins gained and lost
   from unity to 256×. At each near load report correct counts,
   gains, losses, net percentage points, paired mean NLL and true
   margin changes using the original matrix near scoring. Flag every
   lost net hit. No averaging near losses against distant wins.
4. Only flag amplified retrieval for a follow-up if the consistent
   signal passes at 256×, both permutations have more robust full
   quartet wins than losses versus unity in every lag pair, both
   exceed both controls on equal-weight full wins at 256× and neither
   loses net near hits at **any** load. A near loss blocks a gain
   recommendation even if distant answers improve. Otherwise stop
   after reporting the separate outcomes. No outcome establishes
   superiority, generalization or a preferred operating gain.

## Execution and audit

One reviewed, guarded, exclusive GB10 evaluation after proposal and
implementation review. Batch the four interventions separately in
stream order in groups of eight. Each gain and model sees 4,000 distant
and 8,000 near inputs. With nine settings and four extra native distant
checks plus four native near batches the total is 124,128 forwards
counted by sequence. At the prior conservative hybrid rate of 348
sequences/s at B32 and a fourfold cost per sequence at B8 this gives
about 805 seconds before overhead. Reserve 1,050 seconds estimated
and cap the whole attempt at 1,320 seconds including 30 seconds for
cleanup. Recheck the bound against device preflight before dispatch.
No launch on insufficient time. No retry or silent partial pooling.

Keep ordered per-history logits or sufficient margins, IDs, stream
digests, per-model state hashes, checks, job receipt and any interruption
private. Require complete counts, finite values, every control, clean
exit and cleanup before interpretation. Independently recompute from
the saved rows. Report all cells and failures in aggregate.
