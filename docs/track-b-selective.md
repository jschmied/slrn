# Track B · Selective operations in matrix memory

Item 4, registration draft for review on SLRN
`7714bf7a14c81a77fe828c9388a81cf45a3403f2`. Design only. No runs.

## Forecasts before fitting

I predict the following in **each** of two fresh seeds.

| Path | Lookup and Z8 through 256 | D4 single key | D4 three keys |
| --- | --- | --- | --- |
| Selective SO4x3, primary | Pass | Pass | Pass both interventions. I expect learned minus forced to be −0.5 pp on idle-C reassignment at L=256. |
| Selective complex rotations, control | Pass | Miss on order | Miss on order |
| SO4x3 with exact addresses, same fitted weights | Pass | Pass | Pass, at least as many primary pairs correct as learned addressing |

The gap is the difference in strict all-six accuracy, about five
fewer correct pairs per 1,024 with learned addresses. I expect a
near-zero gap at L=8 and 32. Repeated updates can accumulate address
interference, though a ceiling tie remains plausible.

I expect the primary arm to keep C's answer stable on at least 99% of
the primary pairs in each seed. I expect more all-answer errors with
three interleaved streams than with C idle at 512. These two forecasts
and the exact-address comparison are descriptive. A key-blind broadcast
must score zero strict reassignment pairs by construction.

SO4x3 stayed perfect in [C4](track-b-c4.md) and cleared all six
[lane screens](track-b-lanes.md) including stress. Its action is the
first choice here. C4 applied one transformation to every record. Now
each operation reads and replaces a projection of the bank. Address
overlap can therefore disturb later operations even if the classifier
could tolerate one imperfect final read.

## Question and public interface

Can a single learned bank return each record after its own ordered
stream of operations, while preserving records that were left alone?
Use D4 at three keys, with one key for learning and diagnosis. Use Z8
as a matched control. Train each law separately from the same start.

* Sample three distinct keys uniformly subject to the split below.
  A, B and C are fresh random roles within each example, hidden from
  the learner. Each public key is one of C4's 24 pairs (relation,
  symbol), encoded as 8 × relation + symbol. Assign independent uniform
  values with replacement. Repeats and equal answers are legal.
* Present all three WRITE(key, value) events once in random order,
  then L events OP(key, token). Every OP names a written key. Freeze
  the terminal bank. Ask QUERY(key) independently for every written
  key in a fresh random order. Share writes and query order within
  each pair. A singleton uses the identical interface with one key.
* At query time the decoder gets only the bank and the query key.
  No role, target indicator, initial value, event position, active
  set, count, lag, token, history, pair identity or other answers.
  No query feedback, pair processing, per-key cache or batch interaction.
  The OP key is supplied at the event. The task tests executing an
  addressed instruction. It does not test inferring which key to name.

Draw each singleton key uniformly from the same 24 IDs, except for
exhaustive recall. Use C4's three independent opaque permutations
for token, input value and output class. Keep public histories identical across laws. Decode
a hidden value u as r^floor(u/2) s^(u mod 2) or as u mod 8. In token
order (r, r⁻¹, s, rs, r²s, r³s), use cyclic steps (2, −2, 1, 3, 5, 7).
Each OP updates only its named record, by left multiplication or addition
mod 8. Check every answer both by forward integer updates and by
filtering the OP stream by key and composing explicit square vertex
permutations or summing steps independently. Check the key-blind
product separately, latest factor on the left.

## Paired tests

Reserve two adjacent OPs after the writes. The two histories differ
only in this block. Randomize which is presented first. Use the same
prefix and tail **including their key IDs**. Randomize assignment to
write and query positions independently of the block.

| Test | First block | Twin block | D4 answers that change | Z8 answers that change |
| --- | --- | --- | --- | --- |
| Reassignment | OP(A,r), OP(B,s) | OP(B,r), OP(A,s) | A, B | A, B |
| Order | OP(A,r), OP(A,s) | OP(A,s), OP(A,r) | A | None |

Use these literal blocks on all final three-key pairs. Vary the
noncommuting tokens during training and on singleton panels. In each
case the prescribed changes hold because the actions are invertible,
the two elements and cyclic steps are distinct and the reversal in D4
contributes the nonidentity central factor r². For example, from three
identities with no surrounding OPs the reassignment answers in A,B,C
order are (r,s,e) and (s,r,e). The order answers are (sr,e,e) and
(rs,e,e). Assert the affected sets even when initial values coincide.

Reassignment preserves the entire token sequence, global product,
per-key number of OPs and global token counts. The per-key token
multisets change. This excludes static bindings plus a global token
stream and per-key counts as a sufficient explanation. The order test
preserves each key's token multiset and the full key sequence, and
changes both token order and the global D4 product. It tests a
different shortcut. Neither test establishes a unique internal algorithm.

## One learned matrix

Use [C4's bank](../slrn/c4.py) initialization, addresses, values and
head. Start each history with M = 0 of shape 32 × d. Write a = a(k)
for the normalized 32-vector from E[symbol] A[relation] with the C4
norm floor 1e−6. Share the same address function for all three events.
Use v(y) = tanh(V[y])/4. For column vectors execute serially

    WRITE(k,y)    M ← M + a v(y)ᵀ
    OP(k,t)       h ← Mᵀ a
                  δ ← T(t) h − h
                  M ← M + a δᵀ
    QUERY(k)      logits ← 4 unit_rows(W) (Mᵀ a)

Use the pre-update h throughout the OP. T is shared across keys. No
bank normalization, residual gate, value injection at OP, stored
history, attention, additional recurrence or exact slots in training.
Log pre-normalization norms and flag any address hitting the floor.
For unit a, the addressed projection becomes T(t)h and the component
orthogonal to a is unchanged. The update preserves the bank's Frobenius
norm for orthogonal T. Another key b sees a change (bᵀa)δ. This identity
makes interference measurable and explains why norm conservation alone
cannot certify isolation.

| Selective fit | d | T parameters | Trainable total | FP32 bank | MACs per OP |
| --- | ---: | ---: | ---: | ---: | ---: |
| SO4x3 | 12 | 108 | 3,628 | 1,536 B | 816 |
| Complex (C4 arm C) | 16 | 96 | 3,680 | 2,048 B | 1,088 |

Use the six full three-lane skew exponentials or C4's four lanes of
two unit complex rotations each. Call the latter **Complex** to avoid
confusing it with record C. Both use 256 + 3,072 address parameters
and 16d value and head parameters. Count a dense read and outer update
of 32d MACs each, plus 4d for dense four-vector blocks and d extra
subtractions. A write costs 32d MACs and a query costs 32d + 8d.
Count preparation of 24 addresses, value, head and transition tables,
indexing, traffic, scratch, backward, optimizer and peak allocation
separately. A three-record exact table needs only 3d floats plus keys.
This is a functional test at low load, with no compression or speed claim.

## Sampling and budget

Reserve 839100 for CPU fixtures, 839200 for a disposable GB10 cost
probe and 839300, 839400 for the paired screens. For each base use
C4's codebook at base, CPU Torch initialization at +1, NumPy
default_rng streams at +2 training, +3 diagnostics, +4 finals, +5
bootstrap and +6 key split. Shuffle the 2,024 lexicographically listed
unordered triples of 24 keys. Allocate 1,536 to training, 232 to
diagnostics and 256 to finals. Draw uniformly with replacement in the
appropriate pool and permute the roles anew. Report key and pair
coverage by split. This holds out combinations of familiar IDs.
Reject duplicate histories ignoring query order and permutations of
the initial writes, within and across main, diagnostic and final
streams. Discard both twins on a collision. Exempt short warm-up and
exhaustive singleton recall. Fingerprint all streams before fitting.

For ordinary histories draw each token uniformly and each target key
uniformly from all written keys, independently. For pairs draw the
background the same way subject to these rules.

* **Idle C.** All background OP keys are iid uniform on A and B. C
  receives zero OPs. For **interleaved** pairs draw on all three keys,
  conditioned on at least one background OP for C. C has exactly the
  same substream in the two histories. B also has the same substream
  on order pairs. Singletons use order only, all OPs on A.
* Choose the first block position uniformly from 1 through L−1,
  reducing this upper bound by 128 at L=256 and 512. The last 128
  OPs then form a common tail beyond the intervention. Record actual
  lags and per-key lengths. L counts all OPs across the bank.
* Use (r,s) for both three-key final backgrounds. For all training
  pairs and the final singleton order panel draw uniformly from the
  ordered noncommuting pairs of the six tokens. In the table replace
  r and s by the respective draws. Preserve the same intervention
  site, roles and background within each pair. The three-key paired
  claim covers the two specified blocks. Ordinary panels still
  sample the full alphabet.

Keep the exact CPU starts of C4 Bank(arm, base+1), including its
width-16 draws sliced to d, calibrated 0.1 RMS basis displacement and
common arrays across arms. Clone starts across laws and reset optimizers.
No reuse of fitted checkpoints. Four fits per seed, two arms × two laws.

1. Warm up on singletons with 100 cycles of L=0,1,2,3,4 in order,
   ordinary draws. Then use 50 cycles of a fresh permutation of 15
   batches, one singleton and two three-key batches at each of
   L=8,12,16,24,32. Each update uses 192 histories. Singleton main
   batches have 64 ordinary and 64 order pairs. Three-key batches have
   64 ordinary, 32 reassignment pairs and 32 order pairs. Split each
   pair type equally between idle C and interleaved. Shuffle histories.
   Optimize mean final cross-entropy over every query in that update.
   No pair loss or intermediate labels.
2. Use deterministic FP32 C4 AdamW with β=(0.9,0.999), ε=1e−8, zero
   weight decay, global norm clip 1 and LR 0.001 + 0.0095(1+cos(πi/1249))
   for i=0…1249. Each fit sees 240,000 histories, 432,000 queries
   and 2,841,600 OPs. Complete the four fits before opening diagnostics.
3. Diagnose on 256 ordinary banks per load N=1,3 at each L=8,32
   plus 256 three-key lookup banks at L=0. Require Complex Z8 item
   accuracy ≥95% separately in each of these five cells. Otherwise
   mark that seed failed control with final panels unopened. Keep
   the second seed regardless of the first outcome, subject to shared
   integrity checks.
4. For finals, at L=0 use all 192 singleton bindings (seen support)
   and 1,024 three-key banks. At each L=8,32,64,128,256,512 use 1,024
   ordinary banks per load and 1,024 independent pairs **per panel**.
   One singleton order panel and four three-key panels (two tests ×
   two backgrounds). Share panels and order across fits. Publish every
   cell. L=512 is stress only.

## Scoring and decision order

Count only a unique correct maximum. Score strict pairs as the
conjunction of all six answers across both banks, or both answers for
one key. For each intervention report exact numerator and denominator,
all-key per-bank accuracy, changed-key both-correct, unchanged-key
accuracy and prediction flips per record, margins, ties and NLL.
Report a tied prediction on either side as a stability failure, with
ties separately identified. For C also report pairs where it is
stable but wrong. On ordinary panels report item and whole-bank
accuracy. Stratify by physical key, write and query position, OP
counts and lag. Never select scored pairs by their outcomes.

In the summary for each seed, place **L=8 and L=32 (training lengths)**
beside **L=256 (extrapolation)**. Use the held-out panels at all three
lengths. Give each law, arm, load, intervention and background its own
row. Show learned and forced strict counts, their difference in
percentage points and idle-C stability failures where applicable.
Use whole-bank accuracy for ordinary rows. Mark the 128-OP common
tail at 256. The length comparison also changes intervention placement.

1. **Integrity first.** Require the oracles, invariances, seals and
   replay checks below. Review a violation before interpreting scores.
2. **Controls.** Require ≥99% lookup item accuracy for each law and
   load, and ≥99% Z8 item accuracy separately on every positive-length
   ordinary and paired panel through 256. Require these controls on
   both Complex and SO4x3 for a qualified primary result. If missed,
   report the D4 numbers as inconclusive under the controls.
3. **Composition.** Require SO4x3 ≥99% D4 singleton ordinary item
   and strict order accuracy at each positive length through 256.
   A miss here limits attribution to multi-key selection.
4. **Primary endpoint.** SO4x3 D4, three keys, L=256, idle C,
   reassignment, **at least 973 of 1,024 pairs all six correct**.
   For a functional pass also require ≥95% strict separately on
   every three-key D4 paired panel and ≥95% ordinary whole-bank D4
   accuracy at each positive length through 256. Require ≤10 C
   stability failures per 1,024 pairs on each idle-C D4 panel through
   256. Use unrounded counts. Report the first failing stage and every
   missed cell. Apply the same absolute thresholds to Complex when
   describing it, with its own controls. It cannot replace SO4x3.
5. Require SO4x3 to pass **both** seeds independently. No pooling,
   seed replacement or stress rescue. Report learned minus forced and
   learned minus Complex primary differences in percentage points with
   2.5/97.5 percentiles from 10,000 paired whole-pair resamples per
   seed, common indices and linear interpolation. Flag degenerate
   intervals. These fixed-panel comparisons conditional on the fitted
   weights are descriptive. A Complex singleton miss prevents assigning
   a gap specifically to selection.

## Diagnostics and verification

* **Force exact addresses throughout.** Replay each fitted model with
  a(k) replaced at every WRITE, OP and QUERY by the corresponding one
  of the first 24 standard basis vectors in 32 dimensions. Keep V,T,W,
  inputs and order fixed. Independently update an indexed array of
  values using each key's filtered subsequence and compare every read.
  Replacing just the final read would leave interference from earlier
  OPs. Report all panels and the four learned/forced correctness counts.
  Recovery implicates addressing or interference. A forced miss also
  implicates the value, action or head path. Never substitute this
  replay for learned scores.
* **Check the shortcuts.** Replay a key-blind broadcast M ← M Tᵀ on
  the same learned writes. Require identical logits on reassignment
  twins and zero strict there. Check zero-bank and OP-disabled paths.
  Require zero-bank logits to tie and OP-disabled logits to agree
  across twins. Complex actions commute on a single key. For **Complex
  only**, any D4 order pair with A correct on both sides triggers
  integrity review, including singletons, exact addresses and learned
  multi-key addressing. With P=aaᵀ each OP acts as
  I + P ⊗ (T−I) in row-block coordinates. Two such updates at the
  same address commute when their T matrices commute. Different
  addresses can break commutation. Never replace the general learned
  multi-key replay by per-key counts.
  For exact addresses replay from token counts per key in FP64.
  For learned singletons use powers of the full single-address update.
  Check the margins. For learned three-key order replay the history in
  FP64, sorting only the adjacent block into a common canonical
  order. Compare with direct FP64 evaluation in both orientations.
* Report Gram off-diagonals for all 24 addresses and sampled triples,
  maximum relative bank norm drift after writes, and read differences
  on unaffected keys just after the block and at the end. On a
  zero-norm bank report absolute drift separately. Include at least
  one exact D4 fixture with orthogonal addresses and a free orbit
  (e.g. planar square symmetries extended by determinant and 1 into
  SO(4), generic planar point, eight normalized orbit head rows).
  Check left multiplication, repeated values, nonorthogonal addresses,
  the projection identity, batch isolation, immutable queries and
  gradients against an explicit small dense update. Relabel public
  keys together with the address table and require identical reads.
  Require the same terminal bank when requests change. Exercise tie
  handling, no-OP banks, repeated requests and corrupted receipts.
  Require finite states, gradients, weights and logits. Verify
  FP64 algebra on well-scaled fixtures at rtol=atol=1e−10 and
  serial FP32 against FP64 at rtol=atol=1e−3 on those fixtures.
* Before scoring, review the implementation and source pin. Time the
  actual shapes on disposable data with synchronization, one warm-up
  and five measured repeats. Project eight fits and the complete panel
  and replay budget from measured medians, with dispersion, peak bytes
  and dispatch overhead. Review the projection separately. Preserve
  source, plan, environment, probe linkage, streams, starts, final
  weights, training traces, full logits, timings and failures outside
  the checkout. Regenerate inputs and recount from sealed logits.
  Check exact verification on the producing platform. Report other
  platform replay drift, argmax and tie changes separately. No tuning
  or automatic follow-on.
