# Stage 2 · Does writing each fact alone improve recall?

Register on `cc9e46b16cc2ddcfb18f2da0e612d2a38d47e980` before drawing,
coding or scoring. One frozen 1.5B development diagnostic. The
[writer comparison](adapter-stage2-writer-position.md) found that
longer context helped early records and hurt later ones. Ask whether
an independent value for every record recovers late hits, what it costs
early and whether it improves overall accuracy. The primary reader is L.
Keep H diagnostic and KV as the explicit reference. Stop for review.

## Lineage and fresh cases

Verify #91 report SHA256
`5c523607ce2619bc44213145bf00068929f5f03e73d61a0ea2016a05fa822ef4`,
its completed record, all linked files, controls, 16 budget admissions,
source pins, exact lookup and the parent chain through #90 and #81.
Reproduce the prior exclusion ledger including all #91 nested 16, 32
and 64 key sets. Require 15,152 distinct unordered sets and sorted digest
`0c81c153bca83488d5c68ebebedb7437512a0e7a50a7cdf18a61b3f345ee50cf`.
Use earlier receipts only for verification and exclusion.

Repeat #91's nested development draw, mapping and rendering for 256
new backgrounds indexed 0…255 with seed component 112 replacing 109
in the dev and both growth streams. Shuffle the indices once with
Random(113). Score the same eight queries per background, two in
each physical quarter at both lengths. Reserve 32 without scoring.
Reject any set collision, including within this draw. Require 15,920
sets. Individual keys may recur. Pin the resulting manifest before
scoring, including all token IDs, independent rows, slots, targets,
questions, order and exclusion digest. Keep test and confirmation sealed.

## Three value banks at fixed retrieval load

Use the #91 frozen BF16 Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, tokenizer, libraries,
SDPA causal path, address probes and centered COMMON projection.
No edits, training, calibration, search or teacher. Retain all 16
original facts in short order, including unqueried ones.

| Bank | Visible context at write time | Stored rows |
| --- | --- | ---: |
| A | Original 16-record history | 16 |
| D | Nested 64-record history | 16 mapped originals |
| I | Each original record alone with the standard header | 16 |

For I take exactly the #91 header through `Records:`, then the
record's original stem, one value token and period. Slice these IDs
from the actual write input using the writer's unwrapped stem length.
Require equality with the same extraction from D and with independent
rendering of this single record. No inter-record filler, wrapper,
question, gap or other record. Reset positions to zero at the header
for every fact. Read the value token after block 14 as in A and D.
Construct all rows without consulting queries or target positions.
Store I once. Its two comparisons share the same answers.

Process batches of 16 backgrounds. Use #91 A and D, then I in slot
order 0…15. Run each slot as a fresh batch of 16 sequences with no
cache. For all 18 passes use the same batch maximum long width, zero
right padding, explicit consecutive positions and identical causal
kernel. Padding follows every consumed token. Gather the 16 features
per background in short order before the common norm and projection,
matching #91 shapes and precision. This padding controls numerical
differences at a compute cost. It is not a deployment speed estimate.

Compute one set of #91 isolated short keys and clean short queries
at the original short length + 512. Use one FP32 dot lookup on decoded
keys, first maximum, independent of the answers. Each bank consists
of 16 × 128 contiguous BF16 keys and equally sized values, 8 KiB
together. Gather only the selected rows. Give all readers the same
actual signal for each bank and reuse the clean prefixes. Pin #81
weights. L injects after block 26 at relative norm 0.5345966219902039.
H uses FC256 after final RMSNorm at L's ratio. KV uses COMMON-H2
after final RMSNorm at scale 5.803248501732393.

## Controls and receipts

- Require exact equality of A and I first-row bank bits in every
  background. They see the same causal prefix. Also require identical
  selected signals whenever lookup picks row zero. Check all isolated
  input IDs against both histories, including unqueried rows.
- On the first retained batch check A and D against the original #87
  rewrite, I against a fresh encoding in reverse slot processing order
  restored to short order, and all three zero injections against true
  bypass. Test on CPU that modifying a different record cannot alter
  an isolated row and that changing a fact changes only its own input.
  Include a bad boundary, a wrong lookup and a reversed order control.
- Preserve #91 evidence including input and prefix hashes, writer IDs,
  slots and positions (compact real sequences plus pinned padding rule
  and width suffice for I), key and bank bits, queries, dots, selected
  slots, actual signals, full logit digests, top and rival IDs, gold,
  rival and space scores, NLL, margins and realized relative norms.
  Check frozen state before and after. Reload all batches and reconstruct
  lookup, inputs, gathers and reader bindings. Report incorrect lookups
  explicitly. Withhold writer conclusions on any wrong slot. Drift,
  nonfinite evidence or failed controls make the run inconclusive.

## Paired decisions

Score full-vocabulary top hits, 2,048 questions per bank per reader,
18,432 predictions. Report all rows and the correctly retrieved subset
with denominators. Only all rows enter decisions. Use quarters of the
original 16 physical slots, preserving the same quarters in D.

For each reader and each contextual baseline J in {D, A} compute
100 × (hit I − hit J) per question. Positive means I helps. Average
within background on each of the following subsets.

| Contrast | Definition |
| --- | --- |
| Overall | All eight questions |
| Early | First quarter, two questions |
| Late | Last quarter, two questions |
| Change in gain | Late minus early in the same background |

Use one shared NumPy default_rng(114) draw of 100,000 paired
resamples of 256 backgrounds with replacement, int32 indices, linear
percentiles. Use two-sided Bonferroni intervals across all 24 contrasts
(three readers × two baselines × four contrasts), tail 0.05/48.
Record gains, losses and changed misses for each pair. Give descriptive
95% paired intervals for hit rates, NLL and their differences overall
and by quarter, A versus D, and L versus H and KV per bank. Report
mean cosine and relative L2 distance of I from each contextual signal.
Report first-slot hits separately as a descriptive control.

L against D is primary. A tests the cost relative to short contextual
writes. For each comparison separately call overall improvement or
late recovery only if its own adjusted lower bound exceeds zero.
Call early harm only if the early upper bound is below zero. Report
the reverse signs by the same rule. A positive lower bound for change
in gain means greater benefit late, which can occur even if both
quarters lose. Explicitly flag a tradeoff if early harm and late
recovery both clear. A bound spanning zero leaves the sign unresolved.
Do not infer harmlessness or equivalence. No reader selection, averaging
across baselines or extrapolation to a 64-row retrieval bank.

I removes preceding records, filler and their positional effects
together. It also makes every fact resemble the first record, which
may poorly match the frozen projection. Equal I inputs from short and
long establish invariance by construction. The empirical question is
whether this helps recall. The experiment cannot determine whether
training for consistency would help.

## Budget and return

One idle offline GB10, fresh output, parent limit **600 s** including
setup, controls, recount and output. Estimate 180–360 s from #91's
95 s with four matched writes per batch. Here there are 18 writes,
nine reads and one additional first-batch replay. Retain the first
complete batch. Log controls separately. After each batch require
1.25 × (remaining batch count × larger of first and running mean
synchronized batch seconds + 45 s) to fit. Record peak memory and
separate contextual and isolated writer costs. Preserve partial
evidence on any stop. Return the plan, pins, manifest, sealed arrays,
controls, progress, report, completion or interruption, stdout, stderr
and exit code privately. Stop for review on every outcome.
