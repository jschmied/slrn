# Stage 1 · frozen layer 14 selection probe

## Preregistered readout

Lock these rules before looking at any development predictions. Use all
three saved gated heads and report each separately. Do not rank heads,
tune on dev or select a checkpoint. These are exploratory diagnostic
thresholds anchored to the previous screen. Only the original model gate
can advance a candidate. No test or confirmation data enter this run.

Each accuracy below is a fraction. Use two-sided 95% percentile limits
from 10,000 resamples of the 256 disjoint donor pairs in seed-64 order,
NumPy seed 65. Use the same draws for all contrasts and recompute ratios.
The thresholds apply to interval bounds, including ties. There is no
multiplicity correction. All paired probe gaps below use original hits.

- Stop interpretation for a head if the upper bound exceeds 0.01 for
  suffix-only accuracy or any relevant shuffled or zero control, including
  raw and all four routes for that head. Keep failed receipts visible.
- Call a probe strong only if lower bounds on original gains over zero,
  donor and wrong-original each reach 0.20, the lower bound on correct
  reassigned accuracy reaches 0.20, strict switch lower bound reaches 0.30,
  and collateral flip upper bound is at most 0.05. This deliberately
  includes edit behavior. Report all individual checks.
- Call slot separation clear only if on both original and deranged prefixes
  the lower bounds exceed 0.50 for each foil win rate, zero for the mean
  stronger-foil margin, and zero for top-slot gain over the cyclic null.
  Call the read diffuse if the upper bound on mean target energy share
  is below 0.50 on both. This latter cutoff requires most of the squared
  coefficient mass to lie on distractors.

Apply the following table top to bottom. Take the first matching row.
A gap of 20 points means its paired lower bound is at least 0.20.

| Evidence | Primary interpretation |
|---|---|
| A control fails | Stop for control review |
| Stock matrix read is strong despite weak original model recall | Prioritize injection or the language-model decoder |
| Raw queried residual is strong, direct V is weak and raw beats V by 20 points | Investigate the value projection |
| Direct V is weak or fails to beat stock by 20 points | Inconclusive |
| Clean matrix with the fixed V decoder is strong and beats stock by 20 points | Prioritize addressing and the write rule |
| Only the refitted clean matrix decoder is strong and beats the fixed one by 20 points | Investigate decoder adaptation to mixtures |
| Either clean probe is strong without the required gap | Inconclusive |
| Neither clean probe is strong and slot separation fails | Investigate address features and the two foils |
| Separation is clear, the read is diffuse and direct V beats fixed clean by 20 points | Investigate interference from other slots |
| Remaining combinations | Inconclusive |

Here weak means failing the strong criterion. If interpretations differ,
report mixed evidence across heads. A probe miss cannot establish absence
of information. The supervised diagnostic changes both address training
and the update rule. It cannot isolate the effect of the delta update.

## Frozen inputs and budget

Use the original Stage 1 environment, local 1.5B snapshot and completed
2M screen rooted at `$RUN2/screen`. The report SHA-256 must be
`9bb58d7b691d3d0c55b7bcc9111672360ac9d233a2c746602d159006138fe43f`.
Verify manifests `175233d5…` and `463df316…`, head and prediction digests,
scales, baseline source, snapshot, renderer and library pins. Keep GADD,
GDELTA, COMMON and Qwen frozen. The old 500k weights are unused.

Allow **3–5 minutes on an idle GB10**, a 480-second total worker budget
including CPU planning and 100 MB for outputs apart from existing files.
The parent starts the clock after its own imports. The 500k prefix plus
dev use 1,365,593 lower positions (1,411,712 padded) plus one recorded
first-batch cache check. At 30,767 useful positions/s the main lower
work takes about 44 s. The previous 500k plan and setup cost about
77 s. The small fits, solves and statistics are estimates. No upper
layers, teacher calls or vocabulary logits. Cache only the normalized
BF16 pre-value and value rows and final question positions. The retained
features total 395,575,296 bytes, excluding working memory.

From the project root use the original screen venv and a fresh output path.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.selection --snapshot "$LARGE" --screen "$RUN2/screen" --out "$RUN2/selection"
```

## Train-only probes

Reuse seed 61 and the exact 500k whole-batch prefix of 1,888 original
histories, 15,104 labels and 498,832 writes. The frozen 2M heads have
already seen this training prefix. Keep N16, the G512 position offset
and the eight independently encoded suffixes. Use the layer 15 input
RMSNorm at the layer 14 tap. The train and dev name pools are disjoint.

Fit a single pair of bias-free FP32 1536→128 projections. Center pre-value
features and question features separately using training means. Initialize
both projections from one seed-61 CPU orthogonal matrix. Normalize projected
rows to unit length with a 1e−6 floor. The loss is the sum of squared errors
over 16 raw dot products against the matching one-hot slot, averaged over
queries. No value labels enter this loss. Use four passes in manifest
order, 16 histories per batch, AdamW with default betas and epsilon and
weight decay 0.01. Learning rate is 0.0005 × (1 + cos(π i / 472)) for
zero-based i from 0 through 471. No checkpoint selection.

Fit eleven linear ridge probes on the training questions. Center features
and one-hot responses on train. Divide features by population standard
deviation floored at 1e−6. Include the unpenalized response mean and solve
(XᵀX/n + 0.001 I) W = XᵀY/n in FP64 for 512 scores. Score by argmax.
These scores have no language-model likelihood interpretation.

| Read | Probe inputs |
|---|---|
| raw | Correct normalized residual at the value token, privileged |
| suffix | Isolated question delimiter, no prefix |
| value | Correct projected V row from the frozen head, privileged |
| stock | Learned Q reading the original gated state at the delimiter |
| fixed | New additive state read with the very same value decoder |
| refit | Same new read with its own training ridge decoder |

Raw and suffix are shared. Each head contributes three further fits.
For the new read, center each head's V by the mean over all its training
writes. Build one fresh FP32 128×128 matrix S = Σ kᵢ (Vᵢ − mean)ᵀ from
the pre-value keys. Score qS + mean using the new question projection.
The state-only decoder receives no slot index, prefix cache or list of
records. The explicit qKᵀ expansion is used for train supervision and
audit only. Earlier records can affect later pre-value keys.

## Checks and reporting

Serialize the train means and parameters before dev feature extraction.
Use all 512 locked dev histories. Recompute writes from scratch after
the single edit and after within-history derangement. Check label alignment,
suffix invariance under edits and reordered predecessors, causal pre-value
rows, state reset and predecessor independence. Verify the explicit mixture
against the state read to relative error ≤1e−5. Test zero-state constancy.
The first-batch lower check adds `audit_positions` useful positions.

Swap adjacent original states in donor order. For privileged controls
use the paired donor row at the recipient slot. Zero uses a zero input
or zero matrix with the same training offset. The suffix stays unchanged
for paired donors. Report wrong-original hits and gains on 4,088 changed
labels. Retain all 4,096 for reassigned and original accuracy. Count strict
success on 512 edited questions only when both answers are correct.
Count changes on the other 3,584 questions as collateral flips.

For each assignment report fractional top-slot wins, half credit for foil
ties, target margin over the larger matched foil coefficient, and squared
target coefficient divided by total squared coefficients (zero if empty).
Report means by record quarter and paired differences from the mean of
the seven nonidentity cyclic question shifts. Evaluate the separation
rule on original and deranged assignments.

Require exit zero, printed `stop_for_review` and SHA-256 of `report.json`,
and no `interrupted.json`. Check the following.

- `plan.json` contains both manifest hashes, source hashes, heads, dev
  order, model environment and fit settings. Check the original screen
  SHA, `plan_sha256`, `completed_sha256`, `files`, staging and peak memory.
- Expect `updates=472`, `questions=4096`, `changed=4088`, `frozen=true`,
  `label_invariant=true`, `controls_checked=true` and the stated cache size.
  The control flag records execution. Inspect each head's `clean` separately.
- Retain `steps.jsonl`, `probes.safetensors` and numeric `scores.npz`.
  Load the latter with `allow_pickle=False`. It includes indices, labels,
  foils, slots, assignments, reconstruction errors and each read's top ID,
  maximum and scores on original, edited and reassigned labels.
- Recompute the summaries with `slrn.adapter.selection.metrics.summarize`.
  Inspect `slots`, `separated`, `diffuse`, `raw`, `suffix`, and each
  head's `probes`, `gaps`, `mixture_error_max` and `interpretation`.
  Keep the journal, stack log, stdout, stderr, exit status, occupancy and
  partials on interruption. Return results for independent recount.
  Stop without starting another fit or opening either sealed split.
