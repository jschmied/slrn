# Exit 2 frozen checkpoint diagnostic

The diagnostic uses the sealed epoch 13 tfb1 run from 32fb1c2. The tfb1
verdict remains FAIL. The job includes no optimization, checkpoint selection
or new category supervision. Use the original offline GB10 environment and
the diagnostic commit based on 659c36d. The source pin covers the complete
adapter tree. Keep the output directory new and outside the repo and inputs.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
module=slrn.adapter.stage2_trained_foldback.diagnostic
python -B -m "$module" --tfb1 "$TFB1" --snapshot "$SNAPSHOT" \
  --recon-weights "$RECON" --out "$OUT" \
  --source-sha256 63e9e1fab90b1cee09077a8abad19bf5147976fd544b03fe77eb845b328b27c0
```

TFB1 contains the original report, all sealed files and adapter.safetensors.
SNAPSHOT is the pinned Qwen2.5 1.5B Instruct snapshot. RECON is the Step 2
RES-RECON.safetensors file. The parent enforces a 300 s deadline. Keep
interrupted runs. A missing or invalid receipt gives no branch decision.

The runner checks the historical report and all referenced hashes, regenerates
the panel, loads the frozen bridge, and reproduces both original arms including
raw-logit hashes, score arrays and patch receipts. Their greedy copy counts
are 93/160 validation and 185/480 evaluation. Short donors use the original
extraction batch shapes. Each original H1 carrier is folded once. The same
BF16 bytes go into every corresponding neutral H2 receiver at block 10,
slot 44. There are 160 validation contexts over 80 words and 120 evaluation
contexts over 120 nouns. H1 contexts retain their original records.

## Crossed receivers

For each fixed H2 record (100 primary, 280 sensitivity), VP and EP use
alpha/beta/gamma/delta. VR and ER use the same four cyclic orders from
record 100, changing only tokens 48, 50, 52 and 54. EC uses those real
orders and changes task token 58 for category. Each record has 160 VP,
640 VR, 120 EP, 480 ER and 480 EC rows. The four rotations of each original
eval pair give 240 quartets. All-four requires both tasks correct on both
original nouns in that rotation. Category and all-four describe these
fixed receivers only. The original Step 4a verdict gates do not apply.

The cells report full-vocabulary greedy hits, accuracy percent and mean
gold negative log likelihood. Each word has equal multiplicity within
each cell. Rotation counts and paired flips are descriptive repeated
observations. The report keeps category by option position and per-order
rates. No inference treats rotations as independent.

In percentage points, P = ((VP − VR) + (EP − ER))/2 and
W = ((VP − EP) + (VR − ER))/2. Their sum is VP − ER. The interaction
is (VP − VR) − (EP − ER). The residual subtracts that fixed gap from the
original 19.58 pp gap. W includes validation selection, word mix, and
H1 context differences. Neither W nor the residual isolates a lexical cause.

Per #5034, only `report.records["100"].contrast_pp.P >= 5` selects P1.
Otherwise use P0. Record 280, interaction and the descriptive guide have
no selection role. The guide flags opposing prompt effects or absolute
interaction of at least five points. Otherwise it compares which of P and W
reach five points across both records and flags inconsistent records.

## Recount

Use the original printed report hash in an independent process on the
same diagnostic source tree. No CUDA, weights or tokenizer are needed for
recount apart from the intact tfb1 archive. The report binds result.json,
which binds layout, carrier and patch receipts, scores, progress and plan.
The recount verifies seals, targets, score consistency, reuse hashes and
contrasts. Raw logits and live model identity rely on the runtime checks.

```bash
python -B -m "$module" --tfb1 "$TFB1" --out "$OUT" --recount "$REPORT_SHA256"
SLRN_TOKENIZER="$SNAPSHOT" SLRN_TFB1="$TFB1" python -B -m pytest -q \
  tests/test_adapter_tfb1_diagnostic.py tests/test_adapter_stage2_trained_foldback.py
```
