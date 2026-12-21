# Stage 1 · frozen layer 14 addressing diagnostic

## Question and budget

After the [2M screen](adapter-stage1-2m.md), does moving the write key
to the end of the record stem improve selection and use of the bound value?
Use all four saved step-473 heads. Keep the entire experiment on the
existing development set. No tuning, fitting, test or confirmation access.

Allow 3–5 minutes on the idle GB10 and reserve 100 MB beyond existing files.
The parent enforces 480 seconds starting at entry to execute, including the
dev plan and spawned worker. Start-up imports in the parent precede that clock.
One batch at a time shares the lower features across heads. At preflight
rates the 367,050 lower positions take about 12 seconds and the 24 upper
passes (2,366,352 positions) take 95 seconds before setup and diagnostics.
There are 375,552 and 2,479,104 padded positions respectively.

## Offline execution

Use the original screen environment and pinned local 1.5B snapshot. Set
`RUN2` to the directory containing the completed 2M `screen` with its four
safetensors and indexed predictions. Leave it intact. Use a fresh output
directory. From the project root run the following.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m slrn.adapter.addressing --snapshot "$LARGE" --screen "$RUN2/screen" --out "$RUN2/addressing"
```

The expected input report SHA-256 is
`9bb58d7b691d3d0c55b7bcc9111672360ac9d233a2c746602d159006138fe43f`.
The program checks completion, source hashes, libraries, model, manifest,
dev data and order, and the full weight and prediction digests. It restores
alpha from each strict state dict and scale from safetensors metadata
checked against that head's original calibration. The addressing package
has separate source hashes so the original adapter files keep their pins.

## Comparison

For each of 512 histories use both the original and the re-encoded same-bag
derangement. Each has the same eight isolated questions and G512 position
offset. Keep batch size 16 and the original masks, dtypes and layout.
Preserve all routes and all four heads in the report.

- **stock** replays the original write and read. Check every saved top ID
  and NLL in both score spaces, including original-label NLL on wrong
  writes. Reject index drift, changed IDs or absolute errors above 1e-5.
- **pre** takes the key projection at the last stem token immediately
  before the value. Keep the value vector and gate from the value position
  and repeat the whole scan. Earlier values remain in context. The gate
  can still depend on this value. Track changes in injection magnitude.
- **oracle** supplies the queried slot's value vector to the output
  projection at every suffix position, rescaled to stock injection norm
  there before casting. This privileged route knows the queried index
  before the stem arrives. A positive effect indicates decoder sensitivity
  under forced routing. A failure could also reflect scale or a mismatch
  between individual vectors and the mixtures seen in training.

For fixed contextual keys K and gates beta, run the same scan with I16
in place of V to obtain C. The state is C V and a query reads (q C) V.
This includes later delta-rule overwrites. Verify both reconstructions
per history in FP32 with relative Frobenius error at most 1e-5, flooring
denominators at 1e-8 and counting small norms. The coefficients q C are
signed and conditional on contextual features. They do not measure the
causal effect of replacing a record.

At the answer delimiter subtract the per-slot mean over eight queries.
The primary margin is the centered target coefficient minus the larger
centered same-name and same-relation foil coefficient. Compare with
the seven nonidentity cyclic shifts of query rows. Retain raw margins,
separate foil gaps, other-slot contrast, absolute and energy shares, and
fractional top-slot wins (uniform reference 1/16). Break down by quarter,
foil order and collisions. Check that a constant query gives zero centered
margin and an identity selector wins every query. Summarize the three
coefficients across valid suffix tokens and by stem offset from the end.

For original y and reassigned z, let O and W denote original and wrong
histories. Report forward L(W,y) − L(O,y), reverse L(O,z) − L(W,z), and B,
their half-sum in nats. Higher B favors the matched labels. Exclude eight
unchanged labels from both directions. Keep all 4,096 for matched hits and
matched NLL. A positive matched gain is a reduction in NLL averaged over
both histories. Recompute ratios using 10,000 paired resamples of whole
donor pairs, seed 65. Intervals are descriptive two-sided 95% percentile
intervals without a multiplicity adjustment.

## Reading the receipts

Require exit zero, printed `stop_for_review` and the SHA-256 of
`report.json`, with no `interrupted.json`. Check the following.

- `plan.json` contains source and head hashes, scales, dev counts and order,
  routes, device and limits. Dev hash starts with `9c3b91de`.
- `completed.json` and `report.json` agree apart from the parent fields
  `completed_sha256` and `total_s`. Verify `plan_sha256` and `files`.
  Expect `batches=32`, `questions=4096`, `changed=4088`, `controls=true`,
  `frozen=true`, staging times and peak allocated and reserved bytes.
- Each `batch-NN.npz` holds numeric arrays in donor order. Load with
  `allow_pickle=False`. Index, target and foil slots, labels, permutation,
  y, z, lengths and valid token counts are shared. Keys under
  `ARM/SIDE/ROUTE/` hold top IDs and both losses per space, RMS ratios,
  and route-specific measurements. For the real routes `a` holds all
  delimiter coefficients, `stem_*` starts at offset zero from the end
  (mask by lengths), and `suffix_*` holds sums over valid positions.
- Verify four arm JSONs against `arms`. Inspect `selection` under each side,
  replay and reconstruction maxima, small norms and oracle norm agreement.
  Compare `restricted` and `full` scores and intervals. The restricted
  `pre_signal` requires positive lower bounds on both margin improvements,
  pre B and B gain, positive point estimates in both directions and lower
  mean matched NLL. Read `pre_checks` alongside scale, null and absolute
  accuracy. A small effect alone does not establish practical retrieval.

If only oracle routing works, inspect learned addressing. If margin rises
without binding, inspect mixture interference and the output path. If
forced routing also fails, isolate decoding and scale first. Stop for
review in every case. The recall gate remains unchanged.

Retain the run directory, journal, worker stack log, stdout, stderr,
return code and occupancy record even after interruption. Return partial
files on failure and leave the original weights on the GB10.
