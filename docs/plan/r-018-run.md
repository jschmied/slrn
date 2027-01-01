# Running [R-018](r-018-carrier.md)

Base `1766b5f`. Use the existing offline tfb2f environment on the exclusive
GB10 dispatcher. Keep the four pinned `pgN.txt` files in the books directory.
The ledger and outputs belong outside Git. Set `OUT` to an existing absolute
directory and `LEDGER` to the same authoritative exposure log for both seeds.
Use fresh report names. Run from the repository root in Bash.

```bash
inputs=(
  --snapshot "$HOME/models/Qwen--Qwen2.5-1.5B-Instruct"
  --recon-weights "$HOME/notes/ledger/slrn/adapter/s2/nr1/RES-RECON.safetensors"
  --diag-report "$HOME/notes/ledger/slrn/adapter/s2/diag1/report.json"
  --books "$HOME/notes/ledger/slrn/r018/books"
)
python -B -m slrn.r018 "${inputs[@]}" --smoke --out "$OUT/smoke.json"
python -B -m slrn.r018 --recount "$OUT/smoke.json"
```

Smoke uses 891823 and eligible token ranks 8,001–16,000. It runs all
three recipes, two warmup updates and ten timed updates each, 160
validation contexts, three synthetic banks, all retention windows and
200,000 resamples. Semantic success on synthetic labels carries no credit.
The JSON line before SMOKE reports the forecast including L, compute
ratios and BF16 ties resolved by FP32. Smoke counts scored rows with
multiplicity, including repeated verification and timing calls. The
backbone, normalized states and training loss paths keep tfb2f precision.
The extra BF16 comparison is disabled in formal scoring.

Only after a complete passing smoke and a clean recount on identical
sources and libraries, use the formal command once on the dispatcher.

```bash
python -B -m slrn.r018 "${inputs[@]}" --smoke-report "$OUT/smoke.json" \
  --exposure-log "$LEDGER" --out "$OUT/formal.json"
python -B -m slrn.r018 --recount "$OUT/formal.json"
```

The controller checks both reservations first and takes a separate
exclusive locked claim for 891857 before training generation and 891858
after B and C, the seal and a renewed forecast. Never rerun a consumed
root. Preserve the report and sibling `.evidence` directory together,
including on an unresolved stop. Keep the directory private until
completion. The automatic L branch has a training-only fit interface,
shares the process and receives no evaluation inputs. This is logical
isolation, without an OS sandbox. Recount reads saved artifacts, checks
hashes and recomputes the scores, paired thresholds, branch and parity.
It performs no fitting, GPU execution or generation.

## One continuation of the interrupted d22caa2 run (#7495)

Use the original dispatcher environment, input paths and absolute `OUT`
spelling recorded in both DRAWN entries. Keep `formal-prefix-SHA256SUMS`,
`formal.json` and `formal.json.evidence` together and unchanged. Run only
the following continuation and recount for this prefix.

```bash
python -B -m slrn.r018 "${inputs[@]}" --resume-from-evidence "$OUT/formal.json" \
  --exposure-log "$LEDGER"
python -B -m slrn.r018 --recount "$OUT/resume.json"
```

The controller verifies all 17 files against the pinned manifest, checks
the original reservations and DRAWN entries under a shared lock, and claims
`resume.json.evidence` once. Preserve that directory and `resume.json`
even on failure. The ledger stays read-only. The original smoke and formal
seconds count against the same budget.

Scoring uses copies of the saved B/C evaluations, text and resamples.
The controller writes `branch.json` before loading any model. Only RUN_L
rebuilds caches from the saved training and validation rows and reconstructs
the shared initializer with the single FP64 solve selected by the saved ridge
losses. The initial weights were never serialized. L follows the original
fit, reload, parity and saved-panel evaluation path. Recount verifies the
archived manifest, old source and exposure receipts from disk.

## Accounting and checks

- The full-size donor SDPA uses the native causal shape to preserve BF16
  kernel selection. Only its causal row 44 is kept. Both attention calls
  are charged. The independent split uses stock Qwen layers with K/V
  projection hooks. See `audit.json` for discrepancies and read traces.
- The operation ledger records dispatched matrix shapes and logical
  tensor traffic. It uses dense attention equivalents, scalar operation
  estimates and the FP64 solve model. These are estimates of arithmetic
  and logical bytes, distinct from hardware counters. The update trace
  uses the second warmup or second formal update. Steady wall uses the
  median of ten synchronized smoke updates or formal updates 3–125.
  Cache preparation, verification, shared fitting and evaluation are
  separately timed. The forecast scales measured fixed phases by work
  count and uses upper empirical p90 for update and control batches.
- Use the dispatcher wall limit as a backstop. The GB10 host gate uses peak
  sampled PSS. RSS is diagnostic. The device gate uses allocator high
  water plus context. Check both and their sum, reserving 1 GiB
  for context if the driver omits usage. The 600 s smoke and combined
  9,000 s ceilings include recounters within the controller. Sampling
  and Python alarms can lag a blocking native call.
- `scores.json` intervals are ordered 0.0125, 0.025, 0.975, 0.9875.
  Deltas use the same bootstrap draws. `*_OVER_TEXT` still requires
  independent replication. Only a valid miss can select the next arm.
  No formal result follows from a failed forecast or integrity check.

## I-040 integration and archival recount

Merge the results tip with `--no-ff` into the integration branch based
on `e73225b`. Its first-parent history from `1766b5f` contains the runner
(`7fe2705`), pre-draw accounting (`d22caa2`), sealed continuation
(`60515c6`) and the [I-040 record](../results/i040-2027-01-01/README.md).
One merge includes the full stack. Keep the G3 design and I-039 entry.
Check the merged tree with `python -B scripts/build_research_index.py --check`
and `python -B -m pytest -q tests/test_r018.py tests/test_research_atlas.py`.

Both draws and the one continuation are spent. The earlier commands
describe provenance. For archival verification use only `--recount` on
the completed `resume.json` with its evidence at `60515c6`. Preserve
the original mixed-read outputs as invalid diagnostics. Any future
correction must pair the same task across donors and test that mapping
independently. Keep it separate from the source-bound historical runner.
