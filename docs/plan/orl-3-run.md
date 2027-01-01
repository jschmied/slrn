# Running the ORL-3 transfer study

Use the [frozen protocol](orl-3.md) including its pre-draw host amendment. The dispatcher owns an
exclusive GB10 with one visible sm_121 GPU, four pinned host cores,
6 GiB host and 4 GiB device, an 8 GiB combined ceiling and a 60-minute
wall including intake and audit. Keep clocks and power policy fixed.
Set `CPUS` to four distinct IDs from the allocation, `L` to the private
ledger/slrn directory and `RAW` to the retained formal I-038 raw.jsonl.gz.
Use fresh outputs on an executable filesystem. Run from the repository root
with its CUDA-enabled Python environment. Keep all receipts private.

## Smoke first

```bash
export NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
common=(--raw "$RAW" --stage1-root "$L/ec4/root"
        --core-root "$L/ec4/s2root" --x1-root "$L/ec5-B6b-A/root")
taskset -c "$CPUS" python -B -m slrn.orl3 "${common[@]}" \
    --smoke --out "$L/orl3-smoke.json"
```

The runner uses g++ with `-O3 -std=c++17 -mcpu=native -fPIC -shared
-pthread -fopenmp` and CUDA 13 nvcc with `-O3 -std=c++17 -arch=sm_121
--shared -Xcompiler=-fPIC`. It compiles into the output side directory.
The host needs Linux procfs, nvidia-smi, AArch64 NEON and four distinct
OpenMP places. The macOS test build uses C++ threads for fixture checks.

Only 891823 is used for smoke. Report the printed projection before
exposure. A completed smoke with `fits=false` is a resource stop.
The projection uses one calibration rule for every setting and Q, a
six-rule control block for each native and direct setting and the last
entry of each external grid for control costs. It prices the slowest
measured setting in each tunable family for the continuation, both native
series, the full grid before shared groups, measured loading and warmup,
100 seconds plus one probe sweep for selection, I/O and recount, and 25%
headroom. The second check uses elapsed time and the fixed native winner.
Smoke is a forecast. The runner enforces the memory ceilings at sample points. The runner samples process PSS, RSS, available system memory,
CUDA allocator peaks and nvidia-smi. GPU event intervals include host
launch gaps. They do not measure SM utilization.

At intake sample the supervisor and checkpoint verifier. At service
boundaries sample the supervisor and all five resident workers. Host
usage is summed Linux PSS, with verifier peak RSS also a floor. Device
usage is the larger of summed CUDA allocator reserved peaks and summed
numeric nvidia-smi process readings for those PIDs (MiB × 2²⁰). Allocated
bytes are already included in reserved. Nonnumeric driver readings supply
no extra bytes. The cap adds the running host and device maxima, even
if they occur at different times or overlap in unified memory. Some driver context
bytes and spikes between samples can escape detection. The dispatcher
checks MemAvailable ≥ mem_gb + 20 GB at admission only (mem_gb 10).
It has no per-job cgroup cap on this host. The operator reported over
100 GB headroom before the amendment. Record actual MemAvailable at
run time. Free memory reduces OOM risk without certifying peak usage.
The affinity logged by each worker is its main thread's mask. The compiled
four-thread call separately verifies four distinct singleton CPU masks.

## Formal execution

Use this invocation only for the authorized draw with the original
reservation ledger in `LOG`, the same source, inputs, affinity and tools.

```bash
taskset -c "$CPUS" python -B -m slrn.orl3 "${common[@]}" \
    --smoke-report "$L/orl3-smoke.json" --exposure-log "$LOG" \
    --out "$L/orl3-formal.json"
```

The guard locks the ledger and marks 891852 before development generation.
It independently marks 891855 only after the freeze and resource recheck.
Preserve partial outputs on any failure. A drawn root cannot be retried.
A failed required path stops the comparison. A negative decision after
deferral leaves external study costs unmeasured. If continuation is
necessary, the external workers receive only the saved development inputs
during search. The selector receives their development medians' source
rounds and storage estimates. The original direct comparisons remain binding.

## Inspect and recount

Keep each JSON file with its sibling `.json.d` directory. The event file
is gzip JSON Lines. Each row contains an operation key, a result and host
service seconds. Time keys include setting, block, case, Q and round.
Negative rounds are warmups. Each interval retains one complete output
plus its repetition count after checking byte equality. Timed outputs
encode state or 8, first hit or zero, and actual consumed length. Trace
padding is 255. Control digests cover outputs and live prefixes through
relabeling, replacement and restoration. The report lists per-block
C and D comparisons, archive totals and task counts in block, case, Q,
length, kind, sample count, reads and hits order.

```bash
python -B -m slrn.orl3 --recount "$L/orl3-formal.json" --raw "$RAW"
```

Recount verifies the raw export against the saved manifest and replays
the recorded requests, checks and timing decisions without a ledger,
new random draws, compilation or GPU execution. Require a complete
receipt and successful independent audit before publishing. Report the
exact supplier, adapter, frozen core and comparator scope separately.
