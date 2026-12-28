# Exp 6 CPU runbook

Read [the registration](exp6.md) before running. Start at SLRN
850f6245e80a8459a82b03b456eeed8f0cfc7f4e in a private clone.
The first new commit 5bde2e9 contains only the registration.
Set BUNDLE to the downloaded file and check its SHA-256 against the
delivery message. Use the existing SLRN Python 3.12 environment.

```sh
set -eu
test "$(git rev-parse HEAD)" = 850f6245e80a8459a82b03b456eeed8f0cfc7f4e
sha256sum "$BUNDLE"
git bundle verify "$BUNDLE"
git fetch --no-tags "$BUNDLE" refs/heads/exp6
git merge --ff-only FETCH_HEAD
python -m pytest -q -p no:cacheprovider tests/test_exp6.py
```

Set GRID to the original long-grid directory containing the four
`grid-confirm-D4-89110[3-6]-scalar-B-all-mixed-cold/final.pt` files.
Set RECEIPTS to an existing persistent directory outside the checkout
and outside GRID. Use the same idle CPU host for dev and full. Run via
the module entry point so it sets BLAS limits before NumPy loads.
No GPU, network, fitting or new dependencies are needed.

```sh
set -eu
test -d "${GRID:?}"
parent=$(mktemp -d "${RECEIPTS:?}/exp6.XXXXXXXX")
echo "$parent"
python -m slrn.exp6_run dev "$GRID" "$parent/dev"
```

This prints the projected CPU minutes from one timed dev block and its
verification. Keep the parent path for the queue. The projection omits
startup, calibration and bootstrap. It is an estimate of single-thread
elapsed time on this host. Allow for load and CPU frequency variation.

## Full run and automatic verification

```sh
python -m slrn.exp6_run full "$GRID" "$parent/full"
```

Use new output paths only. Keep stdout and stderr **outside** the
receipt directory. Preserve incomplete runs and every adverse result.
A successful process exit means verification completed. See
`report.json` for the decision. For read-only replay on the same host
and environment use `python -m slrn.exp6_run verify "$GRID" "$parent/full"`.
Archive the whole full directory unchanged and preserve the printed
manifest hash. Verification checks the file seals, calibration, source,
checkpoints, regenerated inputs and saved decisions, timing schedules,
per-block work, counts and bootstrap report. It cannot reproduce elapsed
times or measured memory peaks.

## Reading the outputs

* Each seed-block JSON contains raw mixed rounds in shuffled order,
  nanoseconds per batch of 128, and separate quality counts for both
  conditions. The NPZ contains paths and decoded symbols padded with −1,
  steps, stopped flags, answers and tie flags. Joint rejects ties and
  cap misses. A stopped row has no subsequent reads. Clean and mixed
  share graph structure. Reconstruct inputs with `slrn.exp6.block`.
* The common input is already a compact array of observations, indexed
  edges, HALT bits, start indices and a public dictionary. No graph row
  is decoded ahead of time. Timings include the build, live set, pointer
  and state initialization, online reads and trace writes through return.
  Row generation, weight loading, frozen compilation, hashes, scoring,
  profiling, disk I/O and resampling are outside the timed interval.
* Work uses two FLOPs per MAC, dense lookup and execution at actual
  visited counts, and leading-order QR and solve estimates. It excludes
  reductions for tie checks, softmax elementwise operations, integer
  control and indexing. Timings include them. Per-arm mixed memory is
  in bytes. Common inputs count once, even when keys back the store.
  Executor caches include all arrays used after frozen compilation.
  A separate tracemalloc pass estimates incremental peak workspace
  including build and outputs. Native BLAS scratch may be invisible.
  The manifest also records whole-process high-water RSS through the run.
* `by_seed` contains depth arrays in d1–8 order (96 each) and strict
  paired counts (128). `timing_and_quality_pass` is the numerical gate.
  `slot` includes the shared compiled scalar-B kernel. The fastest
  distinct slot result is diagnostic only. Both M8b and compiled use
  the same static map. Even a timing fluctuation in favor of one alias
  cannot establish a unique mechanism advantage. No streaming-write,
  raw discrete E1a or general hardware claim follows from this screen.
