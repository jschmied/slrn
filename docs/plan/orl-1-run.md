# ORL-1 S1 runner

This implements the [S0 lock](orl-1.md) at `0d2d184` for RFC 166 and R-030.
Use a fresh Python process on a POSIX host with NumPy, SciPy and CPU PyTorch.
Run from the repository root. Keep the receipt and its sibling directory
outside the checkout. Use a private, existing directory for `$RUN`.

## Smoke and projection

```sh
python -B -m slrn.orl1 --smoke --out "$RUN/smoke.json"
```

Only 891823 generates smoke data. The two stages use separate tags. The
runner executes all four development blocks, four validation folds, the full
Nyström fits, every threshold, three refits and one simulated held block.
Each neural fit runs 12 updates. `projection` charges the observed cost plus
the remaining updates at the measured rate, allowing 1,000 updates for each
neural refit. It multiplies simulated held time by eight. Each stage uses the
larger of wall and process CPU time and adds 15% headroom. The projection is
an estimate. Smoke never awards A, B or C.

## Formal invocation by the draw owner

Only run this once the owner chooses to draw. It consumes reservations.

```sh
python -B -m slrn.orl1 --out "$RUN/formal.json" \
  --smoke-report "$RUN/smoke.json" --exposure-log "$LEDGER"
```

Run the smoke on the same host and source first. The runner checks pins,
the projection and both reservations before claiming development 891849.
It writes hashes for the development worlds, schedules as paid packets,
query lists and exact masks before fitting. Only clean development packets
enter the augmentation stream. Held 891851 is claimed separately after
selection, serialization, reload and freeze. It uses eight blocks. The
split check rejects repeated full labeled transition tables across clean
development and held cases. A failed stage leaves the ledger and partial
receipt in place. Never replace a seed or rerun a draw. Stage timers enforce
600, 1,800 and 1,200 seconds, with a combined wall and CPU limit of one hour
each. Python may deliver a timer late during a native call. The runner also
checks elapsed time when the stage returns.

## Reading the receipt

- `pins.json` identifies source files, environment, grids and ledger records.
  `development.json` and `sealed.json` contain the per-block commitments.
  Regenerate the exact inputs with `orl_world.cases`, `deck` and `queries` using
  the recorded root, stage 0 or 1 and zero-based block. Apply the saved
  label changes to existing packets and queries. Do not resample them.
- `attempts` records every fold and refit. Kernel settings share a factorization
  within each fold. `validation` pools primary out-of-fold counts by stratum.
  The tie break uses individual fit and prediction CPU, array bytes, grid
  index and then threshold order. `freeze.json` records the chosen policies
  and hashes of the three numeric NPZ models.
- `cv.jsonl.gz` contains out-of-fold submissions in block, case, labeling,
  arm, grid and threshold order within each key, followed by rule, maximum
  probabilities, endpoints and witnesses. Validation excludes the hidden
  outsider and action shuffle. All arms see every held packet.
- `raw.jsonl.gz` and `scores.jsonl.gz` share keys of the form
  `[block, case, budget, view, labeling]` followed by the method.
  Raw rows then give acquisition data and rule, three transported answer
  arrays, and optional direct recurrent endpoints. Hex encodes signed int8
  in C order. Rules have shape `(n,8,3)` in submitted labels. Zero maps means
  rejection. Answers use original labels, −1 for refusal or disagreement,
  −2 for rejection or empty support and −3 for trajectory padding.
  The arrays hold endpoints, paths including the start, then witness bit
  masks for both orders in each pair and each goal. Clean shapes are
  `(878,)`, `(65,878)` and `(48,)`. Plants use 18 edges and no witness tests.
  Only exact enumeration and the E-specific GF(2) check establish consensus.
- Score rows give group and pooled counts, rule checks and CPU seconds.
  `unused_checks` counts constraints left unchecked by a proposal, including
  all rows where a learned model conditions on observations without verifying
  them. `valid` is offline class membership and compatibility. `truth_match`
  compares the whole submitted map to the actual law. Neither alters outputs.
  For standalone storage include the interpreter and acquisition sources
  in `pins.source_bytes`, the fitted arrays or exact index, rule and confidence
  state, and any materialized XOR dictionary. `deploy` charges acquisition,
  typed verification and Q times median execution. `total` also includes
  tuning and refit once. Five alternating batch-one measurements use the
  same first depth-64 query. Plant lists have no depth-64 timing.
- `paired.jsonl.gz` compares ordered to each view at the same budget on
  original labels. It reports d1 and all 846 fixed words separately,
  including gains, losses and the intersection. `information` requires a
  positive d1 gain and no loss across each twin pair for every primary
  comparison. `information_both_members` also requires a gain for each
  member. The raw per-member contrasts remain visible if shuffled counts
  already identify one member.

The primary arm gate uses ordered at 64 steps. Accuracy requires the same
seven qualifying blocks across all clean subcases and labelings. Relabeling
and false-certainty vetoes apply across all eight primary blocks. Check
`verdict.status` and `complete` before interpreting any arm. Exact disagreement,
broken preflight, insufficient support and resource aborts cannot establish
a learned failure. `strongest_alternative` ranks passing alternatives first,
then vetoes, wrong commitments, fixed-list hits and Q64 cost. The separate
dominance test compares each subcase and labeling on paired passing blocks.
A strict control win stops the claim even on A. This runner authorizes no
transfer, further stage or GPU run.
