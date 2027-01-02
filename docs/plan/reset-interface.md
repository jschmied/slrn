# C · X2 × X5 interface checks

**[Completed · I-059](../results/i059-2027-01-02/README.md).** The frozen core matched direct execution on 36,720 programs.
Editing B changed 900 answers per layout and preserved every unrelated
answer. Search was external and the program supplied stop flags.

[Owner decision](owner-decision-2027-01-02.md) · [R-014](../research/ideas/r-014.md)
· [R-033](../research/ideas/r-033.md) · [Runner](../../slrn/reset_interface.py)

**Engineering only.** Connect the verified finite two-sided generator
export from [I-052](../results/i052-2027-01-02/README.md) to the frozen
[I-032](../results/ec4-phaseB-2026-12-28/README.md) B6b-B slot-factored
executor. This exercises the analytical export interface on discrete
rules. The continuous SU(2) checkpoint and native continuous execution
are outside this test. Supplied structures and open fixtures give no
discovery or generalization credit.

## Contract

- In each I-052 layout observe the first seven outputs of each of two
  permutations. Independently enumerate all unrestricted completions.
  Require one, fit the two-sided generator, verify its bytes by independent
  quaternion arithmetic and expand only via the executable loader.
  Direct solving uses the unrestricted completion. The simulator checks
  the two inputs separately. No action table enters the frozen weights.
- Store commuting A,B and the unrelated two-orbit pair in operation
  slots 0–3. The B6b-B core starts at zero. Three public instructions
  using XOR 1, 2, 4 or identity (slots 4–7) set the requested start.
  Graph addresses advance along a fixed chain, independent of the
  branch output. Each graph contains only setup, word and stop flags.
  Require unique addresses, exact halting and unique decoded states.
- Enumerate every binary word of lengths 0–7 from all eight starts on
  both rule pairs. This is 4,080 programs per stage. External enumeration
  takes the first word for each destination using native outputs. The
  same search runs on direct answers. Every reachable pair admits a
  simple path of length ≤7. Independently check all 128 shortest paths
  or impossibility claims by graph distances and witness replay.
- Refuse a six-output-per-action ambiguous impostor and a uniquely
  identified outside rule unsupported by the generator class. Preserve
  memory in both cases. Edit only B to its dihedral counterpart, compare
  changed cells bytewise, require a changed primary answer and preserve
  every unrelated answer. Restore B and require the original memory
  hash and answers. Run all programs before, during and after the edit.
  Require identical core state throughout. A mismatch invalidates the run.

## Reproduction

One CPU thread, 4 GiB, 720 seconds per invocation, no new seed.
Use the archived 891601 B6b-B final.pt. The runner checks SHA-256
`10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d`
before weights-only loading. Identity smoke and three formal layouts
use fresh paths. The optional native pytest uses the same environment
variable. Timings are descriptive and include external search. No speed
verdict. The direct and native arms share the query list and verification.

```sh
export SLRN_B6B_CHECKPOINT="$HOME/notes/ledger/slrn/ec4/s2root/ec4-s2-891601-B6b-B/final.pt"
python -m slrn.reset_interface --smoke --checkpoint "$SLRN_B6B_CHECKPOINT" --out interface-smoke.json
python -m slrn.reset_interface --open --checkpoint "$SLRN_B6B_CHECKPOINT" --out interface.json
```
