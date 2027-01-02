# Roadmap · integrated reasoning (IG-1–IG-5, D) · 2027-01-02

Owner steering of 2027-01-02 (afternoon): build SLRN into a trainable system that learns
representations, computes iteratively in them, acquires and retains rules, and decides when
it is done. This page orders the work. Designs, baselines and prices live in the IG
documents (R-035 onward); this page links them as they land and never overrides them.

[Cell, depth screen and prices](integrated-reasoning.md) ·
[Mechanism tests and extraction](integrated-mechanisms.md) ·
[Frozen receiver protocol](integrated-bridge.md) · [Atlas](../research/ATLAS.md)

## Where the reset left us

| Line | Outcome | What it means for IG |
|---|---|---|
| I-042–I-050 (D6 ladder, decode, radius, metric, coordinates) | Optimization gaps, not harness faults; radial and directional failures separate; a blind chart rescues hiddenD | IG-1 keeps direction, magnitude and residual as separate state parts |
| I-043, I-046, I-051, I-055 (AS-1, AS-2) | Adaptive querying beats fixed, rarely greedy | Query-conditioned retrieval in IG-1 must earn its place against greedy |
| I-052–I-054 (AS-4) | Two-sided finite extraction covers more than either arm; twins block unconditional discovery | IG-5 extraction must report refusals, not only fits |
| I-056, I-057 (AS-3) | Reader reuse saves 6–10 %, no learned advantage | Transfer is not a selling point yet |
| I-058 and [I-060](../results/i060-2027-01-02/README.md) | +18.75 pp single-start; **0 pp** once the comparator gets multistart | A learned-representation win must survive a competently optimized classical baseline |
| I-059 (C interface) | Extracted rules write into the frozen I-032 core and edit reversibly | X2 memory is usable as IG-1's editable memory; interface credit only |

## Order

1. **Now, no compute:** the seven deliverables. Architecture and spec (D1), IG-1/IG-2 proposal with
   matched GRU, recurrent MLP, looped Transformer and SSM (D2), IG-3/IG-4 assessment (D3), IG-5
   extraction strategy (D4), LLM-bridge protocol (D5), Atlas entries, and prices (D7).
2. **First experiment: IG-2 depth extrapolation with the minimal IG-1 cell.** A variable-depth task
   family with independently verified answers (e.g. composition of hidden permutations or reachability
   with depth k). Train at depth ≤ K, test to ≥ 4K. Report accuracy by iteration count, distance to
   the verified solution per iteration, recovery from perturbed intermediate states, information added
   per iteration, and HALT timing, for every arm at matched parameters and compute. Inexpensive CPU or
   sub-GPU-hour scale; runs on arrival once tests and smoke pass.
3. **IG-1 ablations on the same task:** direction/magnitude/residual separation, editable X2 memory
   on and off, query-conditioned retrieval vs fixed, the mode-interaction mechanism on and off, and
   real-valued vs structured operators. A negative result for one geometry closes that geometry only.
4. **P1, only after a capability signal in 2–3:** IG-3 (spectral modes in computation, with phase,
   resonance, restoration and persistence ablations), IG-4 (operator-family selection against an
   equal-capacity mixture of experts), IG-5 (distilling the successful cell into a compact program,
   checked on extrapolation and counterfactuals), then D on a small frozen LLM with causal evidence
   that later layers use the module.
5. **More compute** is requested only with a controlled signal and a price (steering rule).

## Measurement rules for every IG run

- Capability, sample efficiency, parameter efficiency and runtime are separate columns.
- Every classical or conventional comparator gets the same optimizer care (multistart, equal
  budgets) as the SLRN arm; I-060 is why.
- No new small exhaustive-enumeration benchmarks except as correctness controls.
- Train-depth vs test-depth and in- vs out-of-distribution are reported separately.
