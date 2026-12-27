# Exp 4 · M8b Protected Geometric Memory on the E1 Record Payload

CPU-first capacity, geometry, conditioning, and resident-state stress study on
`main` (`f56d0de`) for the primary SLRN objective: autonomous multi-hop routing
over protected geometric memory.

## Scope & Payload

- Exact E1 public record payload (`d_key = 48`, `d_val = 105`: `succ_0(48) +
  succ_1(48) + op_onehot(8) + halt(1)`), verified by `data.e1.interpret` with
  exact `D4` oracle execution and chained multi-hop pointer reads (retrieved
  successor pointer feeds the next query; op by argmax; HALT at `>= 0.5`).
- No eviction (`K <= 32 < d_key = 48`).

## Stores Compared

1. `slot_hard`: explicit slot store (`argmax_j q^T k_j -> V[j]`).
2. `slot_soft`: differentiable explicit slot store (`softmax(16 * q^T K) V`).
3. `additive`: current E1 linear bank (`M = K^T V`, linear read `q^T M`).
4. `ridge_1e2` & `ridge_1e1`: ridge pseudoinverse (`K^T (K K^T + lambda I)^{-1} V`).
5. `m8b_dual_stream`: actual M8b mechanism (`streaming_protected_writes` with
   `mode="dual"`, `r_max=K`, live `tau=0.999` cosine matching).
6. `m8b_dual_static`: static preassigned dual bank (`oracle_slots=arange(K)`),
   explicitly separated as a ceiling that bypasses the `tau=0.999` matcher.

## Full Resident-State Ledger Honesty

At `d_key = 48, d_val = 105` (FP32 = `4 B/float`):
- Explicit slot store (`K_slots + V_slots`): `612 * K` bytes (`2,448`–`19,584 B` for `K = 4..32`).
- Read-only matrix bank (`M_dual`, immutable E1a records): fixed `20,160 B`, breaking even with slots only at `K >= 33`.
- Mutable M8b (`M + K_buf + U_buf`): `20,160 + 384 * K` bytes (`21,696`–`32,448 B`), plus `192 * K` B QR workspace — never smaller than explicit slots for `K <= 48`.
