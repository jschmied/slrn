## 8. Decisions and run report

| Gate | Required | If not met |
|---|---|---|
| G0 | T0/T1, data generator, preflight and leakage control work. | Fix infrastructure or data. |
| G1 | State/scan parity, FP32 decay, commit/reset and gradients correct. | No performance interpretation; repair the reference first. |
| G2a | Per arm: T0 solves at 512, T1 far is at chance level; seven A-K variants or ten A-T configurations incl. D0-L/D1-L-P1/P2/L16-L checked with the planned 4M or common 10M budget. | Check baseline/training; on a D0/D1 floor effect, analyze state/binding/decay controls and crosstalk, no H2 verdict. |
| G2b | H1, H2-K, H2-T-seen/holdout at 512 according to paired criteria; D0-L and D1-L with ridge, for D1-L both permutations in the time arm; T0 and mandatory L16-L per split, cross-candidate/gain diagnostics, AT-Spacing and AT-RandomNear (secondary), separate curves and H-Bind/H-Decay/H2a. | State a negative or inconclusive finding explicitly; further architecture changes only as new controls. |
| G2-E | E1 separately at 2048/8192, known vs. new lags, same pair count. | Report the extrapolation limit; do not change H1/H2 retroactively. |
| G2c | Binding/overwrite diagnostics, place the signal on the raw-token task. | Repair the binding/write mechanism; keep G2a documented separately. |

**Run report schema (example A-K, all values pending; separate run per task arm):**

```yaml
run_id: D1_AK_s11_v011
load_policy: full_load # A-K primary cells; sequence_load secondary
load_at_query_counts: null # per scored query
precision_status: null # reached / not_reached (7.1)
git_commit: "<hash>"
dataset_manifest: "<hash>"
seed: 11
stage: A
task: A-K
variant: D1
frequency_permutation_seed: 314159
write_formula: multiplicative_tanh_product
read_formula: tied_key_hadamard_before_projection
phase_alignment: false # legacy plain phase only, never together with ridge
lag_decoder: none # D0-L/D1-L/L16-L: shared_ridge_rule
legendre_order: null # L16-L: 16
legendre_window: null # L16-L: 512
legendre_payload_channels: null # L16-L: 16
phase_permutation_factor: P1
phase_permutation_indices: [10,15,9,12,3,4,14,2,6,13,5,8,11,1,0,7]
lag_ridge_lambda: null
lag_condition_number: null
lag_response_metrics: null
cross_candidate_matrix_seen: null
cross_candidate_matrix_holdout: null
cross_candidate_median: null
cross_candidate_max: null
spacing_curve_s1_to_64: null # algebra, ratios per target/side, gain
spacing_manifest_hash: null # AT-Spacing only, separate from AT2
spacing_eval_by_s_offset_side: null # counts, accuracy, paired CI, target gain
spacing_distance_to_nearest_train_offset: null # query and competing lag, nearest train offset / distance
spacing_distance_to_primary_holdout: null # descriptive, not train distance
spacing_within_model_delta_vs_s32: null # s8/16 minus s32; accuracy pp, NLL, interference, all / anchor only
spacing_between_model_delta_of_deltas: null # D1-L P1/P2 vs L16-L; descriptive, within-cell pairing
random_nearest_write_bins: null # AT-RandomNear, 1-4 / 5-16 / >16 / NA; by N/seed/split/lag/model
random_nearest_write_side: null
random_nearest_write_paired_interference: null
write_norm_target: null
write_norm_candidates: null
state_norm_pre_read: null
read_norm_post_lag: null
read_norm_post_projection: null
residual_norm: null
empirical_target_gain: null
empirical_candidate_interference_ratio: null
empirical_other_interference_ratio: null
legendre_paired_delta_pp: null # secondary
paired_permutation_contrast_pp: null # A-T summary
public_offsets: null # A-T: train [128,160,192,224], holdout [144,176,208]
offset_split: null # A-T: seen / holdout
heldout_manifest_hash: null
feature_interface: direct_shared_key_value
decay: fixed_logspaced
parameters_total: null
parameters_active: null
state_bytes_expected: null
state_bytes_measured: null
write_rms_norm: null
state_rms_norm: null
key_gram_offdiag_rms: null
readout_crosstalk_signal_rms: null
train_positions: null
train_queries: null
optimizer_updates: null
positions_per_s: null
train_wall_s: null
validation_query_nll: null
test:
  test_group: A2_H2_K # A-T: AT2_seen / AT2_holdout, D1-L vs D0-L primary, N2/4, both P1/P2
  train_context: 512
  context: 512
  pairs: 4
  lag_bin: "128-255"
  independent_sequences: null
  queries: null
  exact_match: null
  compared_to: D0
  paired_delta_pp: null
  ci95_lower_pp: null
  ci95_upper_pp: null
  simultaneous_ci98_333_lower_pp: null
  simultaneous_ci98_333_upper_pp: null
  discordant_pairs: null
capacity_curve:
  context: 512
  lag_bin: "128-255"
  tested_pair_counts: [1, 2, 4, 8, 16, 32, 64, 128]
  exact_match: null  # output per pair count as list / CSV
  k90: null
  k50: null
  floor_ceiling_flag: null
extrapolation:
  frozen_checkpoint: null
  test_group: null  # A3-L, A3-D, A4-L, A4-D
  exact_match: null
  delta_vs_matched_512_pp: null
performance:
  persistent_context_bytes: null
  kv_bytes: null
  state_bytes: null
  peak_allocated_bytes: null
  prefill_ms_p50: null
  decode_ms_p50: null
  decode_ms_p95: null
decision: pending
notes: ""
```

null means not measured and must not be analyzed as a zero value. Log failed runs as well. Store raw data per query and sequence ID for paired statistics; comparison.csv contains one row per run/benchmark configuration. Do not summarize results only over the most successful seeds.

---
