# SeepageRL Versioned Model Benchmark & Tracking Report

- **Generated (UTC):** `2027-01-01T16:18:15Z`
- **Training:** `600` multi-scenario episodes (`600.0s` each)
- **Held-Out Evaluation:** `5` CRN seeds × `5` scenarios (`360.0s`)

## Version Comparison Summary

| Version | Algorithm | Size/Class | Starvation | Policy Switch | XAI | PCU Delay (s) | Mean Delay (s) | TP (PCU/s) | W_max (s) | Starved Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_fixed_timer` | Fixed-Time Cycle (11s/leg) | No | No | No | No | 48.15 | 46.10 | 0.410 | 213.0 | 0.2210 |
| `v2_webster` | Webster PCU-Split Fixed Cycle (6-16s) | Yes | No | No | No | 40.02 | 38.77 | 0.461 | 196.0 | 0.1805 |
| `v3_tabular_pcu` | Tabular SMDP Q-Learning (PCU + Wait Bins + EDF) | Yes | Yes | Yes | No | 35.19 | 33.76 | 0.473 | 157.0 | 0.1195 |
| `v4_frap_unmasked` | Pairwise-FRAP Multi-Objective SMDP (No EDF Mask) | Yes | No | Yes | Yes | 33.89 | 33.57 | 0.466 | 212.0 | 0.1438 |
| `v5_frap_morl_edf` | Pairwise-FRAP Multi-Objective SMDP + C-GPI + EDF + Counterfactual XAI | Yes | Yes | Yes | Yes | 31.38 | 30.36 | 0.481 | 154.0 | 0.1039 |
| `v6_dqn_pcu` | Continuous 44-D Size/Class DQN + EDF Mask | Yes | Yes | No | No | 30.12 | 29.84 | 0.487 | 160.0 | 0.1087 |

## Version Progression & Improvement Notes

### `v1_fixed_timer` (base_non_adaptive)
- **Weights:** `artifacts\benchmarks\step2_eval\weights\v1_fixed_timer.pkl` (SHA256: `19ee85b98ec30b8f...`)
- Base timer ignores vehicle size/class and starvation queues; establishes baseline delay & starved share.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.

### `v2_webster` (base_classical_pcu)
- **Weights:** `artifacts\benchmarks\step2_eval\weights\v2_webster.pkl` (SHA256: `5eb20d588b69db65...`)
- Uses static scenario PCU arrival demand and heavy-vehicle lag for cycle splits, but lacks real-time queue adaptation.
- vs Base (v1_fixed_timer): PCU delay delta = -8.13s (-16.9%), starved share delta = -0.0405, peak wait = 196.0s vs 213.0s.
- vs Previous (v1_fixed_timer): PCU delay delta = -8.13s, mean starved vehicles delta = -5.96.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.

### `v3_tabular_pcu` (base_rl_pcu)
- **Weights:** `artifacts\benchmarks\step2_eval\weights\v3_tabular_pcu.pkl` (SHA256: `5e08918b4354f1b0...`)
- Base RL policy using discretized queue PCU bins and EDF starvation mask without explicit seepage clearance dynamics.
- vs Base (v1_fixed_timer): PCU delay delta = -12.95s (-26.9%), starved share delta = -0.1015, peak wait = 157.0s vs 213.0s.
- vs Previous (v2_webster): PCU delay delta = -4.82s, mean starved vehicles delta = -8.36.

### `v4_frap_unmasked` (ablation_no_starvation_mask)
- **Weights:** `artifacts\benchmarks\step2_eval\weights\v4_frap_unmasked.pkl` (SHA256: `dbb8da9f74000d42...`)
- Adds class seepage clearance & Pairwise-FRAP C-GPI policy switching, isolating why EDF starvation control is required.
- vs Base (v1_fixed_timer): PCU delay delta = -14.26s (-29.6%), starved share delta = -0.0772, peak wait = 212.0s vs 213.0s.
- vs Previous (v3_tabular_pcu): PCU delay delta = -1.30s, mean starved vehicles delta = +2.84.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- **Policy Switching (`S3_FREIGHT`):**
  - `balanced`: PCU Delay=27.17s (2W=29.12s, Bus=29.54s, Truck=25.75s)
  - `commuter_priority`: PCU Delay=25.84s (2W=29.09s, Bus=28.77s, Truck=24.05s)
  - `freight_priority`: PCU Delay=26.93s (2W=31.56s, Bus=27.18s, Truck=25.88s)
  - `heavy_freight_priority`: PCU Delay=26.93s (2W=31.56s, Bus=27.18s, Truck=25.88s)

### `v5_frap_morl_edf` (primary_proposed_model)
- **Weights:** `artifacts\benchmarks\step2_eval\weights\v5_frap_morl_edf.pkl` (SHA256: `e2795633bcb01622...`)
- Full proposed controller integrating size/class seepage clearance, EDF starvation shield, zero-retraining policy switching, and explainability.
- vs Base (v1_fixed_timer): PCU delay delta = -16.77s (-34.8%), starved share delta = -0.1171, peak wait = 154.0s vs 213.0s.
- vs Previous (v4_frap_unmasked): PCU delay delta = -2.51s, mean starved vehicles delta = -5.28.
- **Policy Switching (`S3_FREIGHT`):**
  - `balanced`: PCU Delay=27.47s (2W=25.92s, Bus=27.74s, Truck=29.61s)
  - `commuter_priority`: PCU Delay=25.65s (2W=27.16s, Bus=27.89s, Truck=25.73s)
  - `freight_priority`: PCU Delay=27.70s (2W=26.08s, Bus=27.82s, Truck=29.54s)
  - `heavy_freight_priority`: PCU Delay=27.70s (2W=26.08s, Bus=27.82s, Truck=29.54s)

### `v6_dqn_pcu` (neural_continuous_baseline)
- **Weights:** `artifacts\benchmarks\step2_eval\weights\v6_dqn_pcu.pkl` (SHA256: `f74e7287cc1b1382...`)
- Neural function-approximation alternative operating on 44-D class/PCU/clearance features for single-profile efficiency.
- vs Base (v1_fixed_timer): PCU delay delta = -18.02s (-37.4%), starved share delta = -0.1123, peak wait = 160.0s vs 213.0s.
- vs Previous (v5_frap_morl_edf): PCU delay delta = -1.25s, mean starved vehicles delta = +0.76.
