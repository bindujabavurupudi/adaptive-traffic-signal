# SeepageRL Versioned Model Benchmark & Tracking Report

- **Generated (UTC):** `2027-01-01T15:08:39Z`
- **Training:** `120` multi-scenario episodes (`360.0s` each)
- **Held-Out Evaluation:** `5` CRN seeds × `5` scenarios (`360.0s`)

## Version Comparison Summary

| Version | Algorithm | Size/Class | Starvation | Policy Switch | XAI | PCU Delay (s) | Mean Delay (s) | TP (PCU/s) | W_max (s) | Starved Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_fixed_timer` | Fixed-Time Cycle (11s/leg) | No | No | No | No | 48.15 | 46.10 | 0.410 | 213.0 | 0.2210 |
| `v2_webster` | Webster PCU-Split Fixed Cycle (6-16s) | Yes | No | No | No | 40.02 | 38.77 | 0.461 | 196.0 | 0.1805 |
| `v3_tabular_pcu` | Tabular SMDP Q-Learning (PCU + Wait Bins + EDF) | Yes | Yes | Yes | No | 34.65 | 32.95 | 0.474 | 154.0 | 0.1158 |
| `v4_frap_unmasked` | Pairwise-FRAP Multi-Objective SMDP (No EDF Mask) | Yes | No | Yes | Yes | 47.22 | 45.48 | 0.397 | 299.0 | 0.1812 |
| `v5_frap_morl_edf` | Pairwise-FRAP Multi-Objective SMDP + C-GPI + EDF + Counterfactual XAI | Yes | Yes | Yes | Yes | 34.85 | 33.64 | 0.472 | 159.0 | 0.1240 |
| `v6_dqn_pcu` | Continuous 44-D Size/Class DQN + EDF Mask | Yes | Yes | No | No | 33.73 | 32.28 | 0.478 | 152.0 | 0.1102 |

## Version Progression & Improvement Notes

### `v1_fixed_timer` (base_non_adaptive)
- **Weights:** `c:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\step1_eval\weights\v1_fixed_timer.pkl` (SHA256: `19ee85b98ec30b8f...`)
- Base timer ignores vehicle size/class and starvation queues; establishes baseline delay & starved share.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.

### `v2_webster` (base_classical_pcu)
- **Weights:** `c:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\step1_eval\weights\v2_webster.pkl` (SHA256: `5eb20d588b69db65...`)
- Uses static scenario PCU arrival demand and heavy-vehicle lag for cycle splits, but lacks real-time queue adaptation.
- vs Base (v1_fixed_timer): PCU delay delta = -8.13s (-16.9%), starved share delta = -0.0405, peak wait = 196.0s vs 213.0s.
- vs Previous (v1_fixed_timer): PCU delay delta = -8.13s, mean starved vehicles delta = -5.96.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.

### `v3_tabular_pcu` (base_rl_pcu)
- **Weights:** `c:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\step1_eval\weights\v3_tabular_pcu.pkl` (SHA256: `1253c1600145c825...`)
- Base RL policy using discretized queue PCU bins and EDF starvation mask without explicit seepage clearance dynamics.
- vs Base (v1_fixed_timer): PCU delay delta = -13.50s (-28.0%), starved share delta = -0.1052, peak wait = 154.0s vs 213.0s.
- vs Previous (v2_webster): PCU delay delta = -5.37s, mean starved vehicles delta = -9.04.

### `v4_frap_unmasked` (ablation_no_starvation_mask)
- **Weights:** `c:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\step1_eval\weights\v4_frap_unmasked.pkl` (SHA256: `9951f24d31e39e11...`)
- Adds class seepage clearance & Pairwise-FRAP C-GPI policy switching, isolating why EDF starvation control is required.
- vs Base (v1_fixed_timer): PCU delay delta = -0.93s (-1.9%), starved share delta = -0.0398, peak wait = 299.0s vs 213.0s.
- vs Previous (v3_tabular_pcu): PCU delay delta = +12.58s, mean starved vehicles delta = +8.72.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- **Policy Switching (`S3_FREIGHT`):**
  - `balanced`: PCU Delay=41.03s (2W=35.77s, Bus=31.48s, Truck=49.42s)
  - `commuter_priority`: PCU Delay=53.10s (2W=41.65s, Bus=59.17s, Truck=51.50s)
  - `freight_priority`: PCU Delay=32.76s (2W=27.20s, Bus=34.79s, Truck=32.77s)
  - `heavy_freight_priority`: PCU Delay=29.56s (2W=26.32s, Bus=30.73s, Truck=30.99s)

### `v5_frap_morl_edf` (primary_proposed_model)
- **Weights:** `c:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\step1_eval\weights\v5_frap_morl_edf.pkl` (SHA256: `c8149b3abf737277...`)
- Full proposed controller integrating size/class seepage clearance, EDF starvation shield, zero-retraining policy switching, and explainability.
- vs Base (v1_fixed_timer): PCU delay delta = -13.29s (-27.6%), starved share delta = -0.0970, peak wait = 159.0s vs 213.0s.
- vs Previous (v4_frap_unmasked): PCU delay delta = -12.37s, mean starved vehicles delta = -7.52.
- **Policy Switching (`S3_FREIGHT`):**
  - `balanced`: PCU Delay=28.99s (2W=26.38s, Bus=31.54s, Truck=29.70s)
  - `commuter_priority`: PCU Delay=30.25s (2W=26.38s, Bus=30.44s, Truck=31.96s)
  - `freight_priority`: PCU Delay=29.41s (2W=21.68s, Bus=31.18s, Truck=32.28s)
  - `heavy_freight_priority`: PCU Delay=29.33s (2W=24.74s, Bus=32.33s, Truck=29.27s)

### `v6_dqn_pcu` (neural_continuous_baseline)
- **Weights:** `c:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\step1_eval\weights\v6_dqn_pcu.pkl` (SHA256: `135f494604e6f115...`)
- Neural function-approximation alternative operating on 44-D class/PCU/clearance features for single-profile efficiency.
- vs Base (v1_fixed_timer): PCU delay delta = -14.41s (-29.9%), starved share delta = -0.1108, peak wait = 152.0s vs 213.0s.
- vs Previous (v5_frap_morl_edf): PCU delay delta = -1.12s, mean starved vehicles delta = -2.08.
