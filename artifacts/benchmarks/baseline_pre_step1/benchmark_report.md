# SeepageRL Versioned Model Benchmark & Tracking Report

- **Generated (UTC):** `2026-12-30T15:54:33Z`
- **Training:** `120` multi-scenario episodes (`360.0s` each)
- **Held-Out Evaluation:** `5` CRN seeds × `5` scenarios (`360.0s`)

## Version Comparison Summary

| Version | Algorithm | Size/Class | Starvation | Policy Switch | XAI | PCU Delay (s) | Mean Delay (s) | TP (PCU/s) | W_max (s) | Starved Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_fixed_timer` | Fixed-Time Cycle (11s/leg) | No | No | No | No | 47.72 | 45.25 | 0.411 | 213.0 | 0.2117 |
| `v2_webster` | Webster PCU-Split Fixed Cycle (6-16s) | Yes | No | No | No | 39.67 | 38.28 | 0.462 | 197.0 | 0.1765 |
| `v3_tabular_pcu` | Tabular SMDP Q-Learning (PCU + Wait Bins + EDF) | Yes | Yes | Yes | No | 33.48 | 31.99 | 0.477 | 160.0 | 0.1068 |
| `v4_frap_unmasked` | Pairwise-FRAP Multi-Objective SMDP (No EDF Mask) | Yes | No | Yes | Yes | 50.29 | 48.72 | 0.386 | 299.0 | 0.1895 |
| `v5_frap_morl_edf` | Pairwise-FRAP Multi-Objective SMDP + C-GPI + EDF + Counterfactual XAI | Yes | Yes | Yes | Yes | 32.45 | 31.30 | 0.475 | 169.0 | 0.1126 |
| `v6_dqn_pcu` | Continuous 44-D Size/Class DQN + EDF Mask | Yes | Yes | No | No | 31.79 | 30.64 | 0.480 | 144.0 | 0.1064 |

## Version Progression & Improvement Notes

### `v1_fixed_timer` (base_non_adaptive)
- **Weights:** `C:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\weights\v1_fixed_timer.pkl` (SHA256: `19ee85b98ec30b8f...`)
- Base timer ignores vehicle size/class and starvation queues; establishes baseline delay & starved share.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.

### `v2_webster` (base_classical_pcu)
- **Weights:** `C:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\weights\v2_webster.pkl` (SHA256: `5eb20d588b69db65...`)
- Uses static scenario PCU arrival demand and heavy-vehicle lag for cycle splits, but lacks real-time queue adaptation.
- vs Base (v1_fixed_timer): PCU delay delta = -8.05s (-16.9%), starved share delta = -0.0352, peak wait = 197.0s vs 213.0s.
- vs Previous (v1_fixed_timer): PCU delay delta = -8.05s, mean starved vehicles delta = -5.20.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.

### `v3_tabular_pcu` (base_rl_pcu)
- **Weights:** `C:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\weights\v3_tabular_pcu.pkl` (SHA256: `23f42896e7136e55...`)
- Base RL policy using discretized queue PCU bins and EDF starvation mask without explicit seepage clearance dynamics.
- vs Base (v1_fixed_timer): PCU delay delta = -14.23s (-29.8%), starved share delta = -0.1049, peak wait = 160.0s vs 213.0s.
- vs Previous (v2_webster): PCU delay delta = -6.19s, mean starved vehicles delta = -9.72.

### `v4_frap_unmasked` (ablation_no_starvation_mask)
- **Weights:** `C:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\weights\v4_frap_unmasked.pkl` (SHA256: `2dd99588490cbc89...`)
- Adds class seepage clearance & Pairwise-FRAP C-GPI policy switching, isolating why EDF starvation control is required.
- vs Base (v1_fixed_timer): PCU delay delta = +2.57s (+5.4%), starved share delta = -0.0222, peak wait = 299.0s vs 213.0s.
- vs Previous (v3_tabular_pcu): PCU delay delta = +16.81s, mean starved vehicles delta = +11.28.
- Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.
- **Policy Switching (`S3_FREIGHT`):**
  - `balanced`: PCU Delay=47.96s (2W=31.46s, Bus=44.32s, Truck=56.79s)
  - `commuter_priority`: PCU Delay=51.35s (2W=49.24s, Bus=56.87s, Truck=51.60s)
  - `freight_priority`: PCU Delay=47.81s (2W=44.98s, Bus=57.06s, Truck=45.88s)
  - `heavy_freight_priority`: PCU Delay=43.66s (2W=43.43s, Bus=42.09s, Truck=45.43s)

### `v5_frap_morl_edf` (primary_proposed_model)
- **Weights:** `C:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\weights\v5_frap_morl_edf.pkl` (SHA256: `14ab5ec4061f37b6...`)
- Full proposed controller integrating size/class seepage clearance, EDF starvation shield, zero-retraining policy switching, and explainability.
- vs Base (v1_fixed_timer): PCU delay delta = -15.27s (-32.0%), starved share delta = -0.0991, peak wait = 169.0s vs 213.0s.
- vs Previous (v4_frap_unmasked): PCU delay delta = -17.84s, mean starved vehicles delta = -10.32.
- **Policy Switching (`S3_FREIGHT`):**
  - `balanced`: PCU Delay=26.61s (2W=23.04s, Bus=28.27s, Truck=29.20s)
  - `commuter_priority`: PCU Delay=27.71s (2W=23.66s, Bus=30.13s, Truck=29.31s)
  - `freight_priority`: PCU Delay=26.59s (2W=24.38s, Bus=27.41s, Truck=29.06s)
  - `heavy_freight_priority`: PCU Delay=30.73s (2W=25.56s, Bus=33.66s, Truck=33.74s)

### `v6_dqn_pcu` (neural_continuous_baseline)
- **Weights:** `C:\Users\bindu\OneDrive\Desktop\final year project\adaptive-traffic-signal\artifacts\benchmarks\weights\v6_dqn_pcu.pkl` (SHA256: `d011bbda4f8db5b7...`)
- Neural function-approximation alternative operating on 44-D class/PCU/clearance features for single-profile efficiency.
- vs Base (v1_fixed_timer): PCU delay delta = -15.92s (-33.4%), starved share delta = -0.1053, peak wait = 144.0s vs 213.0s.
- vs Previous (v5_frap_morl_edf): PCU delay delta = -0.66s, mean starved vehicles delta = -1.16.
