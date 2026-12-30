# SeepageRL: Streamlined Architecture & Stepwise Development Guide

## Core Scope (Only Required Features)

1. **Size- and Class-Based Traffic Control (Not Raw Vehicle Count):** Decisions use Passenger Car Units (`PCU`), physical road footprint ($\text{m}^2$), lateral two-wheeler seepage clearance time ($T_{\text{clear}}$), and heavy-vehicle startup inertia lag ($\tau_{\text{lag}}$) rather than unweighted vehicle counts.
2. **Starvation Control:** Deterministic hardware safety shield (`LegalPhaseShield`) paired with Earliest-Deadline-First (`HeuristicEDFScheduler`, $W_{\text{target}} = 60\,\text{s}$) bounds extreme waiting tails across approaches.
3. **Constraint / Policy Switching:** Zero-retraining multi-objective scalarization (`C-GPI`) across 4 canonical preference profiles: `balanced`, `commuter_priority`, `freight_priority`, and `heavy_freight_priority`.
4. **Explainability:** Exact counterfactual decision auditing (`explain_morl_decision`) computing scalar action margins, per-head Q-value contributions, Simplex weight-flip sensitivity, and `[p10, p50, p90]` conditional clearance bounds.

---

## Step 1: List of Vehicles Included

Defined as a single source of truth in [`src/seepagerl/config/dimensions.py`](../src/seepagerl/config/dimensions.py):

1. `bike` — Two-Wheeler (Motorbike / Scooter)
2. `rickshaw` — Three-Wheeler (Auto-Rickshaw)
3. `car` — Passenger Car
4. `bus` — Urban Transit Bus
5. `truck` — Heavy Commercial Truck

---

## Step 2: Average Road & Vehicle Dimensions

Grounded in IRC:106 / Indo-HCM 2017 mixed-traffic intersection priors (`DEFAULT_ROAD_DIMENSIONS`, [`configs/literature_parameters.json`](../configs/literature_parameters.json)):

### Average Urban Intersection Dimensions
- **Lane Width:** $3.50\,\text{m}$
- **Lanes per Incoming Approach:** $2$ ($7.00\,\text{m}$ approach width, $14.00\,\text{m}$ full corridor curb-to-curb)
- **Central Intersection Box:** $14.00\,\text{m} \times 14.00\,\text{m}$
- **Crosswalk Width:** $3.00\,\text{m}$
- **Front Two-Wheeler Seepage Zone Depth:** $3.00\,\text{m}$ ($21.00\,\text{m}^2$ reservoir behind stop line)
- **Turning Radius:** $7.00\,\text{m}$

### Vehicle Physical Dimensions & PCU Weights

| Class | Length (m) | Width (m) | Plan Footprint ($\text{m}^2$) | Min Gap (m) | Occupied Length (m) | PCU Weight | Seepage Capable | Heavy Blockage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bike` | 2.00 | 0.75 | 1.50 | 0.80 | 2.80 | **0.40** | Yes | No |
| `rickshaw` | 2.60 | 1.35 | 3.51 | 1.00 | 3.60 | **0.80** | Yes (partial) | No |
| `car` | 4.40 | 1.80 | 7.92 | 1.80 | 6.20 | **1.00** | No | No |
| `bus` | 10.50 | 2.45 | 25.73 | 2.20 | 12.70 | **2.20** | No | Yes |
| `truck` | 8.50 | 2.45 | 20.83 | 2.20 | 10.70 | **2.50** | No | Yes |

*Why count-based control fails:* Five motorbikes occupy $5 \times 1.50 = 7.50\,\text{m}^2$ ($2.0\,\text{PCU}$) and filter ahead to clear in a brief burst, whereas two buses/trucks occupy $46.56\,\text{m}^2$ ($4.7\,\text{PCU}$), block lateral seepage pores, and incur startup lag.

---

## Step 3: Algorithm & Policy Selection

- **Recommended Primary Algorithm:** **Factorized Pairwise-FRAP Multi-Objective SMDP Q-Learning (`PairwiseFRAPSMDPController`) with C-GPI Preference Switching & EDF Starvation Masking**.
- **Why this fits all 4 requirements natively:**
  1. **Size/Class Control:** Compares self-approach vs rival approaches using discretized clearance time $T_{\text{clear}}$ (computed directly from class composition, PCU demand, seepage rate, and heavy-vehicle lag), not raw queue length counts.
  2. **Starvation Control:** Strictly downstream of hardware `LegalPhaseShield` (3 s Yellow + 2 s All-Red), `HeuristicEDFScheduler` blocks phase choices that would push any waiting approach past $W_{\text{target}} = 60\,\text{s}$.
  3. **Policy Switching:** Stores 3-head Q-vectors $[Q_{\text{commuter}}, Q_{\text{fairness}}, Q_{\text{freight}}]$ across canonical policy profiles and evaluates $\arg\max_a \max_p Q^p(s,a)^\top \mathbf{w}$ live when the operator switches weights $\mathbf{w}$.
  4. **Explainability:** Enables exact linear decomposition of chosen vs runner-up actions and exact weight-space flip distance via `explain_morl_decision`.
- **Base & Comparison Lineup:** `FixedTimePolicy` (`v1`), `WebsterFixedPolicy` (`v2`), `TabularE0SMDPController` (`v3` base RL on PCU bins), `PairwiseFRAPSMDPController(use_edf=False)` (`v4` unmasked ablation), and `ContinuousDQNPolicy` (`v6` 44-D neural baseline).

---

## Step 4: Reward Function, Penalties & Parameters

Defined in [`src/seepagerl/control/objectives.py`](../src/seepagerl/control/objectives.py) (`compute_unbiased_smdp_cost_reward`), using strictly non-positive vector rewards $\mathbf{r} = -\mathbf{c} \le \mathbf{0}$ so extending empty greens cannot earn spurious positive reward:

1. **Head 0 — Commuter Delay & Wasted Green Cost:**
   $$c_{\text{comm}} = \frac{\sum \text{wait}_{\text{commuter}}}{60.0} + 0.12 \cdot t_{\text{wasted\_green}}$$
2. **Head 1 — System Fairness, Switch & Starvation Tail Cost:**
   $$c_{\text{fair}} = \frac{\sum \text{wait}_{\text{all}}}{80.0} + 0.15 \cdot \mathbb{I}[\text{switched}] + \frac{\max(0, W_{\max} - 60.0)}{40.0}$$
3. **Head 2 — Heavy Freight & Transit Delay Cost:**
   $$c_{\text{freight}} = \frac{\sum \text{wait}_{\text{bus,truck}}}{40.0}$$

- **Scalarization Profiles ($\mathbf{w} \in \Delta^2$):**
  - `balanced`: `(0.30, 0.50, 0.20)`
  - `commuter_priority`: `(0.70, 0.25, 0.05)`
  - `freight_priority`: `(0.05, 0.25, 0.70)`
  - `heavy_freight_priority`: `(0.05, 0.10, 0.85)`
- **Key Simulation & Physics Parameters:**
  - `S_BURST = 3.60 veh/s`, `S_SAT = 1.20 PCU/s`, `ALPHA_MAX = 0.75`, `TAU_SEEP = 12.0 s`, `TAU_LAG_MAX = 3.50 s`, `BETA_BLOCK = 1.50`
  - `YELLOW_DURATION = 3 s`, `ALL_RED_DURATION = 2 s`, `GREEN_MODE_SPECS = (3-6s, 4-11s, 5-16s)`
  - `GAMMA = 0.90` with continuous-time SMDP discount $\gamma^{\Delta t / 5.0}$.

---

## Step 5: Multi-Scenario Synthetic Training Strategy

Implemented in [`src/seepagerl/experiments/train.py`](../src/seepagerl/experiments/train.py) over `TrafficIntersectionSimulator`:
- **Separated RNG Streams:** `arrival_rng`, `dynamics_rng`, `observation_rng`, and `agent_rng` ensure paired Common Random Numbers (`CRN`) across controllers.
- **Disjoint Seed Partitions:** `TRAIN_SEEDS` (`100001..101000`), `VAL_SEEDS` (`50001..50020`), `TEST_SEEDS` (`1..30`).
- **Five Diverse Synthetic Traffic Scenarios (`SCENARIO_CONFIGS`):**
  1. `S1_2W_SURGE`: Heavy motorbike/auto-rickshaw share (`55% bike`, `17% rickshaw`)
  2. `S2_BALANCED`: Mixed urban arterial baseline (`38% bike`, `18% rickshaw`, `30% car`, `14% HV`)
  3. `S3_FREIGHT`: Heavy commercial & transit concentration (`22% bus + truck`)
  4. `S4_REGIME_SHIFT`: Non-stationary mid-episode demand and class-mix shift
  5. `S5_OVERLOAD_STRESS`: Sustained high-saturation congestion stress test

---

## Step 6: Model/Weight Tracking & Versioned Benchmarking

Implemented in [`src/seepagerl/experiments/tracker.py`](../src/seepagerl/experiments/tracker.py) and executed via:

```powershell
python reproduce.py benchmark --episodes 120 --bench-seeds 5
```

Generated artifacts:
- Registry & SHA-256 weight checksums: [`artifacts/benchmarks/model_registry.json`](../artifacts/benchmarks/model_registry.json)
- Comparison table & progression notes: [`artifacts/benchmarks/benchmark_report.md`](../artifacts/benchmarks/benchmark_report.md)
- Serialized weights per version under `artifacts/benchmarks/weights/`

### Measured 120-Episode Version Benchmark (`5` CRN seeds × `5` scenarios, `360s` eval / `60s` warmup)

| Version | Role | PCU-Weighted Delay (s) | Mean Delay (s) | TP (PCU/s) | $W_{\max}$ (s) | Starved Share | Key Finding / Improvement Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1_fixed_timer` | Base non-adaptive | 47.72 | 45.25 | 0.411 | 213.0 | 0.2117 | Baseline reference; high delay & starvation |
| `v2_webster` | Base classical PCU | 39.67 | 38.28 | 0.462 | 197.0 | 0.1765 | `-16.9%` PCU delay vs `v1`; lacks live queue adaptation |
| `v3_tabular_pcu` | Base RL (PCU + EDF) | 33.48 | 31.99 | 0.477 | 160.0 | 0.1068 | `-29.8%` PCU delay & cuts starvation by half |
| `v4_frap_unmasked` | FRAP MORL (No EDF) | 50.29 | 48.72 | 0.386 | 299.0 | 0.1895 | Proves EDF starvation control is critical under 4-leg load |
| **`v5_frap_morl_edf`** | **Primary Proposed** | **32.45** | **31.30** | **0.475** | **169.0** | **0.1126** | **`-32.0%` PCU delay vs `v1`, supports Policy Switching & XAI** |
| `v6_dqn_pcu` | Continuous 44-D DQN | 31.79 | 30.64 | 0.480 | 144.0 | 0.1064 | Slightly lower balanced delay; single-profile only (no C-GPI) |

*Note:* Scaling `--episodes` (e.g. `--episodes 1200 --bench-seeds 30`) increases state coverage across all 4 C-GPI policy profiles and scenarios when producing final thesis tables.
