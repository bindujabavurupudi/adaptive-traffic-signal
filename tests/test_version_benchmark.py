"""Tests for vehicle/road dimensions, size-based priority, and versioned model benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

from config import APPROACH_ORDER, PCU_WEIGHTS
from rl_state import (
    compute_seepage_clear_time,
    encode_all_leg_states,
    encode_pair_states_for_leg,
)
from seepagerl.config.dimensions import (
    DEFAULT_ROAD_DIMENSIONS,
    VEHICLE_CLASSES,
    VEHICLE_SPECS,
    compute_effective_pcu,
    compute_occupied_area_m2,
    compute_road_occupancy_fraction,
    summarize_dimension_specs,
)
from seepagerl.control.fairness import HeuristicEDFScheduler
from seepagerl.control.features import E2ContinuousEncoder
from seepagerl.control.morl import PairwiseFRAPSMDPController
from seepagerl.control.objectives import (
    V6_CANONICAL_PROFILES,
    compute_unbiased_smdp_cost_reward,
    scalarize_cost_reward,
)
from seepagerl.environment.simulator import TrafficIntersectionSimulator
from seepagerl.environment.types import Observation, SignalState
from seepagerl.experiments.tracker import (
    DEFAULT_VERSION_LADDER,
    run_training_budget_comparison,
    run_versioned_benchmark,
)
from seepagerl.experiments.train import step_unbiased_cost


def test_vehicle_and_road_dimensions_consistency():
    assert tuple(VEHICLE_CLASSES) == ("bike", "rickshaw", "car", "bus", "truck")
    for cls in VEHICLE_CLASSES:
        spec = VEHICLE_SPECS[cls]
        assert spec.length_m > 0.0
        assert spec.width_m > 0.0
        assert spec.footprint_m2 == spec.length_m * spec.width_m
        assert abs(spec.pcu_weight - PCU_WEIGHTS[cls]) < 1e-9

    assert DEFAULT_ROAD_DIMENSIONS.lane_width_m == 3.50
    assert DEFAULT_ROAD_DIMENSIONS.approach_width_m == 7.00
    assert compute_occupied_area_m2({"truck": 2}) > compute_occupied_area_m2({"bike": 2})
    assert compute_effective_pcu({"bus": 1, "truck": 1}) > compute_effective_pcu({"bike": 5})
    assert 0.0 < compute_road_occupancy_fraction({"car": 4, "bus": 1}) <= 1.0
    summary = summarize_dimension_specs()
    assert "road_dimensions" in summary and "vehicle_specs" in summary


def test_fairness_tiebreaker_uses_size_pcu_not_raw_vehicle_count():
    """Equal wait times tie-break by size/PCU demand (2 trucks > 3 bikes), not raw count."""
    sched = HeuristicEDFScheduler(enable_edf=True)
    counts_north = {"bike": 3, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}  # count=3, PCU=1.2
    counts_east = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 2}   # count=2, PCU=5.0
    empty = {"bike": 0, "rickshaw": 0, "car": 0, "bus": 0, "truck": 0}
    t_map = {"North": 2.0, "East": 6.5, "South": 0.0, "West": 0.0}
    w_map = {"North": 40.0, "East": 40.0, "South": 0.0, "West": 0.0}
    q_map = {"North": counts_north, "East": counts_east, "South": empty, "West": empty}
    leg_tup = encode_all_leg_states(0, t_map, w_map, q_map)
    leg_dict = {app: leg_tup[i] for i, app in enumerate(APPROACH_ORDER)}
    pair_dict = {app: encode_pair_states_for_leg(i, 0, t_map, w_map) for i, app in enumerate(APPROACH_ORDER)}
    obs = Observation(
        sim_time_sec=50.0,
        signal_state=SignalState(
            current_approach="North",
            phase_idx=0,
            color="GREEN",
            yellow_rem_sec=0,
            all_red_rem_sec=0,
            green_rem_sec=0,
            green_elapsed_sec=6,
            max_green_sec=16,
            green_min_sec=3,
        ),
        global_state_tuple=(0, 1, 2, 0, 0, 0, 0, 0),
        queue_counts_by_approach=q_map,
        estimated_pcu_by_approach={
            "North": compute_effective_pcu(counts_north),
            "East": compute_effective_pcu(counts_east),
            "South": 0.0,
            "West": 0.0,
        },
        max_wait_sec_by_approach=w_map,
        clearance_sec_by_approach=t_map,
        leg_states=leg_dict,
        pair_states=pair_dict,
    )
    dec = sched.evaluate(obs)
    assert dec.most_waiting_approach == "East"
    assert set(APPROACH_ORDER) == {"North", "East", "South", "West"}


def test_versioned_benchmark_registry_smoke(tmp_path):
    """End-to-end Step 6 tracker produces serialized weights, SHA-256, comparison report & improvement notes."""
    out_dir = tmp_path / "benchmarks"
    # Test across base -> tabular -> FRAP-MORL versions quickly
    subset = (
        DEFAULT_VERSION_LADDER[0],
        DEFAULT_VERSION_LADDER[2],
        DEFAULT_VERSION_LADDER[4],
    )
    run_versioned_benchmark(
        output_dir=out_dir,
        num_train_episodes=15,
        train_sim_duration_sec=180.0,
        eval_sim_duration_sec=180.0,
        eval_warmup_sec=30.0,
        eval_seeds=(1, 2),
        scenarios=("S1_2W_SURGE", "S3_FREIGHT"),
        versions=subset,
        verbose=False,
    )
    reg_file = out_dir / "model_registry.json"
    md_file = out_dir / "benchmark_report.md"
    assert reg_file.is_file()
    assert md_file.is_file()
    loaded = json.loads(reg_file.read_text(encoding="utf-8"))
    assert len(loaded["models"]) == 3
    for m in loaded["models"]:
        w_path = Path(m["artifacts"]["weights_path"])
        assert w_path.is_file()
        assert len(m["artifacts"]["weights_sha256"]) == 64
        assert m["improvements_noted"]
        assert "pcu_weighted_delay_sec" in m["metrics"]
    morl_entry = loaded["models"][-1]
    assert "policy_switching_S3_FREIGHT" in morl_entry
    assert "explainability_sample" in morl_entry


def test_step1_reward_penalty_invariance_and_pcu_over_count():
    """Verify Step 1: shared switch/waste penalty invariance across profiles & PCU-weighted delay > raw counts."""
    r_base = compute_unbiased_smdp_cost_reward(0.0, 0.0, 0.0, wasted_green_sec=5.0, phase_switched=True, elapsed_dt_sec=10.0)
    vals = [scalarize_cost_reward(r_base, profile_name=p) for p in V6_CANONICAL_PROFILES]
    for v in vals[1:]:
        assert abs(v - vals[0]) < 1e-9

    # 2 trucks (5.0 PCU) waiting must cost strictly more than 5 bikes (2.0 PCU) under step_unbiased_cost
    sim_bikes = TrafficIntersectionSimulator(sim_duration_sec=60.0, warmup_sec=0.0, seed=1)
    sim_bikes.arrival_schedule = {}
    sim_bikes.inject_vehicles("East", "bike", count=5)
    _, r_bikes, _, _ = step_unbiased_cost(sim_bikes, action_idx=0, mask_active=False, active_profile="balanced")

    sim_trucks = TrafficIntersectionSimulator(sim_duration_sec=60.0, warmup_sec=0.0, seed=1)
    sim_trucks.arrival_schedule = {}
    sim_trucks.inject_vehicles("East", "truck", count=2)
    _, r_trucks, _, _ = step_unbiased_cost(sim_trucks, action_idx=0, mask_active=False, active_profile="balanced")

    # Head 1 (system PCU-wait) must penalize 2 trucks (5.0 PCU) more heavily than 5 bikes (2.0 PCU)
    assert r_trucks[1] < r_bikes[1]

    # Physical occupied area determines HV dominance & E2 occupancy feature even with 5 bikes vs 1 truck
    mixed = {"bike": 5, "rickshaw": 0, "car": 0, "bus": 0, "truck": 1}
    legs = encode_all_leg_states(
        0,
        {"North": 5.0, "East": 0.0, "South": 0.0, "West": 0.0},
        {"North": 10.0, "East": 0.0, "South": 0.0, "West": 0.0},
        {"North": mixed, "East": {}, "South": {}, "West": {}},
    )
    assert legs[0][3] == 2  # dom == 2 (HV area share ~73.5% > 35%)

    sim_e2 = TrafficIntersectionSimulator(sim_duration_sec=60.0, warmup_sec=0.0, seed=1)
    sim_e2.arrival_schedule = {}
    sim_e2.inject_vehicles("North", "truck", count=2)
    feat_tr = E2ContinuousEncoder().encode(sim_e2.get_observation())
    sim_e2_b = TrafficIntersectionSimulator(sim_duration_sec=60.0, warmup_sec=0.0, seed=1)
    sim_e2_b.arrival_schedule = {}
    sim_e2_b.inject_vehicles("North", "bike", count=5)
    feat_bk = E2ContinuousEncoder().encode(sim_e2_b.get_observation())
    # Index 5 is physical road occupancy ratio; 2 trucks (41.65 m^2) > 5 bikes (7.50 m^2)
    assert feat_tr[5] > feat_bk[5]
    assert compute_seepage_clear_time(mixed, 15.0)[0] > compute_seepage_clear_time({"bike": 5}, 15.0)[0]


def test_step2_synchronized_all_profile_updates():
    """Verify Step 2: update_all_profiles keeps visit coverage & updates balanced across all 4 profiles."""
    import numpy as np

    sim = TrafficIntersectionSimulator(sim_duration_sec=60.0, warmup_sec=0.0, seed=7)
    sim.inject_vehicles("North", "truck", count=2)
    sim.inject_vehicles("East", "bike", count=4)
    obs = sim.get_observation()
    r_vec = compute_unbiased_smdp_cost_reward(10.0, 25.0, 30.0, wasted_green_sec=0.0, phase_switched=False, elapsed_dt_sec=10.0)
    ctrl = PairwiseFRAPSMDPController(seed=7)
    ctrl.update_all_profiles(obs, action_idx=1, reward_vec=r_vec, next_obs=obs, elapsed_dt=10.0, done=False)

    leg_counts = {p: len(ctrl.q_bank[p]) for p in V6_CANONICAL_PROFILES}
    pair_counts = {p: len(ctrl.pair_bank[p]) for p in V6_CANONICAL_PROFILES}
    upd_counts = {
        p: sum(int(np.sum(v)) for v in ctrl.visit_counts[p].values())
        for p in V6_CANONICAL_PROFILES
    }
    assert len(set(leg_counts.values())) == 1 and leg_counts["balanced"] > 0
    assert len(set(pair_counts.values())) == 1 and pair_counts["balanced"] > 0
    assert len(set(upd_counts.values())) == 1 and upd_counts["balanced"] == 1
    assert ctrl.has_visited_state(obs)
    q_bank = ctrl.get_state_q_bank(obs)
    assert set(q_bank.keys()) == set(V6_CANONICAL_PROFILES)


def test_step2_training_budget_comparison_smoke(tmp_path):
    """Verify Step 2: run_training_budget_comparison produces valid JSON & Markdown budget artifacts."""
    out_dir = tmp_path / "step2_smoke"
    comparison = run_training_budget_comparison(
        output_dir=out_dir,
        budgets=(4, 6),
        train_sim_duration_sec=120.0,
        eval_sim_duration_sec=120.0,
        eval_warmup_sec=20.0,
        eval_seeds=(1,),
        scenarios=("S2_BALANCED",),
        verbose=False,
    )
    json_path = out_dir / "step2_budget_comparison.json"
    md_path = out_dir / "step2_budget_comparison.md"
    assert json_path.is_file()
    assert md_path.is_file()
    assert comparison["budgets"] == [4, 6]
    assert len(comparison["results"]) == 2
    for row in comparison["results"]:
        cov = row["coverage"]
        assert cov["visited_leg_states"]["balanced"] > 0
        assert cov["visited_pair_states"]["balanced"] > 0
        assert len(set(cov["total_updates_per_profile"].values())) == 1
        assert "pcu_weighted_delay_sec" in row["metrics"]


def test_step2_sim_session_verified_checkpoint_and_profiles(tmp_path):
    """Verify Step 2: SimSession verifies SHA-256 checkpoint loading & handles all UI profiles safely."""
    import hashlib
    import pickle

    from simulation import MODEL_PATH, SimSession

    ctrl = PairwiseFRAPSMDPController(seed=11)
    ckpt_dir = tmp_path / "weights"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "v5_frap_morl_edf.pkl"
    with ckpt_path.open("wb") as fh:
        pickle.dump(ctrl, fh)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    reg = {"models": [{"version_id": "v5_frap_morl_edf", "artifacts": {"weights_path": str(ckpt_path), "weights_sha256": sha}}]}
    (tmp_path / "model_registry.json").write_text(json.dumps(reg), encoding="utf-8")

    # Verified SHA-256 load succeeds
    loaded_agent, loaded_path = SimSession._load_verified_agent(
        model_path=MODEL_PATH,
        init_prof="balanced",
        benchmark_dirs=[str(tmp_path)],
    )
    assert Path(loaded_path) == ckpt_path
    assert isinstance(loaded_agent, PairwiseFRAPSMDPController)

    # Tampered SHA-256 rejects pkl load and falls back cleanly
    reg["models"][0]["artifacts"]["weights_sha256"] = "0" * 64
    (tmp_path / "model_registry.json").write_text(json.dumps(reg), encoding="utf-8")
    fallback_agent, fallback_path = SimSession._load_verified_agent(
        model_path=ckpt_path,
        init_prof="balanced",
    )
    assert not isinstance(fallback_agent, PairwiseFRAPSMDPController)
    assert Path(fallback_path) == ckpt_path

    # Full SimSession integration across S4_REGIME_SHIFT + all UI profiles including emergency_corridor
    sess = SimSession(scenario_id="S4_REGIME_SHIFT", use_rl=True)
    for prof in ("balanced", "commuter_priority", "freight_priority", "emergency_corridor"):
        sess.set_profile(prof)
        for _ in range(5):
            sess.step_one_second()
    assert sess.last_report is not None
    assert sess.last_report.chosen_phase in APPROACH_ORDER
    assert len(sess.last_report.component_contributions) == 3
    assert bool(sess.last_report.narrative_summary)
