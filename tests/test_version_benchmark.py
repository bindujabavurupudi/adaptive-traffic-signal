"""Tests for vehicle/road dimensions, size-based priority, and versioned model benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

from config import APPROACH_ORDER, PCU_WEIGHTS
from rl_state import encode_all_leg_states, encode_pair_states_for_leg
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
from seepagerl.environment.types import Observation, SignalState
from seepagerl.experiments.tracker import DEFAULT_VERSION_LADDER, run_versioned_benchmark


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
