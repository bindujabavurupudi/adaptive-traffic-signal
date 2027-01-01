"""Versioned Model Registry, Weight Tracking & Iterative Benchmark Pipeline (Step 6).

Maintains base models and iterative RL improvements, serializes weights with
SHA-256 verification, evaluates all versions under paired Common Random Numbers
across multiple synthetic scenarios, checks policy switching & explainability,
and emits JSON/Markdown comparison reports with measured improvement notes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import ROOT_DIR, SCENARIO_CONFIGS, TEST_SEEDS
from seepagerl.analysis.counterfactual import explain_morl_decision
from seepagerl.config.dimensions import summarize_dimension_specs
from seepagerl.control.baselines import (
    ContinuousDQNPolicy,
    FixedTimePolicy,
    WebsterFixedPolicy,
)
from seepagerl.control.morl import PairwiseFRAPSMDPController, TabularE0SMDPController
from seepagerl.control.objectives import V6_CANONICAL_PROFILES
from seepagerl.environment.simulator import TrafficIntersectionSimulator
from seepagerl.experiments.evaluate import evaluate_controller_on_episode, evaluate_suite
from seepagerl.experiments.protocol import ExperimentProtocolConfig
from seepagerl.experiments.train import train_controller


@dataclass(frozen=True)
class ModelVersionSpec:
    """Metadata describing one tracked model version in the benchmark ladder."""

    version_id: str
    controller_id: str
    role: str
    algorithm_family: str
    uses_size_class_control: bool
    uses_starvation_control: bool
    supports_policy_switching: bool
    supports_explainability: bool
    trainable: bool
    multi_profile: bool = False
    use_edf: bool = True
    seed: int = 10042
    design_notes: str = ""


DEFAULT_VERSION_LADDER: Tuple[ModelVersionSpec, ...] = (
    ModelVersionSpec(
        version_id="v1_fixed_timer",
        controller_id="FIXED",
        role="base_non_adaptive",
        algorithm_family="Fixed-Time Cycle (11s/leg)",
        uses_size_class_control=False,
        uses_starvation_control=False,
        supports_policy_switching=False,
        supports_explainability=False,
        trainable=False,
        use_edf=False,
        design_notes="Base timer ignores vehicle size/class and starvation queues; establishes baseline delay & starved share.",
    ),
    ModelVersionSpec(
        version_id="v2_webster",
        controller_id="WEBSTER",
        role="base_classical_pcu",
        algorithm_family="Webster PCU-Split Fixed Cycle (6-16s)",
        uses_size_class_control=True,
        uses_starvation_control=False,
        supports_policy_switching=False,
        supports_explainability=False,
        trainable=False,
        use_edf=False,
        design_notes="Uses static scenario PCU arrival demand and heavy-vehicle lag for cycle splits, but lacks real-time queue adaptation.",
    ),
    ModelVersionSpec(
        version_id="v3_tabular_pcu",
        controller_id="TABULAR_E0",
        role="base_rl_pcu",
        algorithm_family="Tabular SMDP Q-Learning (PCU + Wait Bins + EDF)",
        uses_size_class_control=True,
        uses_starvation_control=True,
        supports_policy_switching=True,
        supports_explainability=False,
        trainable=True,
        multi_profile=False,
        use_edf=True,
        seed=10042,
        design_notes="Base RL policy using discretized queue PCU bins and EDF starvation mask without explicit seepage clearance dynamics.",
    ),
    ModelVersionSpec(
        version_id="v4_frap_unmasked",
        controller_id="PAIRWISE_FRAP_UNMASKED",
        role="ablation_no_starvation_mask",
        algorithm_family="Pairwise-FRAP Multi-Objective SMDP (No EDF Mask)",
        uses_size_class_control=True,
        uses_starvation_control=False,
        supports_policy_switching=True,
        supports_explainability=True,
        trainable=True,
        multi_profile=True,
        use_edf=False,
        seed=30042,
        design_notes="Adds class seepage clearance & Pairwise-FRAP C-GPI policy switching, isolating why EDF starvation control is required.",
    ),
    ModelVersionSpec(
        version_id="v5_frap_morl_edf",
        controller_id="PAIRWISE_FRAP_MORL",
        role="primary_proposed_model",
        algorithm_family="Pairwise-FRAP Multi-Objective SMDP + C-GPI + EDF + Counterfactual XAI",
        uses_size_class_control=True,
        uses_starvation_control=True,
        supports_policy_switching=True,
        supports_explainability=True,
        trainable=True,
        multi_profile=True,
        use_edf=True,
        seed=10042,
        design_notes="Full proposed controller integrating size/class seepage clearance, EDF starvation shield, zero-retraining policy switching, and explainability.",
    ),
    ModelVersionSpec(
        version_id="v6_dqn_pcu",
        controller_id="DQN_E2",
        role="neural_continuous_baseline",
        algorithm_family="Continuous 44-D Size/Class DQN + EDF Mask",
        uses_size_class_control=True,
        uses_starvation_control=True,
        supports_policy_switching=False,
        supports_explainability=False,
        trainable=True,
        multi_profile=False,
        use_edf=True,
        seed=20042,
        design_notes="Neural function-approximation alternative operating on 44-D class/PCU/clearance features for single-profile efficiency.",
    ),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _calc_eps_decay(num_episodes: int, eps_start: float = 0.50, eps_min: float = 0.04) -> float:
    span = max(1, int(round(0.85 * max(1, num_episodes))))
    return float((eps_min / max(1e-6, eps_start)) ** (1.0 / float(span)))


def _instantiate_version(spec: ModelVersionSpec, num_train_episodes: int) -> Any:
    decay = _calc_eps_decay(num_train_episodes)
    if spec.version_id == "v1_fixed_timer":
        return FixedTimePolicy(controller_id=spec.controller_id)
    if spec.version_id == "v2_webster":
        return lambda scen_id: WebsterFixedPolicy(scenario_id=scen_id, controller_id=spec.controller_id)
    if spec.version_id == "v3_tabular_pcu":
        return TabularE0SMDPController(
            controller_id=spec.controller_id,
            use_edf=spec.use_edf,
            epsilon_decay=decay,
            seed=spec.seed,
        )
    if spec.version_id in ("v4_frap_unmasked", "v5_frap_morl_edf"):
        return PairwiseFRAPSMDPController(
            controller_id=spec.controller_id,
            use_edf=spec.use_edf,
            epsilon_decay=decay,
            seed=spec.seed,
        )
    if spec.version_id == "v6_dqn_pcu":
        return ContinuousDQNPolicy(
            controller_id=spec.controller_id,
            epsilon_decay=decay,
            seed=spec.seed,
        )
    raise ValueError(f"Unsupported model version: {spec.version_id!r}")


def _save_model_weights(spec: ModelVersionSpec, ctrl: Any, weights_dir: Path) -> Dict[str, Any]:
    weights_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = weights_dir / f"{spec.version_id}.pkl"
    if callable(ctrl) and not hasattr(ctrl, "act"):
        payload: Any = {"version_id": spec.version_id, "rule_based_factory": True}
    else:
        payload = ctrl
    with pkl_path.open("wb") as f:
        pickle.dump(payload, f)
    artifacts: Dict[str, Any] = {
        "weights_path": str(pkl_path),
        "weights_sha256": _sha256_file(pkl_path),
        "weights_bytes": pkl_path.stat().st_size,
    }
    if isinstance(ctrl, PairwiseFRAPSMDPController):
        edge_path = weights_dir / f"{spec.version_id}_edge.json"
        ctrl.export_edge_policy_v6(str(edge_path))
        artifacts["edge_json_path"] = str(edge_path)
        artifacts["edge_json_sha256"] = _sha256_file(edge_path)
    return artifacts


def _aggregate_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _mean(key: str) -> float:
        return round(float(np.mean([float(r[key]) for r in rows])), 4)

    def _max(key: str) -> float:
        return round(float(np.max([float(r[key]) for r in rows])), 4)

    by_scenario: Dict[str, Dict[str, float]] = {}
    for scen in sorted({str(r["scenario"]) for r in rows}):
        s_rows = [r for r in rows if r["scenario"] == scen]
        by_scenario[scen] = {
            "pcu_weighted_delay_sec": round(float(np.mean([r["pcu_weighted_delay_sec"] for r in s_rows])), 3),
            "mean_delay_uncensored_sec": round(float(np.mean([r["mean_delay_uncensored_sec"] for r in s_rows])), 3),
            "throughput_pcu_per_sec": round(float(np.mean([r["throughput_pcu_per_sec"] for r in s_rows])), 4),
            "w_max_sec": round(float(np.max([r["w_max_sec"] for r in s_rows])), 2),
            "starved_vehicles_count": round(float(np.mean([r["starved_vehicles_count"] for r in s_rows])), 2),
        }

    return {
        "episodes_evaluated": len(rows),
        "pcu_weighted_delay_sec": _mean("pcu_weighted_delay_sec"),
        "mean_delay_uncensored_sec": _mean("mean_delay_uncensored_sec"),
        "throughput_pcu_per_sec": _mean("throughput_pcu_per_sec"),
        "throughput_veh_per_sec": _mean("throughput"),
        "w_95_sec": _mean("w_95_sec"),
        "w_max_sec": _max("w_max_sec"),
        "starved_vehicles_mean": _mean("starved_vehicles_count"),
        "starved_vehicle_share": _mean("starved_vehicle_share"),
        "wasted_green_ratio": _mean("wasted_green_ratio"),
        "edf_interventions_mean": _mean("edf_interventions"),
        "shield_blocks_total": int(sum(int(r["shield_blocks"]) for r in rows)),
        "by_scenario": by_scenario,
    }


def _derive_improvement_notes(
    spec: ModelVersionSpec,
    agg: Dict[str, Any],
    base_agg: Optional[Dict[str, Any]],
    prev_agg: Optional[Dict[str, Any]],
    prev_id: Optional[str],
) -> List[str]:
    notes: List[str] = [spec.design_notes]
    if base_agg is not None and spec.version_id != "v1_fixed_timer":
        d_delay = agg["pcu_weighted_delay_sec"] - base_agg["pcu_weighted_delay_sec"]
        pct = (d_delay / max(1e-6, base_agg["pcu_weighted_delay_sec"])) * 100.0
        d_starv = agg["starved_vehicle_share"] - base_agg["starved_vehicle_share"]
        notes.append(
            f"vs Base (v1_fixed_timer): PCU delay delta = {d_delay:+.2f}s ({pct:+.1f}%), "
            f"starved share delta = {d_starv:+.4f}, peak wait = {agg['w_max_sec']:.1f}s vs {base_agg['w_max_sec']:.1f}s."
        )
    if prev_agg is not None and prev_id is not None:
        d_prev = agg["pcu_weighted_delay_sec"] - prev_agg["pcu_weighted_delay_sec"]
        d_prev_s = agg["starved_vehicles_mean"] - prev_agg["starved_vehicles_mean"]
        notes.append(
            f"vs Previous ({prev_id}): PCU delay delta = {d_prev:+.2f}s, mean starved vehicles delta = {d_prev_s:+.2f}."
        )
    if agg["starved_vehicle_share"] > 0.05 and not spec.uses_starvation_control:
        notes.append("Actionable improvement needed: enable EDF starvation shield to bound tail waiting time.")
    if agg["wasted_green_ratio"] > 0.15:
        notes.append("Actionable improvement needed: tighten adaptive early gap-out thresholds to cut wasted green.")
    return notes


def _evaluate_policy_switching_and_xai(
    ctrl: Any,
    spec: ModelVersionSpec,
    eval_seeds: Sequence[int],
    sim_duration_sec: float,
    warmup_sec: float,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(ctrl, PairwiseFRAPSMDPController):
        prof_rows: Dict[str, Dict[str, float]] = {}
        for prof in V6_CANONICAL_PROFILES:
            rows = [
                evaluate_controller_on_episode(
                    controller=ctrl,
                    model_id=spec.controller_id,
                    scenario_id="S3_FREIGHT",
                    seed=int(s),
                    sim_duration_sec=sim_duration_sec,
                    warmup_sec=warmup_sec,
                    active_profile=prof,
                )
                for s in eval_seeds
            ]
            prof_rows[prof] = {
                "pcu_weighted_delay_sec": round(float(np.mean([r["pcu_weighted_delay_sec"] for r in rows])), 3),
                "delay_commuter_2w": round(float(np.mean([r["delay_bike"] for r in rows])), 3),
                "delay_bus": round(float(np.mean([r["delay_bus"] for r in rows])), 3),
                "delay_truck": round(float(np.mean([r["delay_truck"] for r in rows])), 3),
            }
        out["policy_switching_S3_FREIGHT"] = prof_rows

        # Sample counterfactual explanation audit at an active multi-class intersection state
        sim = TrafficIntersectionSimulator(
            sim_duration_sec=min(180.0, sim_duration_sec),
            warmup_sec=0.0,
            seed=int(eval_seeds[0]),
            scenario_id="S3_FREIGHT",
            record_timeseries=False,
        )
        done = False
        for _ in range(10):
            if done:
                break
            obs = sim.get_observation()
            prop = ctrl.act(obs, training=False)
            _, _, done, _ = sim.step(prop.action_idx, allow_gap_out=prop.allow_gap_out)
        exp = explain_morl_decision(ctrl, sim.get_observation())
        out["explainability_sample"] = {
            "chosen_action_idx": int(exp.chosen_action_idx),
            "runner_up_action_idx": int(exp.runner_up_action_idx),
            "value_margin": round(float(exp.value_margin), 4),
            "simplex_distance_to_flip": (
                None if exp.simplex_distance_to_flip is None else round(float(exp.simplex_distance_to_flip), 4)
            ),
            "head_contributions": {k: round(float(v), 4) for k, v in exp.head_contributions.items()},
            "conditional_clear_sec_p10_p50_p90": [round(float(x), 2) for x in exp.conditional_clear_sec_p10_p50_p90],
        }
    return out


def _collect_training_coverage(ctrl: Any, train_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    td_early = (
        round(float(np.mean([r["mean_td"] for r in train_rows[: min(15, len(train_rows))]])), 4)
        if train_rows
        else 0.0
    )
    td_late = (
        round(float(np.mean([r["mean_td"] for r in train_rows[-min(15, len(train_rows)) :]])), 4)
        if train_rows
        else 0.0
    )
    info: Dict[str, Any] = {
        "mean_early_td_error": td_early,
        "mean_final_td_error": td_late,
    }
    if isinstance(ctrl, PairwiseFRAPSMDPController):
        info["visited_leg_states"] = {p: len(ctrl.q_bank[p]) for p in ctrl.profiles}
        info["visited_pair_states"] = {p: len(ctrl.pair_bank[p]) for p in ctrl.profiles}
        info["total_updates_per_profile"] = {
            p: int(sum(int(np.sum(v)) for v in ctrl.visit_counts[p].values()))
            for p in ctrl.profiles
        }
    elif isinstance(ctrl, TabularE0SMDPController):
        info["visited_states"] = len(ctrl.q_table)
        info["visited_state_actions"] = sum(int(np.count_nonzero(v)) for v in ctrl.visits.values())
        info["total_updates"] = sum(int(np.sum(v)) for v in ctrl.visits.values())
    elif isinstance(ctrl, ContinuousDQNPolicy):
        info["gradient_steps"] = int(ctrl._adam_t)
        info["replay_size"] = len(ctrl._replay)
    return info


def run_versioned_benchmark(
    output_dir: Path | str | None = None,
    num_train_episodes: int = 600,
    train_sim_duration_sec: float = 600.0,
    eval_sim_duration_sec: float = 360.0,
    eval_warmup_sec: float = 60.0,
    eval_seeds: Sequence[int] | None = None,
    scenarios: Sequence[str] | None = None,
    versions: Sequence[ModelVersionSpec] = DEFAULT_VERSION_LADDER,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train, checkpoint, evaluate, and benchmark every model version consistently."""
    out_root = Path(output_dir) if output_dir is not None else (ROOT_DIR / "artifacts" / "benchmarks")
    weights_dir = out_root / "weights"
    out_root.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    scen_list = tuple(scenarios) if scenarios is not None else tuple(SCENARIO_CONFIGS.keys())
    seed_list = tuple(int(s) for s in (eval_seeds if eval_seeds is not None else TEST_SEEDS[:5]))

    protocol = ExperimentProtocolConfig(
        run_id="versioned_benchmark",
        num_train_episodes=int(num_train_episodes),
        train_sim_duration_sec=float(train_sim_duration_sec),
        eval_sim_duration_sec=float(eval_sim_duration_sec),
        eval_warmup_sec=float(eval_warmup_sec),
        scenarios=scen_list,
        train_seed_offsets=(0,),
    )

    records: List[Dict[str, Any]] = []
    base_agg: Optional[Dict[str, Any]] = None
    prev_agg: Optional[Dict[str, Any]] = None
    prev_id: Optional[str] = None

    for spec in versions:
        t0 = time.perf_counter()
        ctrl = _instantiate_version(spec, num_train_episodes=int(num_train_episodes))
        train_rows = []
        if spec.trainable:
            train_rows = train_controller(
                ctrl,
                protocol=protocol,
                train_seed_offset=0,
                multi_profile=spec.multi_profile,
                log_every=0,
            )
        train_sec = round(time.perf_counter() - t0, 3)

        weight_meta = _save_model_weights(spec, ctrl, weights_dir=weights_dir)
        eval_rows = evaluate_suite(
            {spec.controller_id: ctrl},
            scenarios=scen_list,
            seeds=seed_list,
            sim_duration_sec=float(eval_sim_duration_sec),
            warmup_sec=float(eval_warmup_sec),
            active_profile="balanced",
            train_seed_offset=0,
        )
        agg = _aggregate_metrics(eval_rows)
        if spec.version_id == "v1_fixed_timer":
            base_agg = agg

        notes = _derive_improvement_notes(spec, agg, base_agg=base_agg, prev_agg=prev_agg, prev_id=prev_id)
        extras = _evaluate_policy_switching_and_xai(
            ctrl,
            spec=spec,
            eval_seeds=seed_list[:3],
            sim_duration_sec=float(eval_sim_duration_sec),
            warmup_sec=float(eval_warmup_sec),
        )

        rec = {
            "version_id": spec.version_id,
            "controller_id": spec.controller_id,
            "role": spec.role,
            "algorithm_family": spec.algorithm_family,
            "capabilities": {
                "size_and_class_control": spec.uses_size_class_control,
                "starvation_control": spec.uses_starvation_control,
                "policy_switching": spec.supports_policy_switching,
                "explainability": spec.supports_explainability,
            },
            "training": {
                "trainable": spec.trainable,
                "episodes": int(num_train_episodes) if spec.trainable else 0,
                "scenarios": list(scen_list),
                "duration_sec": train_sec,
                **_collect_training_coverage(ctrl, train_rows),
            },
            "artifacts": weight_meta,
            "metrics": agg,
            "improvements_noted": notes,
            **extras,
        }
        records.append(rec)
        prev_agg = agg
        prev_id = spec.version_id

        if verbose:
            print(
                f"[BENCHMARK] {spec.version_id:18s} | PCU-Delay={agg['pcu_weighted_delay_sec']:6.2f}s "
                f"| MeanDelay={agg['mean_delay_uncensored_sec']:6.2f}s | TP-PCU={agg['throughput_pcu_per_sec']:.3f} "
                f"| Wmax={agg['w_max_sec']:5.1f}s | Starved={agg['starved_vehicle_share']:.4f}"
            )

    registry = {
        "schema_version": "1.0.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "train_episodes_per_model": int(num_train_episodes),
            "train_sim_duration_sec": float(train_sim_duration_sec),
            "eval_sim_duration_sec": float(eval_sim_duration_sec),
            "eval_warmup_sec": float(eval_warmup_sec),
            "scenarios": list(scen_list),
            "eval_seeds": list(seed_list),
        },
        "dimensions_reference": summarize_dimension_specs(),
        "models": records,
    }

    reg_path = out_root / "model_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    md_path = out_root / "benchmark_report.md"
    md_path.write_text(_render_markdown_report(registry), encoding="utf-8")
    return registry


def _render_markdown_report(registry: Dict[str, Any]) -> str:
    proto = registry["protocol"]
    lines = [
        "# SeepageRL Versioned Model Benchmark & Tracking Report",
        "",
        f"- **Generated (UTC):** `{registry['generated_at_utc']}`",
        f"- **Training:** `{proto['train_episodes_per_model']}` multi-scenario episodes (`{proto['train_sim_duration_sec']}s` each)",
        f"- **Held-Out Evaluation:** `{len(proto['eval_seeds'])}` CRN seeds × `{len(proto['scenarios'])}` scenarios (`{proto['eval_sim_duration_sec']}s`)",
        "",
        "## Version Comparison Summary",
        "",
        "| Version | Algorithm | Size/Class | Starvation | Policy Switch | XAI | PCU Delay (s) | Mean Delay (s) | TP (PCU/s) | W_max (s) | Starved Share |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in registry["models"]:
        cap = m["capabilities"]
        met = m["metrics"]
        lines.append(
            f"| `{m['version_id']}` | {m['algorithm_family']} "
            f"| {'Yes' if cap['size_and_class_control'] else 'No'} "
            f"| {'Yes' if cap['starvation_control'] else 'No'} "
            f"| {'Yes' if cap['policy_switching'] else 'No'} "
            f"| {'Yes' if cap['explainability'] else 'No'} "
            f"| {met['pcu_weighted_delay_sec']:.2f} "
            f"| {met['mean_delay_uncensored_sec']:.2f} "
            f"| {met['throughput_pcu_per_sec']:.3f} "
            f"| {met['w_max_sec']:.1f} "
            f"| {met['starved_vehicle_share']:.4f} |"
        )

    lines.extend(["", "## Version Progression & Improvement Notes", ""])
    for m in registry["models"]:
        lines.append(f"### `{m['version_id']}` ({m['role']})")
        lines.append(f"- **Weights:** `{m['artifacts']['weights_path']}` (SHA256: `{m['artifacts']['weights_sha256'][:16]}...`)")
        for note in m["improvements_noted"]:
            lines.append(f"- {note}")
        if "policy_switching_S3_FREIGHT" in m:
            lines.append("- **Policy Switching (`S3_FREIGHT`):**")
            for prof, p_met in m["policy_switching_S3_FREIGHT"].items():
                lines.append(
                    f"  - `{prof}`: PCU Delay={p_met['pcu_weighted_delay_sec']:.2f}s "
                    f"(2W={p_met['delay_commuter_2w']:.2f}s, Bus={p_met['delay_bus']:.2f}s, Truck={p_met['delay_truck']:.2f}s)"
                )
        lines.append("")
    return "\n".join(lines)


def run_training_budget_comparison(
    output_dir: Path | str | None = None,
    budgets: Sequence[int] = (120, 300, 600),
    train_sim_duration_sec: float = 600.0,
    eval_sim_duration_sec: float = 360.0,
    eval_warmup_sec: float = 60.0,
    eval_seeds: Sequence[int] | None = None,
    scenarios: Sequence[str] | None = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compare training coverage, TD convergence, and 4-profile performance across episode budgets."""
    out_root = Path(output_dir) if output_dir is not None else (ROOT_DIR / "artifacts" / "benchmarks")
    out_root.mkdir(parents=True, exist_ok=True)
    scen_list = tuple(scenarios) if scenarios is not None else tuple(SCENARIO_CONFIGS.keys())
    seed_list = tuple(int(s) for s in (eval_seeds if eval_seeds is not None else TEST_SEEDS[:5]))
    spec_v5 = next(s for s in DEFAULT_VERSION_LADDER if s.version_id == "v5_frap_morl_edf")

    budget_records: List[Dict[str, Any]] = []
    for budget in budgets:
        b_int = int(budget)
        t0 = time.perf_counter()
        ctrl = _instantiate_version(spec_v5, num_train_episodes=b_int)
        proto = ExperimentProtocolConfig(
            run_id=f"budget_{b_int}",
            num_train_episodes=b_int,
            train_sim_duration_sec=float(train_sim_duration_sec),
            eval_sim_duration_sec=float(eval_sim_duration_sec),
            eval_warmup_sec=float(eval_warmup_sec),
            scenarios=scen_list,
            train_seed_offsets=(0,),
        )
        train_rows = train_controller(ctrl, proto, train_seed_offset=0, multi_profile=True, log_every=0)
        train_sec = round(time.perf_counter() - t0, 3)

        eval_rows = evaluate_suite(
            {spec_v5.controller_id: ctrl},
            scenarios=scen_list,
            seeds=seed_list,
            sim_duration_sec=float(eval_sim_duration_sec),
            warmup_sec=float(eval_warmup_sec),
            active_profile="balanced",
        )
        agg = _aggregate_metrics(eval_rows)
        cov = _collect_training_coverage(ctrl, train_rows)
        extras = _evaluate_policy_switching_and_xai(
            ctrl,
            spec=spec_v5,
            eval_seeds=seed_list[:3],
            sim_duration_sec=float(eval_sim_duration_sec),
            warmup_sec=float(eval_warmup_sec),
        )
        rec = {
            "episodes": b_int,
            "train_sim_duration_sec": float(train_sim_duration_sec),
            "duration_sec": train_sec,
            "coverage": cov,
            "metrics": agg,
            **extras,
        }
        budget_records.append(rec)
        if verbose:
            print(
                f"[BUDGET {b_int:3d} ep] time={train_sec:5.1f}s | leg={cov['visited_leg_states']['balanced']}/360 "
                f"| upd/prof={cov['total_updates_per_profile']['balanced']} "
                f"| TD={cov['mean_early_td_error']:.2f}->{cov['mean_final_td_error']:.2f} "
                f"| PCU-Del={agg['pcu_weighted_delay_sec']:.2f}s | Wmax={agg['w_max_sec']:.1f}s | Starv={agg['starved_vehicle_share']:.4f}"
            )

    summary = {
        "schema_version": "1.0.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "budgets": [int(b) for b in budgets],
        "results": budget_records,
    }
    (out_root / "step2_budget_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Step 2 Training Budget Comparison (`v5_frap_morl_edf`)",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        "",
        "| Episodes | Train (s) | Leg States (/360) | Pair States (/480) | Updates / Profile | Early TD -> Final TD | PCU Delay (s) | W_max (s) | Starved Share |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in budget_records:
        c = r["coverage"]
        m = r["metrics"]
        md_lines.append(
            f"| {r['episodes']} | {r['duration_sec']:.1f} | {c['visited_leg_states']['balanced']} | {c['visited_pair_states']['balanced']} "
            f"| {c['total_updates_per_profile']['balanced']} | {c['mean_early_td_error']:.2f} -> {c['mean_final_td_error']:.2f} "
            f"| {m['pcu_weighted_delay_sec']:.2f} | {m['w_max_sec']:.1f} | {m['starved_vehicle_share']:.4f} |"
        )
    (out_root / "step2_budget_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
