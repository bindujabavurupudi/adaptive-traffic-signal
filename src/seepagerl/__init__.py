"""
SeepageRL (`seepagerl`) package boundary and typed research contracts (`Phase B2`).

Provides validated schemas (`seepagerl.config`), boundary observation/signal/action
types (`seepagerl.environment`), and controller/environment adapters (`seepagerl.control`)
while maintaining full compatibility with existing root modules (`config`, `rl_state`,
`rl_agent`, `headless_runner`, `simulation`, and `reproduce`).
"""

from seepagerl.config.dimensions import (
    DEFAULT_ROAD_DIMENSIONS,
    VEHICLE_CLASSES,
    VEHICLE_SPECS,
    IntersectionRoadDimensions,
    VehicleDimensionSpec,
    compute_effective_pcu,
    compute_occupied_area_m2,
    compute_road_occupancy_fraction,
    summarize_dimension_specs,
)
from seepagerl.config.schema import (
    ApproachConflictConfig,
    PreferenceWeightConfig,
    ScenarioConfig,
    SeedPartitionConfig,
    SeepagePhysicsConfig,
    SignalTimingConfig,
    validate_runtime_config,
)
from seepagerl.control.interfaces import (
    HeadlessEnvContractAdapter,
    SignalController,
    VectorPolicyAdapter,
)
from seepagerl.control.shield import LegalPhaseShield, ShieldDecision
from seepagerl.environment.types import (
    DecisionRecord,
    EpisodeOutcomeSummary,
    ExecutedAction,
    Observation,
    RequestedAction,
    SignalPhaseColor,
    SignalState,
    StepOutcome,
    StepResult,
)
from seepagerl.environment.metrics import EpisodeMetrics, QueuedVehicle
from seepagerl.environment.signal import SignalAutomaton
from seepagerl.environment.simulator import TrafficIntersectionSimulator

__version__ = "5.0.0"

__all__ = [
    "__version__",
    "DEFAULT_ROAD_DIMENSIONS",
    "IntersectionRoadDimensions",
    "VEHICLE_CLASSES",
    "VEHICLE_SPECS",
    "VehicleDimensionSpec",
    "compute_effective_pcu",
    "compute_occupied_area_m2",
    "compute_road_occupancy_fraction",
    "summarize_dimension_specs",
    "ApproachConflictConfig",
    "PreferenceWeightConfig",
    "ScenarioConfig",
    "SeedPartitionConfig",
    "SeepagePhysicsConfig",
    "SignalTimingConfig",
    "validate_runtime_config",
    "DecisionRecord",
    "EpisodeOutcomeSummary",
    "ExecutedAction",
    "Observation",
    "RequestedAction",
    "SignalPhaseColor",
    "SignalState",
    "StepOutcome",
    "StepResult",
    "EpisodeMetrics",
    "QueuedVehicle",
    "SignalAutomaton",
    "TrafficIntersectionSimulator",
    "HeadlessEnvContractAdapter",
    "LegalPhaseShield",
    "ShieldDecision",
    "SignalController",
    "VectorPolicyAdapter",
]
