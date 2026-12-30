"""Validated immutable configuration schemas with explicit units (`Phase B2`)."""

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

__all__ = [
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
]
