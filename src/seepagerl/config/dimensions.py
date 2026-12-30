"""Single source of truth for vehicle classes, physical vehicle dimensions, and road geometry (Steps 1 & 2).

Grounded in IRC:106 / Indo-HCM 2017 mixed-traffic urban intersection specifications and
matched cleanly against ``configs/literature_parameters.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple


@dataclass(frozen=True)
class VehicleDimensionSpec:
    """Physical dimensions, dynamic class attributes, and PCU weight for a traffic class."""

    vehicle_class: str
    display_name: str
    length_m: float
    width_m: float
    min_gap_m: float
    pcu_weight: float
    max_speed_mps: float
    accel_mps2: float
    seepage_capable: bool
    heavy_blockage: bool

    @property
    def footprint_m2(self) -> float:
        """Static plan-view rectangular footprint in m^2."""
        return float(self.length_m * self.width_m)

    @property
    def occupied_length_m(self) -> float:
        """Effective longitudinal lane space including standstill bumper gap (m)."""
        return float(self.length_m + self.min_gap_m)


@dataclass(frozen=True)
class IntersectionRoadDimensions:
    """Average urban 4-arm heterogeneous intersection dimensions (IRC:106 / Indo-HCM)."""

    lane_width_m: float = 3.50
    lanes_per_approach: int = 2
    crosswalk_width_m: float = 3.00
    seepage_box_depth_m: float = 3.00
    queue_detection_zone_m: float = 60.00
    turning_radius_m: float = 7.00

    @property
    def approach_width_m(self) -> float:
        return float(self.lane_width_m * self.lanes_per_approach)

    @property
    def total_corridor_width_m(self) -> float:
        return float(2.0 * self.approach_width_m)

    @property
    def intersection_box_width_m(self) -> float:
        return float(self.total_corridor_width_m)

    @property
    def seepage_box_area_m2(self) -> float:
        return float(self.approach_width_m * self.seepage_box_depth_m)

    @property
    def approach_zone_area_m2(self) -> float:
        return float(self.approach_width_m * self.queue_detection_zone_m)


DEFAULT_ROAD_DIMENSIONS = IntersectionRoadDimensions()

VEHICLE_CLASSES: Tuple[str, ...] = ("bike", "rickshaw", "car", "bus", "truck")

VEHICLE_SPECS: Dict[str, VehicleDimensionSpec] = {
    "bike": VehicleDimensionSpec(
        vehicle_class="bike",
        display_name="Two-Wheeler (Motorbike/Scooter)",
        length_m=2.00,
        width_m=0.75,
        min_gap_m=0.80,
        pcu_weight=0.40,
        max_speed_mps=16.0,
        accel_mps2=2.6,
        seepage_capable=True,
        heavy_blockage=False,
    ),
    "rickshaw": VehicleDimensionSpec(
        vehicle_class="rickshaw",
        display_name="Three-Wheeler (Auto-Rickshaw)",
        length_m=2.60,
        width_m=1.35,
        min_gap_m=1.00,
        pcu_weight=0.80,
        max_speed_mps=12.5,
        accel_mps2=1.9,
        seepage_capable=True,
        heavy_blockage=False,
    ),
    "car": VehicleDimensionSpec(
        vehicle_class="car",
        display_name="Passenger Car",
        length_m=4.40,
        width_m=1.80,
        min_gap_m=1.80,
        pcu_weight=1.00,
        max_speed_mps=15.0,
        accel_mps2=2.2,
        seepage_capable=False,
        heavy_blockage=False,
    ),
    "bus": VehicleDimensionSpec(
        vehicle_class="bus",
        display_name="Urban Transit Bus",
        length_m=10.50,
        width_m=2.45,
        min_gap_m=2.20,
        pcu_weight=2.20,
        max_speed_mps=12.0,
        accel_mps2=1.1,
        seepage_capable=False,
        heavy_blockage=True,
    ),
    "truck": VehicleDimensionSpec(
        vehicle_class="truck",
        display_name="Heavy Commercial Truck",
        length_m=8.50,
        width_m=2.45,
        min_gap_m=2.20,
        pcu_weight=2.50,
        max_speed_mps=12.0,
        accel_mps2=1.0,
        seepage_capable=False,
        heavy_blockage=True,
    ),
}


def compute_occupied_area_m2(class_counts: Mapping[str, int]) -> float:
    """Compute total physical vehicle footprint (m^2) for a class count map."""
    return float(
        sum(
            max(0, int(class_counts.get(cls, 0))) * spec.footprint_m2
            for cls, spec in VEHICLE_SPECS.items()
        )
    )


def compute_effective_pcu(class_counts: Mapping[str, int]) -> float:
    """Compute Passenger Car Unit (PCU) demand weighting vehicle size and impedance."""
    return float(
        sum(
            max(0, int(class_counts.get(cls, 0))) * spec.pcu_weight
            for cls, spec in VEHICLE_SPECS.items()
        )
    )


def compute_road_occupancy_fraction(
    class_counts: Mapping[str, int],
    road: IntersectionRoadDimensions = DEFAULT_ROAD_DIMENSIONS,
) -> float:
    """Return physical pavement area occupancy fraction on one incoming approach."""
    area = compute_occupied_area_m2(class_counts)
    return float(min(1.0, area / max(1e-6, road.approach_zone_area_m2)))


def summarize_dimension_specs(road: IntersectionRoadDimensions = DEFAULT_ROAD_DIMENSIONS) -> Dict[str, object]:
    """Return machine-readable summary of road and vehicle dimensions for reporting."""
    return {
        "road_dimensions": {
            "lane_width_m": road.lane_width_m,
            "lanes_per_approach": road.lanes_per_approach,
            "approach_width_m": road.approach_width_m,
            "total_corridor_width_m": road.total_corridor_width_m,
            "intersection_box_m": road.intersection_box_width_m,
            "crosswalk_width_m": road.crosswalk_width_m,
            "seepage_box_depth_m": road.seepage_box_depth_m,
            "seepage_box_area_m2": road.seepage_box_area_m2,
        },
        "vehicle_specs": {
            cls: {
                "display_name": spec.display_name,
                "length_m": spec.length_m,
                "width_m": spec.width_m,
                "footprint_m2": round(spec.footprint_m2, 2),
                "min_gap_m": spec.min_gap_m,
                "occupied_length_m": round(spec.occupied_length_m, 2),
                "pcu_weight": spec.pcu_weight,
                "seepage_capable": spec.seepage_capable,
                "heavy_blockage": spec.heavy_blockage,
            }
            for cls, spec in VEHICLE_SPECS.items()
        },
    }
