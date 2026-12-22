"""Battery parameters shared by the simulators, evaluation and summary stats."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class BatteryConfig:
    energy_capacity_mwh: float = 100.0
    power_capacity_mw: float = 25.0
    round_trip_efficiency: float = 0.85

    # Each day starts and ends at this fraction of capacity, so days are independent.
    start_soc_fraction: float = 0.5

    # Max daily discharge, in full cycles (1.0 = energy_capacity_mwh). None = no cap.
    max_cycles_per_day: Optional[float] = 1.0

    degradation_cost_per_mwh: float = 0.0

    @property
    def start_soc_mwh(self) -> float:
        return self.start_soc_fraction * self.energy_capacity_mwh
