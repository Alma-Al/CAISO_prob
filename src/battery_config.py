"""
NEW FILE: one place that describes the battery.

Before this, the battery size (100 MWh / 25 MW) was typed in by hand in
several places, including main.py's summary stats (e.g. "/ 100" and "/ 25").
If you changed the battery in one place, the stats silently went wrong.
Now every script builds one BatteryConfig and passes it around.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class BatteryConfig:
    # How much energy the battery can hold, in MWh.
    energy_capacity_mwh: float = 100.0

    # How fast it can charge or discharge, in MW (= MWh per hour).
    power_capacity_mw: float = 25.0

    # Fraction of energy you get back after a full charge/discharge round trip.
    # 0.85 means: buy 100 MWh, sell back 85 MWh.
    round_trip_efficiency: float = 0.85

    # Every day starts AND ends at this fraction of full (0.5 = 50%).
    # This makes each test day independent and comparable.
    start_soc_fraction: float = 0.5

    # Limit on how much the battery may discharge per day, in "full cycles".
    # 1.0 means at most energy_capacity_mwh of discharge per day.
    # None means no limit.
    max_cycles_per_day: Optional[float] = 1.0

    # Wear-and-tear cost charged per MWh discharged ($/MWh).
    degradation_cost_per_mwh: float = 0.0

    @property
    def start_soc_mwh(self) -> float:
        """Starting (and ending) state of charge for each day, in MWh."""
        return self.start_soc_fraction * self.energy_capacity_mwh
