import cvxpy as cp
import numpy as np
import pandas as pd
from typing import Optional

from battery_config import BatteryConfig  
from clean_prices import to_pacific_time 


def run_perfect_foresight_dispatch(
    prices: pd.DataFrame,
    energy_capacity_mwh: float = 100.0,
    power_capacity_mw: float = 25.0,
    round_trip_efficiency: float = 0.85,
    initial_soc_mwh: float = 50.0,
    terminal_soc_mwh: Optional[float]= None,
    interval_hours: float = 1.0,
    degradation_cost_per_mwh: float = 0.0,
    maximum_equivalent_cycles:
        Optional[float]= None,
    # block charging and discharging in the same hour
    prevent_simultaneous: bool = False,    
) -> pd.DataFrame:
    prices = (
        prices.copy()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if prices.empty:
        raise ValueError(
            "prices cannot be empty"
        )

    if energy_capacity_mwh <= 0.0:
        raise ValueError(
            "energy capacity must be positive"
        )

    if power_capacity_mw <= 0.0:
        raise ValueError(
            "power capacity must be positive"
        )

    if not 0.0 < round_trip_efficiency <= 1.0:
        raise ValueError(
            "round-trip efficiency must lie "
            "between zero and one"
        )

    if interval_hours <= 0.0:
        raise ValueError(
            "interval_hours must be positive"
        )

    if degradation_cost_per_mwh < 0.0:
        raise ValueError(
            "degradation cost cannot be negative"
        )

    if not (
        0.0
        <= initial_soc_mwh
        <= energy_capacity_mwh
    ):
        raise ValueError(
            "initial SOC must lie within "
            "battery capacity"
        )

    if terminal_soc_mwh is None:
        terminal_soc_mwh = (
            initial_soc_mwh
        )

    if not (
        0.0
        <= terminal_soc_mwh
        <= energy_capacity_mwh
    ):
        raise ValueError(
            "terminal SOC must lie within "
            "battery capacity"
        )

    price = prices[
        "price"
    ].to_numpy(dtype=float)

    if not np.all(np.isfinite(price)):
        raise ValueError(
            "prices must be finite"
        )

    number_of_intervals = len(prices)

    charge_efficiency = np.sqrt(
        round_trip_efficiency
    )

    discharge_efficiency = np.sqrt(
        round_trip_efficiency
    )

    # Variables represent MWh during each interval.
    charge_mwh = cp.Variable(
        number_of_intervals,
        nonneg=True,
    )

    discharge_mwh = cp.Variable(
        number_of_intervals,
        nonneg=True,
    )

    state_of_charge_mwh = cp.Variable(
        number_of_intervals + 1
    )

    maximum_interval_energy_mwh = (
        power_capacity_mw
        * interval_hours
    )

    gross_revenue = cp.sum(
        cp.multiply(
            price,
            discharge_mwh - charge_mwh,
        )
    )

    # This treats degradation cost as a cost
    # per MWh discharged.
    degradation_cost = (
        degradation_cost_per_mwh
        * cp.sum(discharge_mwh)
    )

    net_revenue = (
        gross_revenue
        - degradation_cost
    )

    constraints = [
        state_of_charge_mwh[0]
        == initial_soc_mwh,

        state_of_charge_mwh >= 0.0,

        state_of_charge_mwh
        <= energy_capacity_mwh,

        charge_mwh
        <= maximum_interval_energy_mwh,

        discharge_mwh
        <= maximum_interval_energy_mwh,

        # Prevent the optimizer from creating
        # artificial revenue by emptying the battery
        # at the end of the horizon.
        state_of_charge_mwh[-1]
        == terminal_soc_mwh,
    ]

    for interval in range(
        number_of_intervals
    ):
        constraints.append(
            state_of_charge_mwh[
                interval + 1
            ]
            == state_of_charge_mwh[
                interval
            ]
            + charge_mwh[interval]
            * charge_efficiency
            - discharge_mwh[interval]
            / discharge_efficiency
        )

    if maximum_equivalent_cycles is not None:
        if maximum_equivalent_cycles <= 0.0:
            raise ValueError(
                "maximum equivalent cycles "
                "must be positive"
            )

        maximum_discharge_throughput = (
            maximum_equivalent_cycles
            * energy_capacity_mwh
        )

        constraints.append(
            cp.sum(discharge_mwh)
            <= maximum_discharge_throughput
        )

    # one on/off switch per hour so the battery can't do both in one hour
    solver = cp.CLARABEL

    if prevent_simultaneous:
        charge_mode = cp.Variable(
            number_of_intervals,
            boolean=True,
        )

        constraints.append(
            charge_mwh
            <= maximum_interval_energy_mwh
            * charge_mode
        )

        constraints.append(
            discharge_mwh
            <= maximum_interval_energy_mwh
            * (1 - charge_mode)
        )

        solver = cp.SCIPY

    problem = cp.Problem(
        cp.Maximize(net_revenue),
        constraints,
    )

    problem.solve(
        solver=solver
    )

    if problem.status not in {
        "optimal",
        "optimal_inaccurate",
    }:
        raise RuntimeError(
            "optimization failed with status: "
            f"{problem.status}"
        )

    result = pd.DataFrame(
        {
            "timestamp":
                prices["timestamp"],
            "hub":
                prices["hub"],
            "price":
                prices["price"],
            "charge_mwh":
                charge_mwh.value,
            "discharge_mwh":
                discharge_mwh.value,
            "state_of_charge_mwh":
                state_of_charge_mwh.value[1:],
        }
    )

    result["gross_revenue"] = (
        result["discharge_mwh"]
        * result["price"]
        - result["charge_mwh"]
        * result["price"]
    )

    result["degradation_cost"] = (
        degradation_cost_per_mwh
        * result["discharge_mwh"]
    )

    result["net_revenue"] = (
        result["gross_revenue"]
        - result["degradation_cost"]
    )

    # Preserve this column temporarily so your
    # existing app and visualizations still work.
    result["revenue"] = result[
        "net_revenue"
    ]

    result["cumulative_revenue"] = (
        result["net_revenue"].cumsum()
    )

    result["strategy"] = (
        "perfect_foresight"
    )

    return result


# Revenue of a schedule at given prices. Used to score a schedule
# planned on forecast prices against actual prices.
def schedule_revenue(
    price,
    charge_mwh,
    discharge_mwh,
    degradation_cost_per_mwh=0.0,
):
    price = np.asarray(price, dtype=float)
    charge_mwh = np.asarray(charge_mwh, dtype=float)
    discharge_mwh = np.asarray(discharge_mwh, dtype=float)

    return (
        price * (discharge_mwh - charge_mwh)
        - degradation_cost_per_mwh * discharge_mwh
    )


# Best schedule for one day of prices (actual or forecast).
# Starts and ends at the same SOC, per-day cycle cap, no simultaneous
# charge/discharge.
def solve_day(
    price,
    battery: BatteryConfig,
) -> pd.DataFrame:
    price = np.asarray(price, dtype=float)

    day_prices = pd.DataFrame(
        {
            "timestamp": np.arange(len(price)),
            "hub": "day",
            "price": price,
        }
    )

    return run_perfect_foresight_dispatch(
        day_prices,
        energy_capacity_mwh=battery.energy_capacity_mwh,
        power_capacity_mw=battery.power_capacity_mw,
        round_trip_efficiency=battery.round_trip_efficiency,
        initial_soc_mwh=battery.start_soc_mwh,
        terminal_soc_mwh=battery.start_soc_mwh,
        degradation_cost_per_mwh=battery.degradation_cost_per_mwh,
        maximum_equivalent_cycles=battery.max_cycles_per_day,
        prevent_simultaneous=True,
    )


# Perfect-foresight dispatch solved one day at a time, so each day
# is independent.
def run_daily_dispatch(
    prices: pd.DataFrame,
    battery: BatteryConfig,
) -> pd.DataFrame:
    prices = (
        prices.copy()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    day = to_pacific_time(prices["timestamp"]).dt.date

    daily_results = []

    for _, day_prices in prices.groupby(day):
        schedule = solve_day(day_prices["price"], battery)

        # Put the real timestamps and hub back on.
        schedule["timestamp"] = day_prices["timestamp"].array
        schedule["hub"] = day_prices["hub"].to_numpy()

        daily_results.append(schedule)

    result = pd.concat(daily_results, ignore_index=True)

    result["cumulative_revenue"] = (
        result["net_revenue"].cumsum()
    )

    result["strategy"] = (
        "perfect_foresight_daily"
    )

    return result