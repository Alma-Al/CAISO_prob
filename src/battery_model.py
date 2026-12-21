import pandas as pd

from battery_config import BatteryConfig
from clean_prices import to_pacific_time


def run_rule_based_dispatch(
    prices,
    energy_capacity_mwh=100,
    power_capacity_mw=25,
    round_trip_efficiency=0.85,
    initial_soc_mwh=50,
    low_price_quantile=0.25,
    high_price_quantile=0.75,
    lookback_hours=24 * 30,
    minimum_history_hours=24,
    degradation_cost_per_mwh=0.0,
    reset_soc_daily=False,     # start each day at initial_soc_mwh
    max_cycles_per_day=None,
):
    prices = prices.copy().sort_values("timestamp").reset_index(drop=True)

    charge_efficiency = round_trip_efficiency ** 0.5
    discharge_efficiency = round_trip_efficiency ** 0.5

    if degradation_cost_per_mwh < 0.0:
        raise ValueError(
            "degradation cost cannot be negative"
        )

    historical_prices = prices["price"].shift(1)

    prices["low_threshold"] = (
        historical_prices
        .rolling(
            window=lookback_hours,
            min_periods=minimum_history_hours,
        )
        .quantile(low_price_quantile)
    )

    prices["high_threshold"] = (
        historical_prices
        .rolling(
            window=lookback_hours,
            min_periods=minimum_history_hours,
        )
        .quantile(high_price_quantile)
    )

    # for eod settlement - each hour's day, the day's average price, and its last hour
    day = to_pacific_time(prices["timestamp"]).dt.date
    day_average_price = prices.groupby(day)["price"].transform("mean")
    is_last_hour_of_day = day.ne(day.shift(-1))

    soc = initial_soc_mwh
    discharged_today = 0.0  # NEW
    records = []

    for i, row in prices.iterrows():
        price = row["price"]
        low_threshold = row["low_threshold"]
        high_threshold = row["high_threshold"]

        charge_mwh = 0
        discharge_mwh = 0

        if (
            pd.notna(low_threshold)
            and price <= low_threshold
        ):
            available_capacity = energy_capacity_mwh - soc
            charge_mwh = min(power_capacity_mw, available_capacity / charge_efficiency)
            soc += charge_mwh * charge_efficiency

        elif (
            pd.notna(high_threshold)
            and price >= high_threshold
        ):
            available_energy = soc
            discharge_mwh = min(power_capacity_mw, available_energy * discharge_efficiency)

            # stop at the daily cycle cap
            if max_cycles_per_day is not None:
                remaining = max_cycles_per_day * energy_capacity_mwh - discharged_today
                discharge_mwh = min(discharge_mwh, max(remaining, 0.0))

            soc -= discharge_mwh / discharge_efficiency
            discharged_today += discharge_mwh

        gross_revenue = (
            discharge_mwh * price
            - charge_mwh * price
        )

        degradation_cost = (
            degradation_cost_per_mwh
            * discharge_mwh
        )

        # at end of day, settle leftover charge at the day's average
        # price, then reset for tomorrow.
        soc_settlement = 0.0
        end_of_hour_soc = soc

        if reset_soc_daily and is_last_hour_of_day[i]:
            soc_settlement = (soc - initial_soc_mwh) * day_average_price[i]
            soc = initial_soc_mwh

        if is_last_hour_of_day[i]:
            discharged_today = 0.0

        net_revenue = (
            gross_revenue
            - degradation_cost
            + soc_settlement
        )

        records.append({
            "timestamp": row["timestamp"],
            "hub": row["hub"],
            "price": price,
            "low_threshold": low_threshold,
            "high_threshold": high_threshold,
            "charge_mwh": charge_mwh,
            "discharge_mwh": discharge_mwh,
            "state_of_charge_mwh": end_of_hour_soc,
            "gross_revenue": gross_revenue,
            "degradation_cost": degradation_cost,
            "soc_settlement": soc_settlement, 
            "net_revenue": net_revenue,
            "revenue": net_revenue,
        })

    result = pd.DataFrame(records)
    result["cumulative_revenue"] = result["revenue"].cumsum()

    return result


# rule-based strategy under the same per-day rules as the optimizer.
def run_rule_based_daily_dispatch(prices, battery: BatteryConfig, **rule_kwargs):
    result = run_rule_based_dispatch(
        prices,
        energy_capacity_mwh=battery.energy_capacity_mwh,
        power_capacity_mw=battery.power_capacity_mw,
        round_trip_efficiency=battery.round_trip_efficiency,
        initial_soc_mwh=battery.start_soc_mwh,
        degradation_cost_per_mwh=battery.degradation_cost_per_mwh,
        reset_soc_daily=True,
        max_cycles_per_day=battery.max_cycles_per_day,
        **rule_kwargs,
    )
    result["strategy"] = "rule_based_daily"
    return result
