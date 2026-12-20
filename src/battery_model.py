import pandas as pd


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

    soc = initial_soc_mwh
    records = []

    for _, row in prices.iterrows():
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
            soc -= discharge_mwh / discharge_efficiency

        gross_revenue = (
            discharge_mwh * price
            - charge_mwh * price
        )

        degradation_cost = (
            degradation_cost_per_mwh
            * discharge_mwh
        )

        net_revenue = (
            gross_revenue
            - degradation_cost
        )

        records.append({
            "timestamp": row["timestamp"],
            "hub": row["hub"],
            "price": price,
            "low_threshold": low_threshold,
            "high_threshold": high_threshold,
            "charge_mwh": charge_mwh,
            "discharge_mwh": discharge_mwh,
            "state_of_charge_mwh": soc,
            "gross_revenue": gross_revenue,
            "degradation_cost": degradation_cost,
            "net_revenue": net_revenue,
            "revenue": net_revenue,
        })

    result = pd.DataFrame(records)
    result["cumulative_revenue"] = result["revenue"].cumsum()

    return result
