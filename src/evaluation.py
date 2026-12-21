"""
Step 2: daily evaluation loop.

For each test day and each model:
  1. forecast the day's 24 prices using only data before that day
  2. plan a battery schedule on the forecast
  3. score that schedule at the ACTUAL prices (realized revenue)
  4. regret = best possible revenue for the day - realized revenue
"""
from pathlib import Path

import numpy as np
import pandas as pd

from battery_config import BatteryConfig
from clean_prices import PROJECT_ROOT, load_clean_prices
from dispatch_optimizer import schedule_revenue, solve_day
from forecasting.naive import NaiveForecaster


def evaluate_day(history, actual, model, battery, ceiling_revenue):
    """Score one model on one day."""
    mean, std = model.predict(history)
    mean = np.asarray(mean, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Plan on the forecast, then see what that plan earns at real prices.
    schedule = solve_day(mean, battery)
    realized_revenue = schedule_revenue(
        actual,
        schedule["charge_mwh"],
        schedule["discharge_mwh"],
        battery.degradation_cost_per_mwh,
    ).sum()

    error = mean - actual

    return {
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "mean_forecast_std": np.nan if std is None else float(np.mean(std)),
        "ceiling_revenue": ceiling_revenue,
        "realized_revenue": realized_revenue,
        "regret": ceiling_revenue - realized_revenue,
    }


def run_evaluation(prices, models, battery, start_date, end_date, output_file):
    """
    Run every model on every test day from start_date to end_date.

    Each result is appended to output_file as soon as it's computed, so a
    slow run (e.g. the GP) can be stopped and restarted without redoing days.
    """
    output_path = PROJECT_ROOT / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    series = prices.set_index("timestamp")["price"].sort_index()
    day_of = series.index.date

    # Skip (day, model) pairs that are already in the file.
    done = set()
    if output_path.exists():
        existing = pd.read_csv(output_path)
        done = set(zip(existing["date"], existing["model"]))

    for test_day in pd.date_range(start_date, end_date).date:
        actual = series[day_of == test_day]

        # Daylight-saving days have 23 or 25 hours; forecasts are 24.
        if len(actual) != 24:
            continue

        # Only data from before the test day.
        history = series[series.index < actual.index[0]]

        ceiling_revenue = None

        for model in models:
            if (str(test_day), model.name) in done:
                continue

            # Best possible revenue for the day (planned on actual prices).
            if ceiling_revenue is None:
                ceiling_revenue = solve_day(actual, battery)["revenue"].sum()

            row = {"date": str(test_day), "model": model.name}
            row.update(evaluate_day(history, actual, model, battery, ceiling_revenue))

            pd.DataFrame([row]).to_csv(
                output_path,
                mode="a",
                header=not output_path.exists(),
                index=False,
            )

        print(f"{test_day} done", end="\r")

    return pd.read_csv(output_path)


def summarize(results):
    """One row per model: average error, average regret, capture rate."""
    summary = results.groupby("model").agg(
        days=("date", "count"),
        mae=("mae", "mean"),
        # Every day has 24 hours, so overall RMSE = sqrt(mean of daily RMSE^2).
        rmse=("rmse", lambda r: np.sqrt((r ** 2).mean())),
        mean_regret=("regret", "mean"),
        realized_revenue=("realized_revenue", "sum"),
        ceiling_revenue=("ceiling_revenue", "sum"),
    )

    # Share of the best possible revenue the model's schedules actually earned.
    summary["capture_rate"] = summary["realized_revenue"] / summary["ceiling_revenue"]

    return summary.reset_index()


if __name__ == "__main__":
    battery = BatteryConfig()
    prices = load_clean_prices("data/processed/sp15_2024_full_clean.csv", hub="SP15")

    models = [NaiveForecaster(days=7)]

    # Start in February so every model has at least 4 weeks of history.
    results = run_evaluation(
        prices,
        models,
        battery,
        start_date="2024-02-01",
        end_date="2024-12-31",
        output_file="data/processed/forecast_eval_daily.csv",
    )

    summary = summarize(results)
    summary.to_csv(PROJECT_ROOT / "data/processed/forecast_eval_summary.csv", index=False)
    print()
    print(summary.round(3).to_string(index=False))
