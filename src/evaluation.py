"""
Daily forecast evaluation. For each test day and model:
  1. forecast 24 prices from data before the day
  2. optimize the schedule on the forecast
  3. score it at actual prices (realized revenue)
  4. regret = perfect-foresight revenue - realized revenue
"""
from pathlib import Path

import numpy as np
import pandas as pd

from battery_config import BatteryConfig
from clean_prices import PROJECT_ROOT, load_clean_prices
from dispatch_optimizer import schedule_revenue, solve_day
from forecasting.naive import FlatForecaster, NaiveForecaster
from forecasting.gp import GPForecaster
from forecasting.bayesian_ar import BayesianARForecaster


def evaluate_day(history, actual, model, battery, ceiling_schedule):
    """Score one model on one day. Returns (daily scores, hourly detail)."""
    ceiling_revenue = ceiling_schedule["revenue"].sum()
    mean, std = model.predict(history)
    mean = np.asarray(mean, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Plan on the forecast, settle at actual prices.
    schedule = solve_day(mean, battery)
    realized_revenue = schedule_revenue(
        actual,
        schedule["charge_mwh"],
        schedule["discharge_mwh"],
        battery.degradation_cost_per_mwh,
    ).sum()

    error = mean - actual

    daily = {
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "mean_forecast_std": np.nan if std is None else float(np.mean(std)),
        "ceiling_revenue": ceiling_revenue,
        "realized_revenue": realized_revenue,
        "regret": ceiling_revenue - realized_revenue,
    }

    # Hourly forecasts and both schedules, used by analysis.py.
    hourly = pd.DataFrame({
        "hour": np.arange(24),
        "actual": actual,
        "forecast": mean,
        "forecast_std": np.nan if std is None else np.asarray(std, dtype=float),
        "charge_plan": schedule["charge_mwh"].to_numpy(),
        "discharge_plan": schedule["discharge_mwh"].to_numpy(),
        "charge_ideal": ceiling_schedule["charge_mwh"].to_numpy(),
        "discharge_ideal": ceiling_schedule["discharge_mwh"].to_numpy(),
    })

    return daily, hourly


def run_evaluation(prices, models, battery, start_date, end_date, output_file, hourly_file):
    """
    Run every model on every test day in [start_date, end_date].

    Results are appended to output_file (one row per day/model) and
    hourly_file (24 rows) as they're computed; reruns skip finished pairs.
    """
    output_path = PROJECT_ROOT / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hourly_path = PROJECT_ROOT / hourly_file

    series = prices.set_index("timestamp")["price"].sort_index()
    day_of = series.index.date

    done = set()
    if output_path.exists():
        existing = pd.read_csv(output_path)
        done = set(zip(existing["date"], existing["model"]))

    for test_day in pd.date_range(start_date, end_date).date:
        actual = series[day_of == test_day]

        # Skip DST days (23 or 25 hours).
        if len(actual) != 24:
            continue

        history = series[series.index < actual.index[0]]

        ceiling_schedule = None

        for model in models:
            if (str(test_day), model.name) in done:
                continue

            # Perfect-foresight schedule, solved once per day.
            if ceiling_schedule is None:
                ceiling_schedule = solve_day(actual, battery)

            daily, hourly = evaluate_day(history, actual, model, battery, ceiling_schedule)

            row = {"date": str(test_day), "model": model.name}
            row.update(daily)

            pd.DataFrame([row]).to_csv(
                output_path,
                mode="a",
                header=not output_path.exists(),
                index=False,
            )

            hourly.insert(0, "model", model.name)
            hourly.insert(0, "date", str(test_day))
            hourly.to_csv(
                hourly_path,
                mode="a",
                header=not hourly_path.exists(),
                index=False,
            )

        print(f"{test_day} done", end="\r")

    return pd.read_csv(output_path)


def summarize(results):
    """Per-model MAE, RMSE, mean regret and capture rate."""
    summary = results.groupby("model").agg(
        days=("date", "count"),
        mae=("mae", "mean"),
        # Equal-length days, so pooled RMSE = sqrt(mean of daily RMSE^2).
        rmse=("rmse", lambda r: np.sqrt((r ** 2).mean())),
        mean_regret=("regret", "mean"),
        realized_revenue=("realized_revenue", "sum"),
        ceiling_revenue=("ceiling_revenue", "sum"),
    )

    summary["capture_rate"] = summary["realized_revenue"] / summary["ceiling_revenue"]

    return summary.reset_index()


if __name__ == "__main__":
    battery = BatteryConfig()
    prices = load_clean_prices("data/processed/sp15_2024_full_clean.csv", hub="SP15")

    # All models use 21 days of history; naive_7d is the original baseline, kept as a reference.
    models = [
        FlatForecaster(days=21),
        NaiveForecaster(days=21),
        BayesianARForecaster(window_days=21, n_samples=1000),
        GPForecaster(window_days=21, n_samples=1000),
        GPForecaster(window_days=21, n_samples=1000, daily_only=True),
        NaiveForecaster(days=7),
    ]

    # Start in February so every model has a full window.
    results = run_evaluation(
        prices,
        models,
        battery,
        start_date="2024-02-01",
        end_date="2024-12-31",
        output_file="data/processed/forecast_eval_daily.csv",
        hourly_file="data/processed/forecast_eval_hourly.csv",
    )

    summary = summarize(results)
    summary.to_csv(PROJECT_ROOT / "data/processed/forecast_eval_summary.csv", index=False)
    print()
    print(summary.round(3).to_string(index=False))
