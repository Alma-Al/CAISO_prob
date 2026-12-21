from datetime import date

from data_loader import download_caiso_lmp
from clean_prices import PROJECT_ROOT, clean_caiso_lmp_file, load_clean_prices
from battery_model import run_rule_based_daily_dispatch
from dispatch_optimizer import run_daily_dispatch
from battery_config import BatteryConfig
import pandas as pd
from visualization import plot_dispatch, plot_cumulative_revenue


BATTERY = BatteryConfig(
    energy_capacity_mwh=100.0,
    power_capacity_mw=25.0,
    round_trip_efficiency=0.85,
    start_soc_fraction=0.5,
    max_cycles_per_day=1.0,
)

RAW_FILE = "data/raw/sp15_2024-01-01_2025-01-01_lmp.csv"
CLEAN_FILE = "data/processed/sp15_2024_full_clean.csv"

if not (PROJECT_ROOT / CLEAN_FILE).exists():
    download_caiso_lmp(
        start_date=date(2024, 1, 1),
        end_date=date(2025, 1, 1),
        market="DAM",
        locations=["TH_SP15_GEN-APND"],
        output_file=RAW_FILE,
    )

    clean_caiso_lmp_file(
        raw_file=RAW_FILE,
        output_file=CLEAN_FILE,
        hubs=["SP15"],
    )

prices = load_clean_prices(
    file_path=CLEAN_FILE,
    hub="SP15",
)

# both strategies use the per-day rules
rule_based = run_rule_based_daily_dispatch(prices, BATTERY)

optimized = run_daily_dispatch(prices, BATTERY)

optimized.to_csv(
    "data/processed/sp15_perfect_foresight_dispatch.csv",
    index=False,
)


print("Rule-based revenue:", rule_based["revenue"].sum())
print("Perfect foresight revenue:", optimized["revenue"].sum())
print(
    "Rule-based capture:",
    rule_based["revenue"].sum() / optimized["revenue"].sum()
)


summary = pd.DataFrame([
    {
        "strategy": "rule_based",
        "total_revenue": rule_based["revenue"].sum(),
        "final_soc_mwh": rule_based["state_of_charge_mwh"].iloc[-1],
        "cycles_estimate": rule_based["discharge_mwh"].sum() / BATTERY.energy_capacity_mwh,  
    },
    {
        "strategy": "perfect_foresight",
        "total_revenue": optimized["revenue"].sum(),
        "final_soc_mwh": optimized["state_of_charge_mwh"].iloc[-1],
        "cycles_estimate": optimized["discharge_mwh"].sum() / BATTERY.energy_capacity_mwh,  
    },
])

summary["revenue_per_mw"] = summary["total_revenue"] / BATTERY.power_capacity_mw  
summary.to_csv("data/processed/strategy_summary.csv", index=False)

print(summary)

fig_rule = plot_dispatch(rule_based, title="Rule-Based Battery Dispatch")
fig_opt = plot_dispatch(optimized, title="Perfect-Foresight Battery Dispatch")

fig_revenue = plot_cumulative_revenue({
    "Rule-Based": rule_based,
    "Perfect Foresight": optimized,
})

fig_rule.write_html("data/processed/rule_based_dispatch.html")
fig_opt.write_html("data/processed/perfect_foresight_dispatch.html")
fig_revenue.write_html("data/processed/cumulative_revenue.html")