from datetime import date

from data_loader import download_caiso_lmp
from clean_prices import clean_caiso_lmp_file, load_clean_prices
from battery_model import run_rule_based_dispatch
from dispatch_optimizer import run_perfect_foresight_dispatch
import pandas as pd
from visualization import plot_dispatch, plot_cumulative_revenue


download_caiso_lmp(
    start_date=date(2024, 1, 1),
    end_date=date(2024, 1, 8),
    market="DAM",
    locations=["TH_SP15_GEN-APND"],
    output_file="data/raw/caiso_lmp_gridstatus.csv",
)

clean_caiso_lmp_file(
    raw_file="data/raw/caiso_lmp_gridstatus.csv",
    output_file="data/processed/caiso_lmp_clean.csv",
    hubs=["SP15"],
)

prices = load_clean_prices(
    file_path="data/processed/caiso_lmp_clean.csv",
    hub="SP15",
)

rule_based = run_rule_based_dispatch(prices)

optimized = run_perfect_foresight_dispatch(prices)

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
        "cycles_estimate": rule_based["discharge_mwh"].sum() / 100,
    },
    {
        "strategy": "perfect_foresight",
        "total_revenue": optimized["revenue"].sum(),
        "final_soc_mwh": optimized["state_of_charge_mwh"].iloc[-1],
        "cycles_estimate": optimized["discharge_mwh"].sum() / 100,
    },
])

summary["revenue_per_mw"] = summary["total_revenue"] / 25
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