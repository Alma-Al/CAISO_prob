from datetime import date, timedelta
from pathlib import Path
import sys

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from battery_model import run_rule_based_dispatch
from clean_prices import clean_caiso_lmp_file, load_clean_prices
from data_loader import DEFAULT_TRADING_HUBS, download_caiso_lmp
from dispatch_optimizer import run_perfect_foresight_dispatch
from visualization import plot_cumulative_revenue, plot_dispatch


HUB_OPTIONS = {
    "SP15": "TH_SP15_GEN-APND",
    "NP15": "TH_NP15_GEN-APND",
    "ZP26": "TH_ZP26_GEN-APND",
}


def format_dollars(value):
    return f"${value:,.0f}"


def build_summary(rule_based, optimized, power_capacity_mw, energy_capacity_mwh):
    rows = [
        {
            "strategy": "Rule-Based",
            "total_revenue": rule_based["revenue"].sum(),
            "final_soc_mwh": rule_based["state_of_charge_mwh"].iloc[-1],
            "cycles_estimate": rule_based["discharge_mwh"].sum() / energy_capacity_mwh,
        },
        {
            "strategy": "Perfect Foresight",
            "total_revenue": optimized["revenue"].sum(),
            "final_soc_mwh": optimized["state_of_charge_mwh"].iloc[-1],
            "cycles_estimate": optimized["discharge_mwh"].sum() / energy_capacity_mwh,
        },
    ]

    summary = pd.DataFrame(rows)
    summary["revenue_per_mw"] = summary["total_revenue"] / power_capacity_mw
    return summary


@st.cache_data(show_spinner=False)
def load_and_run_dispatch(
    start_date,
    end_date,
    hub_label,
    energy_capacity_mwh,
    power_capacity_mw,
    round_trip_efficiency,
    initial_soc_mwh,
    low_price_quantile,
    high_price_quantile,
    degradation_cost_per_mwh,
    maximum_equivalent_cycles,
):
    node = HUB_OPTIONS[hub_label]
    safe_start = str(start_date)
    safe_end = str(end_date)
    raw_file = f"data/raw/{hub_label.lower()}_{safe_start}_{safe_end}_lmp.csv"
    clean_file = f"data/processed/{hub_label.lower()}_{safe_start}_{safe_end}_clean.csv"

    download_caiso_lmp(
        start_date=start_date,
        end_date=end_date,
        market="DAM",
        locations=[node],
        output_file=raw_file,
        sleep=1,
    )

    clean_caiso_lmp_file(
        raw_file=raw_file,
        output_file=clean_file,
        hubs=[hub_label],
    )

    prices = load_clean_prices(file_path=clean_file, hub=hub_label)

    rule_based = run_rule_based_dispatch(
        prices,
        energy_capacity_mwh=energy_capacity_mwh,
        power_capacity_mw=power_capacity_mw,
        round_trip_efficiency=round_trip_efficiency,
        initial_soc_mwh=initial_soc_mwh,
        low_price_quantile=low_price_quantile,
        high_price_quantile=high_price_quantile,
        degradation_cost_per_mwh=(
            degradation_cost_per_mwh
        ),
    )
    rule_based["strategy"] = "rule_based"

    optimized = run_perfect_foresight_dispatch(
        prices,
        energy_capacity_mwh=energy_capacity_mwh,
        power_capacity_mw=power_capacity_mw,
        round_trip_efficiency=round_trip_efficiency,
        initial_soc_mwh=initial_soc_mwh,
        terminal_soc_mwh=(initial_soc_mwh),
        interval_hours=1.0,
        degradation_cost_per_mwh=(degradation_cost_per_mwh),
        maximum_equivalent_cycles=(maximum_equivalent_cycles),
    )

    summary = build_summary(
        rule_based=rule_based,
        optimized=optimized,
        power_capacity_mw=power_capacity_mw,
        energy_capacity_mwh=energy_capacity_mwh,
    )

    return prices, rule_based, optimized, summary


st.set_page_config(
    page_title="CAISO Battery Dispatch Optimizer",
    layout="wide",
)

st.title("CAISO Battery Dispatch Optimizer")
st.caption(
    "Model grid-scale battery arbitrage revenue using CAISO day-ahead LMP data from GridStatus."
)

with st.sidebar:
    st.header("Market Data")
    hub_label = st.selectbox("CAISO hub", list(HUB_OPTIONS.keys()), index=0)
    start_date = st.date_input("Start date", value=date(2024, 1, 1))
    end_date = st.date_input("End date", value=date(2024, 1, 8))

    st.header("Battery")
    energy_capacity_mwh = st.number_input("Energy capacity (MWh)", min_value=1.0, value=100.0, step=10.0)
    power_capacity_mw = st.number_input("Power capacity (MW)", min_value=1.0, value=25.0, step=5.0)
    round_trip_efficiency = st.slider("Round-trip efficiency", min_value=0.50, max_value=1.00, value=0.85, step=0.01)
    initial_soc_mwh = st.number_input("Initial state of charge (MWh)", min_value=0.0, value=50.0, step=5.0)

    st.header("Rule-Based Strategy")
    low_price_quantile = st.slider("Charge below price quantile", min_value=0.05, max_value=0.45, value=0.25, step=0.05)
    high_price_quantile = st.slider("Discharge above price quantile", min_value=0.55, max_value=0.95, value=0.75, step=0.05)

    degradation_cost_per_mwh = (
        st.number_input(
            "Degradation cost ($/MWh discharged)",
            min_value=0.0,
            value=5.0,
            step=1.0,
        )
    )

    maximum_equivalent_cycles = (
        st.number_input(
            "Maximum equivalent cycles",
            min_value=0.1,
            value=2.0,
            step=0.1,
        )
    )
    run_button = st.button("Run dispatch model", type="primary", use_container_width=True)

    if st.button(
        "Clear saved results",
        use_container_width=True,
    ):
        st.session_state.pop(
            "dispatch_results",
            None,
        )
        st.cache_data.clear()
        st.rerun()


if end_date <= start_date:
    st.error("End date must be after start date.")
    st.stop()

if initial_soc_mwh > energy_capacity_mwh:
    st.error("Initial state of charge cannot exceed energy capacity.")
    st.stop()

if high_price_quantile <= low_price_quantile:
    st.error("Discharge quantile must be higher than charge quantile.")
    st.stop()

if run_button:
    with st.spinner("Downloading CAISO prices and solving dispatch strategies..."):
        try:
            prices, rule_based, optimized, summary = load_and_run_dispatch(
                start_date=start_date,
                end_date=end_date,
                hub_label=hub_label,
                energy_capacity_mwh=energy_capacity_mwh,
                power_capacity_mw=power_capacity_mw,
                round_trip_efficiency=round_trip_efficiency,
                initial_soc_mwh=initial_soc_mwh,
                low_price_quantile=low_price_quantile,
                high_price_quantile=high_price_quantile,
                degradation_cost_per_mwh=degradation_cost_per_mwh,
                maximum_equivalent_cycles=maximum_equivalent_cycles,
            )
        except Exception as exc:
            st.error(f"Could not run dispatch model: {exc}")
            st.stop()

    st.session_state["dispatch_results"] = {
        "prices": prices,
        "rule_based": rule_based,
        "optimized": optimized,
        "summary": summary,
    }

if "dispatch_results" not in st.session_state:
    st.info(
        "Choose inputs in the sidebar and "
        "run the dispatch model."
    )
    st.stop()

dispatch_results = st.session_state["dispatch_results"]
prices = dispatch_results["prices"]
rule_based = dispatch_results["rule_based"]
optimized = dispatch_results["optimized"]
summary = dispatch_results["summary"]

rule_revenue = summary.loc[summary["strategy"] == "Rule-Based", "total_revenue"].iloc[0]
opt_revenue = summary.loc[summary["strategy"] == "Perfect Foresight", "total_revenue"].iloc[0]
capture_rate = rule_revenue / opt_revenue if opt_revenue else 0
revenue_improvement = (
    (opt_revenue - rule_revenue)
    / abs(rule_revenue)
    if rule_revenue
    else float("nan")
)
avg_price = prices["price"].mean()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Rule-Based Revenue", format_dollars(rule_revenue))
col2.metric("Oracle Revenue", format_dollars(opt_revenue))
col3.metric("Rule-Based Capture", f"{capture_rate:.1%}")
col4.metric("Oracle Improvement", f"{revenue_improvement:.1%}")
col5.metric("Average Price", f"${avg_price:,.2f}/MWh")

st.subheader("Strategy Comparison")
display_summary = summary.copy()
display_summary["total_revenue"] = display_summary["total_revenue"].map(lambda x: f"${x:,.0f}")
display_summary["final_soc_mwh"] = display_summary["final_soc_mwh"].map(lambda x: f"{x:,.1f}")
display_summary["cycles_estimate"] = display_summary["cycles_estimate"].map(lambda x: f"{x:,.2f}")
display_summary["revenue_per_mw"] = display_summary["revenue_per_mw"].map(lambda x: f"${x:,.0f}")
st.dataframe(display_summary, use_container_width=True, hide_index=True)

tab_revenue, tab_rule, tab_opt, tab_data = st.tabs(
    ["Revenue", "Rule-Based Dispatch", "Perfect Foresight", "Data"]
)

with tab_revenue:
    st.plotly_chart(
        plot_cumulative_revenue(
            {
                "Rule-Based": rule_based,
                "Perfect Foresight": optimized,
            }
        ),
        use_container_width=True,
    )

with tab_rule:
    st.plotly_chart(
        plot_dispatch(rule_based, title="Rule-Based Battery Dispatch"),
        use_container_width=True,
    )

with tab_opt:
    st.plotly_chart(
        plot_dispatch(optimized, title="Perfect-Foresight Battery Dispatch"),
        use_container_width=True,
    )

with tab_data:
    st.write("Clean CAISO LMP data")
    st.dataframe(prices, use_container_width=True)

    st.write("Dispatch outputs")
    data_choice = st.selectbox("Output table", ["Rule-Based", "Perfect Foresight"])
    selected = rule_based if data_choice == "Rule-Based" else optimized
    st.dataframe(selected, use_container_width=True)

    st.download_button(
        "Download selected dispatch CSV",
        selected.to_csv(index=False),
        file_name=f"{data_choice.lower().replace(' ', '_')}_dispatch.csv",
        mime="text/csv",
    )
