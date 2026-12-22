"""Results table, shape diagnostics and plots. Reads evaluation.py's output."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from battery_config import BatteryConfig
from battery_model import run_rule_based_daily_dispatch
from clean_prices import PROJECT_ROOT, load_clean_prices
from evaluation import summarize

OUT = PROJECT_ROOT / "data/processed"

# flat_21d is left out of the plots (its regret swamps the scale).
MODELS = ["naive_21d", "bayesian_ar_21d", "gp_21d", "gp_daily_21d", "naive_7d"]
LABELS = {"naive_21d": "Naive (21d)", "bayesian_ar_21d": "Bayesian AR (21d)", "gp_21d": "GP (21d)",
          "gp_daily_21d": "GP daily+noise (21d)", "naive_7d": "Naive 7d (reference)",
          "rule_based": "Rule-based", "ceiling": "Perfect foresight"}
COLORS = {"naive_21d": "#257de0", "bayesian_ar_21d": "#f47230", "gp_21d": "#00b894",
          "gp_daily_21d": "#f2a600", "naive_7d": "#9c9c9c",
          "rule_based": "#ee7fac", "ceiling": "#666666"}
DASH = {"naive_7d": "dot"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e8e8e8"


# ---------- diagnostics ----------

def day_diagnostics(hourly):
    """
    Per (date, model):
      rank_corr       Spearman correlation of forecast vs. actual hourly prices
      schedule_match  share of ideal charge/discharge energy placed in the same hours
      spread_ratio    (top-4 minus bottom-4 mean) of forecast / same for actual; <1 = too flat
    """
    def one_day(g):
        f, a = g["forecast"], g["actual"]
        top_bottom = lambda x: np.sort(x)[-4:].mean() - np.sort(x)[:4].mean()
        matched = (np.minimum(g["charge_plan"], g["charge_ideal"]).sum()
                   + np.minimum(g["discharge_plan"], g["discharge_ideal"]).sum())
        ideal = g["charge_ideal"].sum() + g["discharge_ideal"].sum()
        return pd.Series({
            "rank_corr": f.rank().corr(a.rank()) if f.nunique() > 1 else np.nan,
            "schedule_match": matched / ideal if ideal > 0 else np.nan,
            "spread_ratio": top_bottom(f.to_numpy()) / max(top_bottom(a.to_numpy()), 1e-6),
        })

    cols = ["forecast", "actual", "charge_plan", "charge_ideal", "discharge_plan", "discharge_ideal"]
    return hourly.groupby(["date", "model"])[cols].apply(one_day).reset_index()


def rule_based_daily(prices, battery, dates):
    """Rule-based revenue per test day (non-forecasting reference)."""
    rb = run_rule_based_daily_dispatch(prices, battery)
    rb["date"] = rb["timestamp"].dt.date.astype(str)
    daily = rb.groupby("date")["revenue"].sum()
    return daily.reindex(dates)


# ---------- plots ----------

def style(fig, title):
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(color=TEXT, size=18)),
        font=dict(color=TEXT, size=13),
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
        legend=dict(font=dict(color=TEXT)),
        margin=dict(t=90),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=MUTED, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=MUTED, tickfont=dict(color=MUTED))
    return fig


def plot_error_vs_regret(daily):
    """One panel per model: each dot is a test day."""
    fig = make_subplots(
        rows=1, cols=len(MODELS), shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.04,
        subplot_titles=[
            f"{LABELS[m]}  (r = {daily[daily.model == m].mae.corr(daily[daily.model == m].regret):.2f})"
            for m in MODELS
        ],
    )
    for i, m in enumerate(MODELS, start=1):
        d = daily[daily.model == m]
        fig.add_trace(go.Scatter(
            x=d["mae"], y=d["regret"], mode="markers", name=LABELS[m],
            marker=dict(size=8, color=COLORS[m], opacity=0.6, line=dict(width=1, color="white")),
            customdata=d["date"],
            hovertemplate="%{customdata}<br>MAE $%{x:.1f}/MWh<br>Regret $%{y:,.0f}<extra>" + LABELS[m] + "</extra>",
        ), row=1, col=i)
        fig.update_xaxes(title_text="Forecast error, MAE ($/MWh)", row=1, col=i)
    fig.update_yaxes(title_text="Regret ($ lost that day)", row=1, col=1)
    fig.update_layout(height=520, showlegend=False)
    return style(fig, "Forecast error vs. money lost, per test day (r = correlation)")


def plot_cumulative(daily, rule_daily):
    """Cumulative revenue (top) and cumulative regret (bottom)."""
    wide = daily.pivot(index="date", columns="model", values="realized_revenue").sort_index()
    ceiling = daily.drop_duplicates("date").set_index("date")["ceiling_revenue"].sort_index()
    regret = daily.pivot(index="date", columns="model", values="regret").sort_index()
    dates = pd.to_datetime(wide.index)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=["Cumulative revenue",
                                        "Cumulative regret (forecast models only)"])

    fig.add_trace(go.Scatter(x=dates, y=ceiling.cumsum(), name=LABELS["ceiling"], mode="lines",
                             line=dict(color=COLORS["ceiling"], width=2, dash="dash"),
                             hovertemplate="$%{y:,.0f}"), row=1, col=1)
    for m in MODELS:
        fig.add_trace(go.Scatter(x=dates, y=wide[m].cumsum(), name=LABELS[m], mode="lines",
                                 line=dict(color=COLORS[m], width=2, dash=DASH.get(m)), legendgroup=m,
                                 hovertemplate="$%{y:,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=rule_daily.sort_index().cumsum(), name=LABELS["rule_based"],
                             mode="lines", line=dict(color=COLORS["rule_based"], width=2),
                             hovertemplate="$%{y:,.0f}"), row=1, col=1)

    for m in MODELS:
        fig.add_trace(go.Scatter(x=dates, y=regret[m].cumsum(), name=LABELS[m], mode="lines",
                                 line=dict(color=COLORS[m], width=2, dash=DASH.get(m)), legendgroup=m,
                                 showlegend=False,
                                 hovertemplate="$%{y:,.0f}"), row=2, col=1)

    fig.update_yaxes(title_text="$", row=1, col=1)
    fig.update_yaxes(title_text="$ lost vs. perfect foresight", row=2, col=1)
    fig.update_layout(height=800, hovermode="x unified")
    return style(fig, "Revenue from planning on each forecast (test days, Feb–Dec 2024)")


def plot_accuracy_vs_money(summary):
    """MAE and mean regret per model, side by side."""
    s = summary.set_index("model").loc[MODELS]
    names = [LABELS[m] for m in MODELS]
    colors = [COLORS[m] for m in MODELS]

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Forecast error, MAE ($/MWh) — lower is better",
                                        "Mean regret ($ lost per day) — lower is better"])
    fig.add_trace(go.Bar(x=names, y=s["mae"], marker_color=colors, width=0.5, showlegend=False,
                         text=[f"${v:.2f}" for v in s["mae"]], textposition="outside",
                         textfont=dict(color=TEXT), hovertemplate="%{x}: $%{y:.2f}<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=s["mean_regret"], marker_color=colors, width=0.5,
                         showlegend=False,
                         text=[f"${v:,.0f}" for v in s["mean_regret"]],
                         customdata=100 * s["capture_rate"],
                         textposition="outside", textfont=dict(color=TEXT),
                         hovertemplate="%{x}: $%{y:,.0f}/day<br>%{customdata:.1f}% of best revenue captured"
                                       "<extra></extra>"),
                  row=1, col=2)
    fig.update_yaxes(range=[0, s["mae"].max() * 1.2], row=1, col=1)
    fig.update_yaxes(range=[0, s["mean_regret"].max() * 1.2], row=1, col=2)
    fig.update_layout(height=480, barcornerradius=4)
    return style(fig, "Forecast error and money lost, by model")


# ---------- main ----------

if __name__ == "__main__":
    battery = BatteryConfig()
    prices = load_clean_prices("data/processed/sp15_2024_full_clean.csv", hub="SP15")
    daily = pd.read_csv(OUT / "forecast_eval_daily.csv")
    hourly = pd.read_csv(OUT / "forecast_eval_hourly.csv")

    summary = summarize(daily)
    diag = day_diagnostics(hourly)
    summary = summary.merge(
        diag.groupby("model").agg(rank_corr=("rank_corr", "mean"),
                                  schedule_match=("schedule_match", "mean"),
                                  spread_ratio=("spread_ratio", "median")).reset_index(),
        on="model",
    )

    # Rule-based reference row (no MAE / RMSE).
    dates = sorted(daily["date"].unique())
    rule_daily = rule_based_daily(prices, battery, dates)
    ceiling = daily.drop_duplicates("date").set_index("date")["ceiling_revenue"]
    summary = pd.concat([summary, pd.DataFrame([{
        "model": "rule_based", "days": len(dates),
        "mean_regret": (ceiling - rule_daily).mean(),
        "realized_revenue": rule_daily.sum(), "ceiling_revenue": ceiling.sum(),
        "capture_rate": rule_daily.sum() / ceiling.sum(),
    }])], ignore_index=True)

    summary.to_csv(OUT / "forecast_eval_summary.csv", index=False)
    diag.to_csv(OUT / "forecast_eval_diagnostics.csv", index=False)
    print(summary.round(3).to_string(index=False))

    plot_error_vs_regret(daily).write_html(OUT / "eval_error_vs_regret.html")
    plot_cumulative(daily, rule_daily).write_html(OUT / "eval_cumulative_revenue.html")
    plot_accuracy_vs_money(summary).write_html(OUT / "eval_accuracy_vs_money.html")
    print("Plots written to", OUT)
