import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_dispatch(dispatch, title="Battery Dispatch"):
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Market Price",
            "Charge / Discharge",
            "State of Charge",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=dispatch["timestamp"],
            y=dispatch["price"],
            mode="lines",
            name="Price ($/MWh)",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=dispatch["timestamp"],
            y=-dispatch["charge_mwh"],
            name="Charge",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=dispatch["timestamp"],
            y=dispatch["discharge_mwh"],
            name="Discharge",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=dispatch["timestamp"],
            y=dispatch["state_of_charge_mwh"],
            mode="lines",
            name="State of Charge",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        title=title,
        height=800,
        barmode="relative",
        hovermode="x unified",
    )

    fig.update_yaxes(title_text="$/MWh", row=1, col=1)
    fig.update_yaxes(title_text="MWh", row=2, col=1)
    fig.update_yaxes(title_text="MWh", row=3, col=1)

    return fig


def plot_cumulative_revenue(dispatches):
    fig = go.Figure()

    for name, dispatch in dispatches.items():
        fig.add_trace(
            go.Scatter(
                x=dispatch["timestamp"],
                y=dispatch["cumulative_revenue"],
                mode="lines",
                name=name,
            )
        )

    fig.update_layout(
        title="Cumulative Revenue by Strategy",
        xaxis_title="Time",
        yaxis_title="Revenue ($)",
        hovermode="x unified",
    )

    return fig