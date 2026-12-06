
"""Planner-friendly seven-day DLinear demand forecast."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import FORECAST_PATH
from models import get_model_output


# Load predictions for the selected store and product
def prepare_forecast(store_id, product_id):
    required = [
        "store_id", "product_id", "forecast_date",
        "forecast", "lower", "upper",
    ]
    data, error = get_model_output(
        FORECAST_PATH, required, store_id, product_id
    )
    if data is None:
        return None, error

    data = data.copy()
    data["forecast_date"] = pd.to_datetime(
        data["forecast_date"], errors="coerce"
    ).dt.normalize()
    for column in ["forecast", "lower", "upper"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(
        subset=["forecast_date", "forecast", "lower", "upper"]
    )
    data = data.sort_values("forecast_date")
    data = data.drop_duplicates(subset="forecast_date", keep="last")

    # Model output should contain nonnegative, ordered quantiles
    valid = (
        (data["lower"] >= 0)
        & (data["lower"] <= data["forecast"])
        & (data["forecast"] <= data["upper"])
    )
    if not valid.all():
        return None, "Some predictions have invalid uncertainty bounds."
    if data.empty:
        return None, "No valid forecast records are available."

    # This page displays one seven-day forecast, not rolling origins
    if len(data) > 7:
        return None, (
            "Multiple forecast periods were found. "
            "Select a single seven-day forecast output file."
        )
    return data, None


# Display the seven-day forecast page
def render_forecast(store_id, product_id):
    st.subheader("7-Day Demand Forecast")
    st.caption("Predicted demand for the selected store and product.")

    forecast, error = prepare_forecast(store_id, product_id)
    if forecast is None:
        st.info(error)
        return

    # Identify the dates included in the saved forecast
    first_day = forecast["forecast_date"].min()
    last_day = forecast["forecast_date"].max()
    history_end = first_day - pd.Timedelta(days=1)
    expected_days = pd.date_range(first_day, periods=7, freq="D")
    complete = (
        len(forecast) == 7
        and forecast["forecast_date"].tolist() == list(expected_days)
    )

    st.markdown(
        f"**Forecast period:** {first_day:%b %d} – "
        f"{last_day:%b %d, %Y}"
    )
    st.caption(
        f"Historical snapshot · Forecast starts after "
        f"{history_end:%b %d, %Y} · DLinear Quantile model"
    )
    if not complete:
        st.warning(
            f"Only {len(forecast)} forecast date(s) are available, "
            "or the seven dates are not consecutive. "
            "The summary uses only the available dates."
        )

    # Highlight the day with the highest forecast
    peak = forecast.loc[forecast["forecast"].idxmax()]
    st.markdown(
        f"**Forecast insight:** Demand is expected to peak on "
        f"**{peak['forecast_date']:%B %d}**, at "
        f"**{peak['forecast']:.2f} scaled units**."
    )

    # Planner-friendly summary metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Total Forecasted Demand",
            f"{forecast['forecast'].sum():.2f}",
            help="Sum of predicted demand over the displayed dates.",
        )
    with col2:
        st.metric(
            "Average Daily Demand",
            f"{forecast['forecast'].mean():.2f}",
            help="Average predicted demand per displayed day.",
        )
    with col3:
        st.metric(
            "Peak Daily Demand",
            f"{peak['forecast']:.2f}",
            help=f"Highest predicted demand, on {peak['forecast_date']:%b %d}.",
        )

    # Plot the upper edge of the model interval
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=forecast["forecast_date"],
            y=forecast["upper"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Fill the region between lower and upper model quantiles
    fig.add_trace(
        go.Scatter(
            x=forecast["forecast_date"],
            y=forecast["lower"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(79, 114, 216, 0.16)",
            name="95% Model Interval",
            hoverinfo="skip",
        )
    )

    # Draw forecasted demand with lower and upper values on hover
    fig.add_trace(
        go.Scatter(
            x=forecast["forecast_date"],
            y=forecast["forecast"],
            mode="lines+markers",
            name="Forecasted Demand",
            line={"color": "#4169D6", "width": 3},
            marker={"color": "#4169D6", "size": 7},
            customdata=forecast[["lower", "upper"]].to_numpy(),
            hovertemplate=(
                "%{x|%b %d, %Y}"
                "<br>Forecast: %{y:.3f}"
                "<br>Lower bound: %{customdata[0]:.3f}"
                "<br>Upper bound: %{customdata[1]:.3f}"
                "<extra></extra>"
            ),
        )
    )

    # Keep the styling consistent with the demand chart
    fig.update_layout(
        height=440,
        template="plotly_white",
        hovermode="closest",
        xaxis={
            "title": "Date",
            "tickmode": "array",
            "tickvals": forecast["forecast_date"].tolist(),
            "tickformat": "%b %d",
            "showgrid": False,
        },
        yaxis={
            "title": "Demand (scaled units)",
            "rangemode": "tozero",
            "gridcolor": "#EEF0F4",
            "zerolinecolor": "#DDE2E9",
        },
        legend={"orientation": "h", "y": 1.13, "x": 0},
        margin={"l": 20, "r": 20, "t": 45, "b": 25},
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="forecast_demand_chart",
    )
    st.caption(
        "Shaded area = nominal 95% model interval "
        "(raw quantiles, not conformal-calibrated). "
        "Demand is shown in scaled units."
    )

    # Show exact daily predictions in a readable table
    st.subheader("Daily Forecast Details")
    table = forecast[
        ["forecast_date", "forecast", "lower", "upper"]
    ].rename(
        columns={
            "forecast_date": "Date",
            "forecast": "Forecast",
            "lower": "Lower Bound",
            "upper": "Upper Bound",
        }
    )
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(
                "Date", format="YYYY-MM-DD"
            ),
            "Forecast": st.column_config.NumberColumn(
                "Forecast", format="%.3f"
            ),
            "Lower Bound": st.column_config.NumberColumn(
                "Lower Bound", format="%.3f"
            ),
            "Upper Bound": st.column_config.NumberColumn(
                "Upper Bound", format="%.3f"
            ),
        },
    )

    # Allow planners to export just the selected product's forecast
    st.download_button(
        "Download Forecast CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_store_{store_id}_product_{product_id}.csv",
        mime="text/csv",
        key="download_selected_forecast",
    )
