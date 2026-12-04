import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import FORECAST_PATH
from models import get_model_output


# Forecast tab
def render_forecast(store_id, product_id):
    st.subheader("7-Day Demand Forecast")

    st.caption("Forecasted daily demand with 95% prediction intervals.")

    # Load forecast results
    forecast, forecast_error = get_model_output(
        FORECAST_PATH,
        [
            "store_id",
            "product_id",
            "forecast_date",
            "forecast",
            "lower",
            "upper",
        ],
        store_id,
        product_id,
    )

    if forecast is None:
        st.info(f"Seven-day forecast is not available yet. {forecast_error}")

    else:
        forecast["forecast_date"] = pd.to_datetime(
            forecast["forecast_date"],
            errors="coerce",
        )

        for column in ["forecast", "lower", "upper"]:
            forecast[column] = pd.to_numeric(
                forecast[column],
                errors="coerce",
            )

        forecast = forecast.dropna(
            subset=[
                "forecast_date",
                "forecast",
                "lower",
                "upper",
            ]
        )

        forecast = forecast.sort_values("forecast_date")

        forecast = forecast.drop_duplicates(
            subset=["forecast_date"],
            keep="last",
        )

        # Validate prediction intervals
        valid_intervals = (forecast["lower"] <= forecast["forecast"]) & (
            forecast["forecast"] <= forecast["upper"]
        )

        forecast = forecast[valid_intervals].copy()

        # Display the first seven forecast dates
        forecast = forecast.head(7)

        if forecast.empty:
            st.warning("No valid forecast predictions were found for this product.")

        else:
            if len(forecast) != 7:
                st.warning(
                    f"Only {len(forecast)} forecast days are currently available."
                )

            # Forecast summary metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Average Forecasted Demand",
                    f"{forecast['forecast'].mean():.2f}",
                )

            with col2:
                st.metric(
                    "Minimum Forecasted Demand",
                    f"{forecast['forecast'].min():.2f}",
                )

            with col3:
                st.metric(
                    "Maximum Forecasted Demand",
                    f"{forecast['forecast'].max():.2f}",
                )

            # Forecast chart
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

            fig.add_trace(
                go.Scatter(
                    x=forecast["forecast_date"],
                    y=forecast["lower"],
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(50, 120, 220, 0.18)",
                    line={"width": 0},
                    name="95% Prediction Interval",
                    hoverinfo="skip",
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=forecast["forecast_date"],
                    y=forecast["forecast"],
                    mode="lines+markers",
                    name="Forecasted Demand",
                    line={
                        "color": "#2563EB",
                        "width": 3,
                    },
                )
            )

            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Scaled Demand",
                height=430,
                hovermode="x unified",
                margin={
                    "l": 20,
                    "r": 20,
                    "t": 30,
                    "b": 20,
                },
                legend={
                    "orientation": "h",
                    "y": 1.12,
                },
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            # Forecast table
            st.subheader("Daily Forecast Details")

            forecast_table = forecast[
                [
                    "forecast_date",
                    "forecast",
                    "lower",
                    "upper",
                ]
            ].copy()

            forecast_table.columns = [
                "Date",
                "Forecasted Demand",
                "Lower Bound (95%)",
                "Upper Bound (95%)",
            ]

            st.dataframe(
                forecast_table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Date": st.column_config.DateColumn(
                        "Date",
                        format="YYYY-MM-DD",
                    ),
                    "Forecasted Demand": st.column_config.NumberColumn(
                        "Forecasted Demand",
                        format="%.3f",
                    ),
                    "Lower Bound (95%)": st.column_config.NumberColumn(
                        "Lower Bound (95%)",
                        format="%.3f",
                    ),
                    "Upper Bound (95%)": st.column_config.NumberColumn(
                        "Upper Bound (95%)",
                        format="%.3f",
                    ),
                },
            )

            st.info(
                "The shaded area represents the model's "
                "95% prediction interval. Wider intervals "
                "indicate greater uncertainty. "
                "The interval must come from the team's "
                "evaluated forecasting model."
            )
