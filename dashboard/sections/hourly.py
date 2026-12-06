
"""Planner-friendly hourly demand chart."""

from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import DLINEAR_PATH, PROJECT_ROOT


# Original dataset containing recorded hourly sales
RAW_HOURLY_PATH = PROJECT_ROOT / "data" / "data" / "train.parquet"


# Load model estimates for one day
@st.cache_data(show_spinner=False, max_entries=5)
def load_hourly_data(path, selected_day, file_modified):
    start = pd.Timestamp(selected_day)
    end = start + timedelta(days=1)

    return pd.read_parquet(
        path,
        filters=[
            ("datetime", ">=", start),
            ("datetime", "<", end),
        ],
    )


# Load recorded hourly sales for the selected product and day
@st.cache_data(show_spinner=False, max_entries=20)
def load_recorded_sales(
    path, selected_day, store_id, product_id, file_modified
):
    return pd.read_parquet(
        path,
        columns=[
            "store_id",
            "product_id",
            "dt",
            "hours_sale",
            "hours_stock_status",
        ],
        filters=[
            ("dt", "=", str(selected_day)),
            ("store_id", "=", int(store_id)),
            ("product_id", "=", int(product_id)),
        ],
    )


# Match store and product IDs
def matching_ids(values, selected_id):
    values = (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
    )

    selected = str(selected_id).strip()

    return values == selected


# Find an available quantile column
def find_column(data, names):
    return next(
        (name for name in names if name in data.columns),
        None,
    )


# Hourly demand view
def render_hourly(filtered, store_id, product_id):
    st.subheader("Hourly Demand")
    st.caption("Recorded sales and estimated stockout demand by hour.")

    if filtered.empty or "date" not in filtered.columns:
        st.info("No dates available for this product.")
        return

    # Select a day
    available_days = sorted(
        pd.to_datetime(
            filtered["date"],
            errors="coerce",
        ).dt.date.dropna().unique()
    )

    if not available_days:
        st.info("No valid dates available.")
        return

    selected_day = st.selectbox(
        "Select a day",
        options=available_days,
        format_func=lambda day: day.strftime("%b %d, %Y"),
        key="hourly_selected_day",
    )

    # Prepare 24 hourly positions
    hours = pd.DataFrame({"hour": range(24)})
    hours["actual_sales"] = np.nan
    hours["stock_status"] = np.nan

    # Load actual recorded sales
    has_raw_data = False

    if RAW_HOURLY_PATH.exists():
        try:
            raw = load_recorded_sales(
                str(RAW_HOURLY_PATH),
                selected_day,
                store_id,
                product_id,
                RAW_HOURLY_PATH.stat().st_mtime_ns,
            )

            if not raw.empty:
                if len(raw) > 1:
                    st.warning(
                        "Multiple original records found for this day. "
                        "Using the last record."
                    )

                record = raw.iloc[-1]

                sales = np.asarray(
                    record["hours_sale"],
                    dtype=float,
                )

                status = np.asarray(
                    record["hours_stock_status"],
                    dtype=float,
                )

                if len(sales) == 24 and len(status) == 24:
                    if np.isin(status, [0, 1]).all():
                        has_raw_data = True

                        # Status 0 means in stock
                        hours["stock_status"] = status

                        # Display actual sales only when in stock
                        hours["actual_sales"] = np.where(
                            status == 0,
                            sales,
                            np.nan,
                        )
                    else:
                        st.warning(
                            "Unexpected hourly stock-status values."
                        )
                else:
                    st.warning(
                        "Original hourly arrays do not contain 24 values."
                    )

        except Exception as error:
            st.warning(
                f"Unable to load recorded hourly sales: {error}"
            )

    # Prepare model-estimated stockout demand
    hourly = pd.DataFrame(
        columns=[
            "hour",
            "estimated_demand",
            "lower",
            "upper",
        ]
    )

    if DLINEAR_PATH.exists():
        try:
            model_data = load_hourly_data(
                str(DLINEAR_PATH),
                selected_day,
                DLINEAR_PATH.stat().st_mtime_ns,
            )

        except Exception as error:
            st.warning(
                f"Unable to load hourly estimates: {error}"
            )
            model_data = pd.DataFrame()

        if not model_data.empty:
            required = {
                "datetime",
                "store_id",
                "product_id",
                "estimated_demand",
            }

            missing = required - set(model_data.columns)

            if missing:
                st.error(
                    "Missing hourly columns: "
                    + ", ".join(sorted(missing))
                )
                return

            # Match selected store and product
            model_data = model_data[
                matching_ids(
                    model_data["store_id"],
                    store_id,
                )
                & matching_ids(
                    model_data["product_id"],
                    product_id,
                )
            ].copy()

            # Keep only model-flagged stockout hours
            if "is_stockout" in model_data.columns:
                stockout = (
                    model_data["is_stockout"]
                    .astype("string")
                    .str.lower()
                    .isin(["true", "1", "yes"])
                )

                model_data = model_data[stockout].copy()

            # Convert timestamps and estimates
            model_data["datetime"] = pd.to_datetime(
                model_data["datetime"],
                errors="coerce",
            )

            model_data["estimated_demand"] = pd.to_numeric(
                model_data["estimated_demand"],
                errors="coerce",
            )

            model_data = model_data.dropna(
                subset=["datetime", "estimated_demand"]
            ).copy()

            if not model_data.empty:
                model_data["hour"] = (
                    model_data["datetime"].dt.hour
                )

                # Find available uncertainty columns
                lower_column = find_column(
                    model_data,
                    ["q025", "lower", "quantile_0.025"],
                )

                upper_column = find_column(
                    model_data,
                    ["q975", "upper", "quantile_0.975"],
                )

                model_data["lower"] = (
                    pd.to_numeric(
                        model_data[lower_column],
                        errors="coerce",
                    )
                    if lower_column
                    else np.nan
                )

                model_data["upper"] = (
                    pd.to_numeric(
                        model_data[upper_column],
                        errors="coerce",
                    )
                    if upper_column
                    else np.nan
                )

                # Demand cannot be negative
                for column in [
                    "estimated_demand",
                    "lower",
                    "upper",
                ]:
                    model_data[column] = (
                        model_data[column].clip(lower=0)
                    )

                # Keep the latest estimate for duplicate hours
                model_data = model_data.sort_values("datetime")

                if model_data["hour"].duplicated().any():
                    st.warning(
                        "Multiple estimates found for some hours. "
                        "Showing the latest record for each hour."
                    )

                    model_data = model_data.drop_duplicates(
                        subset=["hour"],
                        keep="last",
                    )

                # Verify model hours against original stock status
                if has_raw_data:
                    stockout_hours = set(
                        hours.loc[
                            hours["stock_status"] == 1,
                            "hour",
                        ]
                    )

                    mismatched = ~model_data["hour"].isin(
                        stockout_hours
                    )

                    if mismatched.any():
                        st.warning(
                            "Some model estimates do not match "
                            "the original stockout hours. "
                            "Those estimates are excluded."
                        )

                        model_data = model_data[
                            ~mismatched
                        ].copy()

                hourly = model_data[
                    [
                        "hour",
                        "estimated_demand",
                        "lower",
                        "upper",
                    ]
                ].sort_values("hour")

    # Check whether either source has data
    has_estimates = not hourly.empty

    if not has_raw_data and not has_estimates:
        st.info("No hourly demand data available for this day.")
        return

    if not has_raw_data:
        st.info(
            "Recorded hourly sales are unavailable for this day. "
            "Showing available model estimates only."
        )

    # Calculate summary metrics
    recorded_hours = hours["actual_sales"].notna().sum()

    total_recorded = hours["actual_sales"].sum()
    total_estimated = hourly["estimated_demand"].sum()
    hours_estimated = len(hourly)

    # Display summary
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Recorded Sales",
            (
                f"{total_recorded:.2f}"
                if recorded_hours
                else "—"
            ),
            help="Total recorded sales during in-stock hours.",
        )

    with col2:
        st.metric(
            "Estimated Stockout Demand",
            f"{total_estimated:.2f}" if has_estimates else "—",
            help="Total model-estimated demand for stockout hours.",
        )

    with col3:
        st.metric(
            "Hours Estimated",
            f"{hours_estimated}/24",
            help="Stockout hours with valid model estimates.",
        )

    # Check available uncertainty bounds
    valid_bounds = (
        hourly["lower"].notna()
        & hourly["upper"].notna()
        & (hourly["lower"] <= hourly["estimated_demand"])
        & (hourly["estimated_demand"] <= hourly["upper"])
    )

    has_uncertainty = valid_bounds.any()

    # Preserve uncertainty checkbox
    show_uncertainty = st.checkbox(
        "Show uncertainty range",
        value=True,
        disabled=not has_uncertainty,
        key="hourly_show_uncertainty",
    )

    # Create chart
    fig = go.Figure()

    # Blue bars for actual in-stock sales
    if has_raw_data:
        recorded = hours[
            hours["actual_sales"].notna()
        ].copy()

        fig.add_trace(
            go.Bar(
                x=recorded["hour"],
                y=recorded["actual_sales"],
                name="Recorded Sales",
                marker={
                    "color": "#4F82D9",
                    "line": {"width": 0},
                },
                width=0.65,
                hovertemplate=(
                    "%{x}:00"
                    "<br>Recorded: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    # Purple bars for estimated stockout demand
    if has_estimates:
        fig.add_trace(
            go.Bar(
                x=hourly["hour"],
                y=hourly["estimated_demand"],
                name="Estimated Demand",
                marker={
                    "color": "#8B5CF6",
                    "line": {"width": 0},
                },
                width=0.65,
                hovertemplate=(
                    "%{x}:00"
                    "<br>Estimated: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    # Add uncertainty error bars
    if show_uncertainty and has_uncertainty:
        bounds = hourly[valid_bounds].copy()

        upper_error = (
            bounds["upper"] - bounds["estimated_demand"]
        ).to_numpy()

        lower_error = (
            bounds["estimated_demand"] - bounds["lower"]
        ).to_numpy()

        fig.add_trace(
            go.Scatter(
                x=bounds["hour"],
                y=bounds["estimated_demand"],
                mode="markers",
                name="Uncertainty Range",
                marker={
                    "size": 5,
                    "color": "#6D28D9",
                },
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": upper_error,
                    "arrayminus": lower_error,
                    "visible": True,
                    "color": "#6D28D9",
                    "thickness": 1.7,
                    "width": 5,
                },
                customdata=np.column_stack(
                    [
                        bounds["lower"].to_numpy(),
                        bounds["upper"].to_numpy(),
                    ]
                ),
                hovertemplate=(
                    "%{x}:00"
                    "<br>Estimated: %{y:.3f}"
                    "<br>Lower: %{customdata[0]:.3f}"
                    "<br>Upper: %{customdata[1]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    # Preserve existing chart styling
    fig.update_layout(
        height=450,
        template="plotly_white",
        hovermode="closest",
        barmode="overlay",
        bargap=0.3,
        xaxis={
            "title": "Hour of Day",
            "tickmode": "array",
            "tickvals": list(range(24)),
            "ticktext": [
                f"{hour:02d}:00"
                for hour in range(24)
            ],
            "range": [-0.7, 23.7],
            "tickangle": -45,
            "showgrid": False,
            "fixedrange": False,
        },
        yaxis={
            "title": "Demand (scaled units)",
            "rangemode": "tozero",
            "gridcolor": "#EEF0F4",
            "zeroline": True,
            "zerolinecolor": "#DDE2E9",
        },
        legend={
            "orientation": "h",
            "y": 1.13,
            "x": 0,
        },
        margin={
            "l": 20,
            "r": 20,
            "t": 45,
            "b": 25,
        },
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="hourly_demand_chart",
    )

    # Explain the chart briefly
    if has_raw_data and has_estimates:
        st.caption(
            "Blue = recorded sales. "
            "Purple = estimated stockout demand. "
            "Error bars = model uncertainty."
        )
    elif has_raw_data:
        st.caption(
            "Blue = recorded sales during in-stock hours. "
            "Stockout estimates are unavailable."
        )
    else:
        st.caption(
            "Purple = estimated stockout demand. "
            "Error bars = model uncertainty."
        )

    if show_uncertainty and has_uncertainty:
        st.caption(
            "Uncertainty ranges are model quantiles, "
            "not conformal-calibrated intervals."
        )
