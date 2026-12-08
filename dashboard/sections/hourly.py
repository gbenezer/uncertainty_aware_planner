"""Planner-friendly hourly demand chart."""

from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from datasets import load_dataset
import pyarrow.compute as pc
from config import DLINEAR_PATH, PROJECT_ROOT

# HuggingFace parameters
HF_DATASET = "Dingdong-Inc/FreshRetailNet-50K"
HF_COLUMNS = ["store_id", "product_id", "dt", "hours_sale", "hours_stock_status"]
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "data" / "hf_cache"


# Open the cached dataset once per server process
@st.cache_resource(show_spinner="Opening hourly dataset...")
def _hf_tables():
    dataset = load_dataset(HF_DATASET, cache_dir=str(DEFAULT_HF_CACHE_DIR))
    return [dataset[split].data.table.select(HF_COLUMNS) for split in ("train", "eval")]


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
def load_recorded_sales(selected_day, store_id, product_id):
    day = str(selected_day)
    condition = (
        (pc.field("store_id") == int(store_id))
        & (pc.field("product_id") == int(product_id))
        & (pc.field("dt") == day)
    )
    parts = [table.filter(condition).to_pandas() for table in _hf_tables()]
    return pd.concat(parts, ignore_index=True)


# Match store and product IDs
def matching_ids(values, selected_id):
    values = values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)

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
        )
        .dt.date.dropna()
        .unique()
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

    try:
        raw = load_recorded_sales(selected_day, store_id, product_id)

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
                    st.warning("Unexpected hourly stock-status values.")
            else:
                st.warning("Original hourly arrays do not contain 24 values.")

    except Exception as error:
        st.warning(f"Unable to load recorded hourly sales: {error}")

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
            st.warning(f"Unable to load hourly estimates: {error}")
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
                st.error("Missing hourly columns: " + ", ".join(sorted(missing)))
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
                model_data["hour"] = model_data["datetime"].dt.hour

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
                    model_data[column] = model_data[column].clip(lower=0)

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

                    mismatched = ~model_data["hour"].isin(stockout_hours)

                    if mismatched.any():
                        st.warning(
                            "Some model estimates do not match "
                            "the original stockout hours. "
                            "Those estimates are excluded."
                        )

                        model_data = model_data[~mismatched].copy()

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
            (f"{total_recorded:.2f}" if recorded_hours else "—"),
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

    # Align every series to the 24 hours so stockout / in-stock hours
    # appear as gaps instead of lines bridging across missing hours
    estimates = hourly.copy()
    estimates["hour"] = estimates["hour"].astype(int)
    plot = hours[["hour", "actual_sales"]].merge(
        estimates[["hour", "estimated_demand", "lower", "upper"]],
        on="hour",
        how="left",
    )
    for column in ("actual_sales", "estimated_demand", "lower", "upper"):
        plot[column] = pd.to_numeric(plot[column], errors="coerce")

    # Create chart
    fig = go.Figure()

    # Shaded model interval around the estimated stockout demand.
    # Each run of consecutive stockout hours gets its own band, so the
    # shading never spans in-stock hours that have recorded sales.
    if has_estimates and show_uncertainty and has_uncertainty:
        interval = plot.dropna(subset=["lower", "upper"])
        interval = interval[interval["lower"] <= interval["upper"]]
        run_id = (interval["hour"].diff() != 1).cumsum()

        first_run = True
        for _, run in interval.groupby(run_id):
            x = run["hour"].tolist()
            upper = run["upper"].tolist()
            lower = run["lower"].tolist()

            # A single isolated hour is drawn as a short band around it
            if len(x) == 1:
                x = [x[0] - 0.25, x[0] + 0.25]
                upper = upper * 2
                lower = lower * 2

            # Upper edge of the interval (invisible line)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=upper,
                    mode="lines",
                    line={"width": 0},
                    legendgroup="interval",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

            # Fill the region between lower and upper model quantiles
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=lower,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(139, 92, 246, 0.16)",
                    name="95% Model Interval",
                    legendgroup="interval",
                    showlegend=first_run,
                    hoverinfo="skip",
                )
            )
            first_run = False

    # Recorded sales during in-stock hours
    if has_raw_data:
        fig.add_trace(
            go.Scatter(
                x=plot["hour"],
                y=plot["actual_sales"],
                mode="lines+markers",
                name="Recorded Sales",
                line={"color": "#4169D6", "width": 3},
                marker={"color": "#4169D6", "size": 7},
                connectgaps=False,
                hovertemplate=("%{x}:00<br>Recorded: %{y:.3f}<extra></extra>"),
            )
        )

    # Estimated stockout demand with lower and upper values on hover
    if has_estimates:
        fig.add_trace(
            go.Scatter(
                x=plot["hour"],
                y=plot["estimated_demand"],
                mode="lines+markers",
                name="Estimated Demand",
                line={"color": "#8B5CF6", "width": 3},
                marker={"color": "#8B5CF6", "size": 7},
                connectgaps=False,
                customdata=plot[["lower", "upper"]].to_numpy(),
                hovertemplate=(
                    "%{x}:00"
                    "<br>Estimated: %{y:.3f}"
                    "<br>Lower bound: %{customdata[0]:.3f}"
                    "<br>Upper bound: %{customdata[1]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    # Preserve existing chart styling
    fig.update_layout(
        height=440,
        template="plotly_white",
        hovermode="closest",
        xaxis={
            "title": "Hour of Day",
            "tickmode": "array",
            "tickvals": list(range(24)),
            "ticktext": [f"{hour:02d}:00" for hour in range(24)],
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
            "Blue line = recorded sales. "
            "Purple line = estimated stockout demand. "
            "Shaded area = nominal 95% model interval."
        )
    elif has_raw_data:
        st.caption(
            "Blue line = recorded sales during in-stock hours. "
            "Stockout estimates are unavailable."
        )
    else:
        st.caption(
            "Purple line = estimated stockout demand. "
            "Shaded area = nominal 95% model interval."
        )

    if show_uncertainty and has_uncertainty:
        st.caption(
            "Shaded area shows raw model quantiles, not conformal-calibrated intervals."
        )
