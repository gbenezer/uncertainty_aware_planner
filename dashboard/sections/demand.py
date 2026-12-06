
"""Planner-friendly daily demand chart and hourly stockout detail."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reconstruction import daily_reconstruction, saved_corrections
from sections.hourly import render_hourly


# Switch between daily and hourly demand.
def render_demand(filtered, store_id, product_id):
    view = st.segmented_control(
        "Demand View",
        ["Daily", "Hourly"],
        default="Daily",
        key="demand_frequency",
    )

    if view == "Hourly":
        render_hourly(filtered, store_id, product_id)
        return

    render_daily(filtered, store_id, product_id)


# Format missing values clearly.
def _display_value(value):
    return f"{value:.3f}" if pd.notna(value) else "Unavailable"


# Show daily demand and manual corrections.
def render_daily(filtered, store_id, product_id):
    st.subheader("Daily Demand Overview")

    if filtered.empty:
        st.info("No daily records for the selected product and dates.")
        return

    # Load reconstructed demand.
    daily, error = daily_reconstruction(
        filtered,
        store_id,
        product_id,
    )

    if error:
        st.warning(error)

    if daily is None or daily.empty:
        st.info("No daily demand data is available.")
        return

    daily = daily.copy()

    daily["date"] = pd.to_datetime(
        daily["date"],
        errors="coerce",
    ).dt.normalize()

    daily = (
        daily.dropna(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    if daily.empty:
        st.info("No valid daily dates are available.")
        return

    for column in (
        "demand_observed",
        "stockout_estimate",
        "reconstructed_demand",
    ):
        if column not in daily.columns:
            daily[column] = np.nan

        daily[column] = pd.to_numeric(
            daily[column],
            errors="coerce",
        ).astype("float64")

    # Load saved manual corrections.
    edits = saved_corrections(store_id, product_id)

    if edits is not None and not edits.empty:
        edits = edits[["date", "new_value"]].copy()

        edits["date"] = pd.to_datetime(
            edits["date"],
            errors="coerce",
        ).dt.normalize()

        edits["new_value"] = pd.to_numeric(
            edits["new_value"],
            errors="coerce",
        ).astype("float64")

        edits = (
            edits.dropna(subset=["date"])
            .drop_duplicates(subset=["date"], keep="last")
        )

        daily = daily.merge(
            edits,
            on="date",
            how="left",
        )
    else:
        daily["new_value"] = np.nan

    daily["planner_demand"] = daily["new_value"]

    daily["effective_demand"] = (
        daily["planner_demand"]
        .combine_first(daily["reconstructed_demand"])
        .combine_first(daily["demand_observed"])
    )

    # Check which estimates can be displayed.
    daily["has_reconstruction"] = (
        daily["reconstructed_demand"].notna()
    )

    daily["has_recovery"] = (
        daily["has_reconstruction"]
        & daily["demand_observed"].notna()
        & daily["stockout_estimate"].notna()
    )

    daily["can_stack_recovery"] = (
        daily["has_recovery"]
        & daily["stockout_estimate"].ge(0)
        & np.isclose(
            daily["demand_observed"]
            + daily["stockout_estimate"],
            daily["reconstructed_demand"],
            rtol=1e-4,
            atol=1e-6,
        )
    )

    # Summary metrics.
    n_days = daily["date"].nunique()

    reconstructed_days = daily.loc[
        daily["has_reconstruction"],
        "date",
    ].nunique()

    recorded_total = daily["demand_observed"].sum(
        min_count=1
    )

    valid_recovery = daily.loc[
        daily["can_stack_recovery"],
        "stockout_estimate",
    ]

    recovered_total = valid_recovery.sum(min_count=1)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Recorded Sales",
        (
            f"{recorded_total:.2f}"
            if pd.notna(recorded_total)
            else "N/A"
        ),
        help="Total recorded sales for the selected dates.",
    )

    col2.metric(
        "Stockout Estimate (Available Days)",
        (
            f"+{recovered_total:.2f}"
            if pd.notna(recovered_total)
            else "N/A"
        ),
        help="Additional estimated demand on days with valid recovery data.",
    )

    col3.metric(
        "Days with Reconstruction",
        f"{reconstructed_days} of {n_days}",
        help="Days with available reconstructed demand.",
    )

    # Warn only when recovery totals are inconsistent.
    if (
        daily["has_recovery"]
        & ~daily["can_stack_recovery"]
    ).any():
        st.warning(
            "Some recovered values do not match their "
            "reconstructed totals. Those additional-demand "
            "segments are hidden."
        )

    # Chart controls.
    style = st.segmented_control(
        "Chart Style",
        ["Bars + Lines", "Lines Only"],
        default="Bars + Lines",
        key="daily_style",
    )

    show_edits = st.checkbox(
        "Show manual demand corrections",
        value=True,
        key="daily_show_edits",
    )

    # Short editing hint.
    st.caption("✏️ Click a date on the chart to edit demand.")

    fig = go.Figure()

    # Recorded sales and estimated stockout demand.
    if style == "Bars + Lines":
        fig.add_trace(
            go.Bar(
                x=daily["date"],
                y=daily["demand_observed"],
                name="Recorded Sales",
                marker_color="rgba(92, 126, 224, 0.48)",
                hovertemplate=(
                    "Recorded sales: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )

        recovered = daily.loc[
            daily["can_stack_recovery"]
        ]

        if not recovered.empty:
            fig.add_trace(
                go.Bar(
                    x=recovered["date"],
                    y=recovered["stockout_estimate"],
                    base=recovered["demand_observed"],
                    name="Estimated Stockout Demand",
                    marker_color="rgba(73, 164, 129, 0.65)",
                    hovertemplate=(
                        "Estimated additional demand: %{y:.3f}"
                        "<extra></extra>"
                    ),
                )
            )

    else:
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["demand_observed"],
                mode="lines+markers",
                name="Recorded Sales",
                line={
                    "color": "#5C7EE0",
                    "width": 2.5,
                },
                marker={"size": 6},
                connectgaps=False,
                hovertemplate=(
                    "Recorded sales: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    # Reconstructed total demand.
    details = np.array(
        [
            [
                _display_value(row.demand_observed),
                _display_value(
                    row.stockout_estimate
                    if row.has_recovery
                    else np.nan
                ),
            ]
            for row in daily.itertuples()
        ],
        dtype=object,
    )

    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["reconstructed_demand"],
            mode="lines+markers",
            name="Reconstructed Total Demand",
            line={
                "color": "#168765",
                "width": 3,
            },
            marker={"size": 8},
            connectgaps=False,
            customdata=details,
            hovertemplate=(
                "Reconstructed total: %{y:.3f}"
                "<br>Recorded: %{customdata[0]}"
                "<br>Estimated stockout: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )

    # Saved manual demand corrections.
    if show_edits:
        changed = daily.loc[
            daily["planner_demand"].notna()
        ]

        if not changed.empty:
            fig.add_trace(
                go.Scatter(
                    x=changed["date"],
                    y=changed["planner_demand"],
                    mode="markers",
                    name="Manual Demand Correction",
                    marker={
                        "color": "#8B5CF6",
                        "size": 12,
                        "symbol": "diamond",
                        "line": {
                            "color": "white",
                            "width": 1.5,
                        },
                    },
                    hovertemplate=(
                        "Manual demand correction: %{y:.3f}"
                        "<extra></extra>"
                    ),
                )
            )

    # Adaptive date labels.
    dates = (
        daily["date"]
        .drop_duplicates()
        .sort_values()
    )

    if n_days <= 14:
        step = 1
    elif n_days <= 45:
        step = 3
    elif n_days <= 90:
        step = 7
    else:
        step = 14

    ticks = dates.iloc[::step].tolist()

    if dates.iloc[-1] not in ticks:
        ticks.append(dates.iloc[-1])

    # Chart appearance.
    fig.update_layout(
        height=460,
        template="plotly_white",
        hovermode="x unified",
        barmode="overlay",
        bargap=0.22,
        xaxis={
            "title": "Date",
            "tickmode": "array",
            "tickvals": ticks,
            "tickformat": "%b %d",
            "tickangle": -30 if n_days > 14 else 0,
            "range": [
                dates.iloc[0] - pd.Timedelta(hours=14),
                dates.iloc[-1] + pd.Timedelta(hours=14),
            ],
            "showgrid": False,
        },
        yaxis={
            "title": "Demand (scaled units)",
            "rangemode": "tozero",
            "gridcolor": "rgba(120, 130, 150, 0.12)",
            "zeroline": False,
        },
        legend={
            "orientation": "h",
            "y": 1.15,
            "x": 0,
        },
        margin={
            "l": 20,
            "r": 20,
            "t": 55,
            "b": 20,
        },
        plot_bgcolor="white",
        paper_bgcolor="rgba(0, 0, 0, 0)",
    )

    # Select a chart point to edit its date.
    event = st.plotly_chart(
        fig,
        use_container_width=True,
        key="planner_daily_chart",
        on_select="rerun",
        selection_mode="points",
    )

    selected_points = (
        event.selection.points
        if event is not None
        else []
    )

    if selected_points:
        selected_date = pd.to_datetime(
            selected_points[0].get("x"),
            errors="coerce",
        )

        if pd.notna(selected_date):
            # Show the edit action only after selection.
            if st.button(
                f"✏️ Edit Demand · {selected_date:%b %d, %Y}",
                key="edit_selected_demand_day",
                type="primary",
            ):
                st.session_state[
                    "correction_target_date"
                ] = selected_date.date()

                st.session_state[
                    "dashboard_tabs"
                ] = "Data Correction"

                st.rerun()
