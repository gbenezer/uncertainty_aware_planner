import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import RECOVERED_PATH
from models import get_model_output
from overrides import load_overrides
from sections.hourly import render_hourly


# Handle selected chart point
def on_demand_selection():
    chart_state = st.session_state.get("demand_chart")

    if not chart_state:
        return

    points = chart_state.get("selection", {}).get("points", [])

    if not points:
        st.session_state.pop(
            "selected_demand_date",
            None,
        )
        return

    selected_date = pd.to_datetime(
        points[0].get("x"),
        errors="coerce",
    )

    if pd.notna(selected_date):
        st.session_state["selected_demand_date"] = selected_date.date().isoformat()


# Open correction form for selected date
def go_to_correction():
    date = st.session_state.get("selected_demand_date")

    if date:
        st.session_state["correction_target_date"] = date

        st.session_state["dashboard_tabs"] = "Data Correction"


# Load latest correction per date
def get_saved_corrections(store_id, product_id):
    empty = pd.DataFrame(columns=["date", "new_value"])

    overrides = load_overrides()

    if overrides.empty:
        return empty

    # Filter selected store and product
    corrections = overrides.loc[
        overrides["store_id"].astype(str).eq(str(store_id))
        & overrides["product_id"].astype(str).eq(str(product_id))
    ].copy()

    if corrections.empty:
        return empty

    corrections["date"] = pd.to_datetime(
        corrections["date"],
        errors="coerce",
    ).dt.normalize()

    corrections["new_value"] = pd.to_numeric(
        corrections["new_value"],
        errors="coerce",
    )

    corrections["timestamp"] = pd.to_datetime(
        corrections["timestamp"],
        errors="coerce",
        utc=True,
    )

    # Keep latest entry for each date
    corrections = corrections.dropna(subset=["date"])

    corrections = corrections.sort_values(
        "timestamp",
        kind="stable",
        na_position="first",
    ).drop_duplicates(
        "date",
        keep="last",
    )

    # Keep confirmed corrections
    confirmed = (
        corrections["corrected"].astype(str).str.lower().isin(["true", "1", "yes"])
    )

    return corrections.loc[
        confirmed & corrections["new_value"].notna(),
        ["date", "new_value"],
    ]


# Render daily demand chart
def render_daily(filtered, store_id, product_id):
    st.subheader("Daily Product Demand")

    st.caption("Recorded demand, model-imputed demand, and saved planner corrections.")

    # Prepare recorded demand
    chart_data = filtered[["date", "demand_observed"]].copy()

    chart_data["date"] = pd.to_datetime(
        chart_data["date"],
        errors="coerce",
    ).dt.normalize()

    chart_data["Recorded Demand"] = pd.to_numeric(
        chart_data["demand_observed"],
        errors="coerce",
    )

    chart_data = chart_data.dropna(subset=["date"]).sort_values("date")

    if chart_data.empty:
        st.info("No demand records are available for this period.")
        return

    # Load manual corrections
    try:
        corrections = get_saved_corrections(
            store_id,
            product_id,
        )

    except (
        OSError,
        KeyError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        st.warning(f"Could not load corrections: {error}")

        corrections = pd.DataFrame(columns=["date", "new_value"])

    # Merge corrections
    chart_data = chart_data.merge(
        corrections.rename(columns={"new_value": "saved_correction"}),
        on="date",
        how="left",
        validate="many_to_one",
    )

    chart_data["is_corrected"] = chart_data["saved_correction"].notna()

    chart_data["Corrected Demand"] = chart_data["saved_correction"].combine_first(
        chart_data["Recorded Demand"]
    )

    corrected_rows = chart_data.loc[chart_data["is_corrected"]]

    # Load model-imputed demand
    recovered, recovered_error = get_model_output(
        RECOVERED_PATH,
        [
            "store_id",
            "product_id",
            "date",
            "recovered_demand",
        ],
        store_id,
        product_id,
    )

    imputed_available = False

    if recovered is not None:
        recovered = recovered.copy()

        recovered["date"] = pd.to_datetime(
            recovered["date"],
            errors="coerce",
        ).dt.normalize()

        recovered["recovered_demand"] = pd.to_numeric(
            recovered["recovered_demand"],
            errors="coerce",
        )

        recovered = recovered.dropna(
            subset=[
                "date",
                "recovered_demand",
            ]
        )

        recovered = recovered.drop_duplicates(
            "date",
            keep="last",
        )

        chart_data = chart_data.merge(
            recovered[["date", "recovered_demand"]].rename(
                columns={"recovered_demand": "Imputed Demand"}
            ),
            on="date",
            how="left",
            validate="many_to_one",
        )

        imputed_available = chart_data["Imputed Demand"].notna().any()

    # Daily chart controls
    c1, c2 = st.columns(2)

    with c1:
        chart_view = st.radio(
            "Chart view",
            ["Bars + Lines", "Lines Only"],
            horizontal=True,
            key="demand_chart_view",
        )

    with c2:
        show_corrections = st.checkbox(
            "Show manual corrections",
            value=True,
            key="show_demand_corrections",
        )

    # Reset selection if context changes
    selection_context = (
        str(store_id),
        str(product_id),
        str(chart_data["date"].min()),
        str(chart_data["date"].max()),
    )

    if st.session_state.get("demand_selection_context") != selection_context:
        st.session_state["demand_selection_context"] = selection_context

        st.session_state.pop(
            "selected_demand_date",
            None,
        )

    # Create daily chart
    fig = go.Figure()

    # Recorded demand bars
    if chart_view == "Bars + Lines":
        fig.add_trace(
            go.Bar(
                x=chart_data["date"],
                y=chart_data["Recorded Demand"],
                name="Recorded Demand (Bars)",
                marker_color="#93B9E8",
                opacity=0.65,
                hovertemplate=("%{x|%b %d, %Y}<br>Recorded: %{y:.2f}<extra></extra>"),
            )
        )

    # Recorded demand line
    fig.add_trace(
        go.Scatter(
            x=chart_data["date"],
            y=chart_data["Recorded Demand"],
            mode="lines+markers",
            name="Recorded Demand (Line)",
            line={
                "color": "#2563EB",
                "width": 2.5,
            },
            marker={"size": 7},
            hovertemplate=("%{x|%b %d, %Y}<br>Recorded: %{y:.2f}<extra></extra>"),
        )
    )

    # Imputed demand line
    if imputed_available:
        fig.add_trace(
            go.Scatter(
                x=chart_data["date"],
                y=chart_data["Imputed Demand"],
                mode="lines+markers",
                name="Imputed Demand",
                line={
                    "color": "#16A34A",
                    "width": 2.5,
                },
                marker={"size": 6},
                hovertemplate=("%{x|%b %d, %Y}<br>Imputed: %{y:.2f}<extra></extra>"),
            )
        )

    # Manually corrected demand
    if show_corrections and not corrected_rows.empty:
        fig.add_trace(
            go.Scatter(
                x=chart_data["date"],
                y=chart_data["Corrected Demand"],
                mode="lines",
                name="Manually Corrected Demand",
                line={
                    "color": "#9333EA",
                    "width": 3,
                },
                hovertemplate=(
                    "%{x|%b %d, %Y}<br>After correction: %{y:.2f}<extra></extra>"
                ),
            )
        )

        # Highlight edited dates
        fig.add_trace(
            go.Scatter(
                x=corrected_rows["date"],
                y=corrected_rows["Corrected Demand"],
                mode="markers",
                name="Corrected Dates",
                marker={
                    "color": "#9333EA",
                    "size": 13,
                    "symbol": "diamond",
                },
                customdata=corrected_rows[["Recorded Demand"]].to_numpy(),
                hovertemplate=(
                    "%{x|%b %d, %Y}"
                    "<br>Original: %{customdata[0]:.2f}"
                    "<br>Corrected: %{y:.2f}"
                    "<extra></extra>"
                ),
            )
        )

    # Adaptive date labels
    days = pd.date_range(
        chart_data["date"].min(),
        chart_data["date"].max(),
        freq="D",
    )

    total_days = len(days)

    if total_days <= 31:
        interval = 1
    elif total_days <= 90:
        interval = 3
    elif total_days <= 180:
        interval = 7
    else:
        interval = 14

    display_days = days[::interval]

    # Chart layout
    fig.update_layout(
        height=500,
        hovermode="closest",
        clickmode="event+select",
        bargap=0.25,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={
            "l": 20,
            "r": 15,
            "t": 15,
            "b": 100,
        },
        yaxis_title="Daily Demand (Scaled)",
        legend={
            "orientation": "h",
            "y": -0.35,
            "x": 0,
        },
        font={
            "size": 12,
            "color": "#475569",
        },
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=display_days,
        ticktext=[day.strftime("%d %b") for day in display_days],
        tickangle=-45,
        tickfont={"size": 10},
        showgrid=False,
    )

    fig.update_yaxes(
        rangemode="tozero",
        gridcolor="#E9EEF5",
        zeroline=False,
    )

    # Display daily chart
    st.plotly_chart(
        fig,
        use_container_width=True,
        key="demand_chart",
        on_select=on_demand_selection,
        selection_mode="points",
    )

    # Display selected demand action
    selected_date = st.session_state.get("selected_demand_date")

    valid_dates = set(chart_data["date"].dt.date.astype(str))

    if selected_date in valid_dates:
        selected = chart_data.loc[
            chart_data["date"].dt.date.astype(str).eq(selected_date)
        ].iloc[0]

        details, action = st.columns(
            [3, 1],
            vertical_alignment="center",
        )

        with details:
            st.info(
                f"Selected: "
                f"{pd.Timestamp(selected_date):%b %d, %Y}"
                f" · Recorded demand: "
                f"{selected['Recorded Demand']:.2f}"
            )

        with action:
            st.button(
                "✏️ Edit Demand",
                type="primary",
                use_container_width=True,
                on_click=go_to_correction,
            )

    else:
        st.caption("Click a bar or point on the chart to reveal Edit Demand.")

    # Correction status
    if not corrected_rows.empty:
        st.caption(
            f"{corrected_rows['date'].nunique()} "
            "saved correction date(s). "
            "Purple diamonds indicate edited values."
        )

    # Model availability
    if not imputed_available:
        st.info(f"AI-imputed demand is not available yet. {recovered_error or ''}")


# Main demand page
def render_demand(filtered, store_id, product_id):
    # Daily or hourly selector
    demand_frequency = st.segmented_control(
        "Demand View",
        options=["Daily", "Hourly"],
        default="Daily",
        key="demand_frequency",
    )

    st.divider()

    if demand_frequency == "Hourly":
        render_hourly(
            filtered,
            store_id,
            product_id,
        )

    else:
        render_daily(
            filtered,
            store_id,
            product_id,
        )
