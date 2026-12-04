import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import RECOVERED_PATH
from models import get_model_output
from overrides import load_overrides


# Handle chart selection
def on_demand_selection():
    chart_state = st.session_state.get("demand_chart")

    if chart_state is None:
        return

    points = chart_state["selection"]["points"]

    if not points:
        return

    point = points[0]

    selected_date = pd.to_datetime(
        point.get("x"),
        errors="coerce",
    )

    if pd.isna(selected_date):
        return

    st.session_state["selected_demand_date"] = selected_date.date().isoformat()

    st.session_state["selected_demand_value"] = float(point["y"])

    st.session_state["demand_popup"] = True


# Navigate to correction page
def go_to_correction():
    selected_date = st.session_state.get("selected_demand_date")

    if selected_date is None:
        return

    st.session_state["correction_target_date"] = selected_date

    st.session_state["demand_popup"] = False
    st.session_state["dashboard_tabs"] = "Data Overrides"


# Load saved manual corrections
def get_saved_corrections(store_id, product_id):
    empty = pd.DataFrame(columns=["date", "new_value"])

    overrides = load_overrides()

    if overrides.empty:
        return empty

    # Match selected store and product
    corrections = overrides[
        (overrides["store_id"].astype(str) == str(store_id))
        & (overrides["product_id"].astype(str) == str(product_id))
    ].copy()

    if corrections.empty:
        return empty

    # Prepare correction values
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

    # Find most recent correction for each date
    corrections = corrections.dropna(subset=["date"])

    corrections = corrections.sort_values(
        "timestamp",
        kind="stable",
        na_position="first",
    )

    corrections = corrections.drop_duplicates(
        subset=["date"],
        keep="last",
    )

    # Include only confirmed corrections
    confirmed = (
        corrections["corrected"].astype(str).str.lower().isin(["true", "1", "yes"])
    )

    corrections = corrections[confirmed & corrections["new_value"].notna()]

    return corrections[["date", "new_value"]].copy()


# Demand chart page
def render_demand(filtered, store_id, product_id):
    st.subheader("Daily Product Demand")

    st.caption(
        "Compare original recorded demand, AI-imputed demand, and planner corrections."
    )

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

    chart_data = chart_data.dropna(subset=["date"])

    chart_data = chart_data.sort_values("date")

    if chart_data.empty:
        st.warning("No recorded demand is available.")
        return

    # Load manual corrections
    try:
        corrections = get_saved_corrections(
            store_id,
            product_id,
        )

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError,
    ) as error:
        st.warning(f"Could not load saved corrections: {error}")

        corrections = pd.DataFrame(columns=["date", "new_value"])

    # Merge manual corrections
    chart_data = chart_data.merge(
        corrections.rename(
            columns={
                "new_value": "saved_correction",
            }
        ),
        on="date",
        how="left",
        validate="many_to_one",
    )

    chart_data["is_corrected"] = chart_data["saved_correction"].notna()

    # Apply corrections to recorded demand
    chart_data["Manually Corrected Demand"] = chart_data["Recorded Demand"].where(
        ~chart_data["is_corrected"],
        chart_data["saved_correction"],
    )

    corrected_rows = chart_data[chart_data["is_corrected"]].copy()

    corrected_count = corrected_rows["date"].nunique()

    # Load AI-imputed demand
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

        recovered = recovered.dropna(subset=["date", "recovered_demand"])

        recovered = recovered.drop_duplicates(
            subset=["date"],
            keep="last",
        )

        # Merge model output
        chart_data = chart_data.merge(
            recovered[["date", "recovered_demand"]].rename(
                columns={"recovered_demand": "Imputed Demand"}
            ),
            on="date",
            how="left",
            validate="many_to_one",
        )

        imputed_available = chart_data["Imputed Demand"].notna().any()

        if not imputed_available:
            recovered_error = (
                "No model-imputed demand matches the selected historical dates."
            )

    # Chart controls
    col1, col2 = st.columns(2)

    with col1:
        chart_view = st.radio(
            "Chart View",
            ["Bars + Lines", "Lines Only"],
            horizontal=True,
            index=0,
            key="demand_chart_view",
        )

    with col2:
        show_corrections = st.checkbox(
            "Show manual corrections",
            value=True,
            key="show_demand_corrections",
        )

    # Selected demand details
    left, right = st.columns([4, 1])

    with (
        right,
        st.popover(
            "Selected Demand",
            key="demand_popup",
            on_change="rerun",
            use_container_width=True,
        ),
    ):
        selected_date = st.session_state.get("selected_demand_date")

        if selected_date is None:
            st.caption("Select a bar or chart point to review demand.")

        else:
            formatted_date = pd.to_datetime(selected_date).strftime("%B %d, %Y")

            st.markdown("#### Selected Demand")
            st.write(formatted_date)

            selected_row = chart_data[
                chart_data["date"] == pd.to_datetime(selected_date)
            ]

            if not selected_row.empty:
                recorded_value = selected_row["Recorded Demand"].iloc[0]

                st.metric(
                    "Recorded Demand",
                    f"{recorded_value:.2f}",
                )

                if show_corrections and selected_row["is_corrected"].iloc[0]:
                    corrected_value = selected_row["Manually Corrected Demand"].iloc[0]

                    st.metric(
                        "Corrected Demand",
                        f"{corrected_value:.2f}",
                    )

            st.button(
                "Correct Demand",
                type="primary",
                use_container_width=True,
                on_click=go_to_correction,
            )

    # Create chart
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
                hovertemplate=(
                    "<b>%{x|%B %d, %Y}</b><br>Recorded: %{y:.2f}<extra></extra>"
                ),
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
            marker={
                "size": 6,
                "color": "#2563EB",
            },
            hovertemplate=(
                "<b>%{x|%B %d, %Y}</b><br>Recorded: %{y:.2f}<extra></extra>"
            ),
        )
    )

    # AI-imputed demand line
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
                marker={
                    "size": 6,
                    "color": "#16A34A",
                },
                hovertemplate=(
                    "<b>%{x|%B %d, %Y}</b><br>Imputed: %{y:.2f}<extra></extra>"
                ),
            )
        )

    # Manually corrected demand line
    if show_corrections and corrected_count > 0:
        fig.add_trace(
            go.Scatter(
                x=chart_data["date"],
                y=chart_data["Manually Corrected Demand"],
                mode="lines",
                name="Manually Corrected Demand",
                line={
                    "color": "#9333EA",
                    "width": 3,
                },
                hovertemplate=(
                    "<b>%{x|%B %d, %Y}</b>"
                    "<br>Demand after edits: %{y:.2f}"
                    "<extra></extra>"
                ),
            )
        )

        # Highlight edited dates
        fig.add_trace(
            go.Scatter(
                x=corrected_rows["date"],
                y=corrected_rows["Manually Corrected Demand"],
                mode="markers",
                name="Corrected Dates",
                marker={
                    "color": "#9333EA",
                    "size": 13,
                    "symbol": "diamond",
                    "line": {
                        "color": "white",
                        "width": 1.5,
                    },
                },
                customdata=corrected_rows[["Recorded Demand"]].to_numpy(),
                hovertemplate=(
                    "<b>%{x|%B %d, %Y}</b>"
                    "<br>Original: %{customdata[0]:.2f}"
                    "<br>Corrected: %{y:.2f}"
                    "<extra></extra>"
                ),
            )
        )

    # Chart appearance
    fig.update_layout(
        height=470,
        barmode="overlay",
        bargap=0.25,
        hovermode="closest",
        clickmode="event+select",
        xaxis_title="Date",
        yaxis_title="Daily Demand (Scaled)",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={
            "l": 20,
            "r": 20,
            "t": 20,
            "b": 75,
        },
        legend={
            "orientation": "h",
            "y": -0.2,
            "x": 0,
        },
        font={
            "family": "Arial, sans-serif",
            "size": 12,
            "color": "#475569",
        },
    )

    fig.update_xaxes(
        tickformat="%b %d",
        showgrid=False,
    )

    fig.update_yaxes(
        rangemode="tozero",
        gridcolor="#E9EEF5",
        zeroline=False,
    )

    # Display chart
    st.plotly_chart(
        fig,
        use_container_width=True,
        key="demand_chart",
        on_select=on_demand_selection,
        selection_mode="points",
    )

    # Correction status
    if corrected_count > 0:
        st.success(
            f"{corrected_count} manually corrected "
            "date(s) found. Purple diamonds show "
            "where demand was edited."
        )

    else:
        st.caption(
            "No manual corrections have been saved "
            "for this product in the displayed period."
        )

    # Model availability
    if not imputed_available:
        st.info(f"AI-imputed demand is not available yet. {recovered_error or ''}")

    # Chart explanation
    st.caption(
        "Blue bars and line show recorded demand. "
        "Green shows AI-imputed demand when available. "
        "Purple shows demand after manual corrections. "
        "All values are in scaled units."
    )
