import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# Chart styling
def style_chart(fig, y_title, height=330):
    fig.update_layout(
        height=height,
        margin={"l": 15, "r": 20, "t": 15, "b": 20},
        xaxis_title=None,
        yaxis_title=y_title,
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={
            "family": "Arial, sans-serif",
            "size": 13,
            "color": "#475569",
        },
        showlegend=False,
    )

    fig.update_xaxes(
        tickformat="%b %d",
        dtick=7 * 24 * 60 * 60 * 1000,
        showgrid=False,
        showline=False,
    )

    fig.update_yaxes(
        gridcolor="#E9EEF5",
        zeroline=False,
    )

    return fig


# Numeric line chart
def render_line_chart(data, column, label, unit, color):
    chart_data = data[["date", column]].dropna().sort_values("date")

    if chart_data.empty:
        st.info(f"No {label.lower()} data is available.")
        return

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=chart_data["date"],
            y=chart_data[column],
            mode="lines+markers",
            name=label,
            line={
                "color": color,
                "width": 2.5,
            },
            marker={
                "size": 5,
            },
            hovertemplate=(
                f"<b>%{{x|%B %d, %Y}}</b><br>{label}: %{{y:.1f}}{unit}<extra></extra>"
            ),
        )
    )

    fig = style_chart(
        fig,
        y_title=f"{label} ({unit.strip()})",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# Covariates tab
def render_covariates(filtered):
    st.subheader("Factors Affecting Demand")

    st.caption(
        "Explore pricing, weather, and calendar information for the selected product."
    )

    # Prepare data
    data = filtered.copy()

    data["date"] = pd.to_datetime(data["date"]).dt.normalize()

    data = data.sort_values("date")

    # Discount history
    st.markdown("### Discount History")

    st.caption("Shows how the dataset's discount value changes over time.")

    data["discount_percent"] = (
        pd.to_numeric(
            data["discount"],
            errors="coerce",
        )
        * 100
    )

    render_line_chart(
        data=data,
        column="discount_percent",
        label="Discount Value",
        unit="%",
        color="#0D9488",
    )

    st.caption(
        "Values are displayed as percentages. "
        "The dataset's discount definition should be "
        "confirmed before interpreting them as "
        "percentage reductions in price."
    )

    st.divider()

    # Temperature history
    st.markdown("### Temperature History")

    st.caption("Daily average temperature for the selected store's location.")

    data["avg_temperature"] = pd.to_numeric(
        data["avg_temperature"],
        errors="coerce",
    )

    render_line_chart(
        data=data,
        column="avg_temperature",
        label="Temperature",
        unit="°C",
        color="#EA8A35",
    )

    st.caption(
        "Temperature is assumed to be in Celsius (°C). "
        "The dataset documentation has not confirmed "
        "the measurement unit."
    )

    st.divider()

    # Humidity history
    st.markdown("### Humidity History")

    st.caption(
        "Daily average relative humidity. "
        "Higher percentages indicate more moisture "
        "in the air."
    )

    data["humidity_percent"] = pd.to_numeric(
        data["avg_humidity"],
        errors="coerce",
    )

    # Convert fractional humidity if necessary
    humidity_values = data["humidity_percent"].dropna()

    if not humidity_values.empty and humidity_values.between(0, 1).all():
        data["humidity_percent"] *= 100

    render_line_chart(
        data=data,
        column="humidity_percent",
        label="Relative Humidity",
        unit="%",
        color="#6366F1",
    )

    st.divider()

    # Holiday and activity indicators
    st.markdown("### Holiday and Activity Indicators")

    st.caption(
        "Highlighted dates have a holiday or activity flag recorded in the dataset."
    )

    data["holiday_flag"] = pd.to_numeric(
        data["holiday_flag"],
        errors="coerce",
    )

    data["activity_flag"] = pd.to_numeric(
        data["activity_flag"],
        errors="coerce",
    )

    # Prepare event flags
    holiday_days = data[data["holiday_flag"] == 1].copy()

    activity_days = data[data["activity_flag"] == 1].copy()

    # Event summary
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Holiday-Flagged Days",
            f"{holiday_days['date'].nunique():,}",
        )

    with col2:
        st.metric(
            "Activity-Flagged Days",
            f"{activity_days['date'].nunique():,}",
        )

    # Event timeline
    fig = go.Figure()

    if not holiday_days.empty:
        fig.add_trace(
            go.Scatter(
                x=holiday_days["date"],
                y=["Holiday"] * len(holiday_days),
                mode="markers",
                name="Holiday",
                marker={
                    "color": "#F59E0B",
                    "size": 14,
                    "symbol": "square",
                },
                hovertemplate=(
                    "<b>%{x|%B %d, %Y}</b><br>Holiday flag: Yes<extra></extra>"
                ),
            )
        )

    if not activity_days.empty:
        fig.add_trace(
            go.Scatter(
                x=activity_days["date"],
                y=["Activity"] * len(activity_days),
                mode="markers",
                name="Activity",
                marker={
                    "color": "#2563EB",
                    "size": 14,
                    "symbol": "circle",
                },
                hovertemplate=(
                    "<b>%{x|%B %d, %Y}</b><br>Activity flag: Yes<extra></extra>"
                ),
            )
        )

    # Event timeline layout
    fig.update_layout(
        height=240,
        margin={
            "l": 15,
            "r": 20,
            "t": 15,
            "b": 20,
        },
        xaxis_title="Date",
        yaxis_title=None,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        font={
            "family": "Arial, sans-serif",
            "size": 13,
            "color": "#475569",
        },
    )

    fig.update_xaxes(
        tickformat="%b %d",
        dtick=7 * 24 * 60 * 60 * 1000,
        range=[
            data["date"].min(),
            data["date"].max(),
        ],
        gridcolor="#F1F5F9",
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=["Activity", "Holiday"],
        showgrid=True,
        gridcolor="#E9EEF5",
    )

    if holiday_days.empty and activity_days.empty:
        st.info("No holiday or activity flags were recorded during this period.")

    else:
        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.caption(
        "Squares represent holiday flags; circles "
        "represent activity flags. Only flagged dates "
        "are highlighted. An activity flag does not "
        "specify the type of activity."
    )
