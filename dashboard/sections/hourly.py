import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import HOURLY_PATH


# Normalize store and product IDs
def normalize_ids(values):
    return values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)


# Load one day from the hourly Parquet file
@st.cache_data(
    show_spinner="Loading hourly demand...",
    max_entries=3,
)
def load_hourly_data(path, modified_time, selected_date):
    start = pd.Timestamp(selected_date)
    end = start + pd.Timedelta(days=1)

    # Read only records from the selected day
    data = pd.read_parquet(
        path,
        engine="pyarrow",
        columns=[
            "store_id",
            "product_id",
            "datetime",
            "actual_demand",
            "estimated_demand",
        ],
        filters=[
            ("datetime", ">=", start.to_pydatetime()),
            ("datetime", "<", end.to_pydatetime()),
        ],
    )

    # Prepare timestamps
    data["datetime"] = pd.to_datetime(
        data["datetime"],
        errors="coerce",
    )

    data = data.dropna(subset=["datetime"])

    # Normalize IDs
    data["store_key"] = normalize_ids(data["store_id"])

    data["product_key"] = normalize_ids(data["product_id"])

    # Prepare recorded demand
    data["actual_demand"] = pd.to_numeric(
        data["actual_demand"],
        errors="coerce",
    )

    return data


# Render hourly chart
def render_hourly(filtered, store_id, product_id):
    st.subheader("Hourly Product Demand")

    st.caption("View recorded hourly demand for one selected day, from 00:00 to 23:00.")

    # Available days from selected date window
    available_dates = sorted(
        pd.to_datetime(
            filtered["date"],
            errors="coerce",
        )
        .dropna()
        .dt.date.unique()
        .tolist()
    )

    if not available_dates:
        st.info("No dates are available.")
        return

    # Select one date
    date_key = f"hourly_day_{store_id}_{product_id}"

    current_date = st.session_state.get(date_key)

    if current_date not in available_dates:
        st.session_state[date_key] = available_dates[-1]

    selected_date = st.selectbox(
        "Select Day",
        options=available_dates,
        format_func=lambda date: date.strftime("%B %d, %Y"),
        key=date_key,
    )

    # Verify hourly file
    if not HOURLY_PATH.exists():
        st.error(f"Hourly file not found: {HOURLY_PATH}")
        return

    # Load selected date
    try:
        data = load_hourly_data(
            str(HOURLY_PATH),
            HOURLY_PATH.stat().st_mtime_ns,
            selected_date,
        )

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
    ) as error:
        st.error(f"Could not load hourly data: {error}")
        return

    # Check selected day's records
    if data.empty:
        st.info(f"No hourly records exist in the file for {selected_date:%B %d, %Y}.")
        return

    # Match selected store and product
    selected = data.loc[
        data["store_key"].eq(str(store_id)) & data["product_key"].eq(str(product_id))
    ].copy()

    # Explain missing product records
    if selected.empty:
        st.warning(
            f"No hourly records were found for "
            f"Store {store_id}, Product {product_id} "
            f"on {selected_date:%B %d, %Y}."
        )

        with st.expander("Hourly data diagnostics"):
            st.write(
                "Total rows for this day:",
                len(data),
            )

            store_rows = data.loc[data["store_key"].eq(str(store_id))]

            st.write(
                "Rows for the selected store:",
                len(store_rows),
            )

            st.write(
                "Selected product:",
                str(product_id),
            )

            if not store_rows.empty:
                st.write(
                    "Example product IDs available for this store:",
                    store_rows["product_key"].dropna().unique()[:20].tolist(),
                )

        return

    # Extract hour
    selected["hour"] = selected["datetime"].dt.hour

    # Aggregate recorded hourly demand
    hourly_totals = selected.groupby("hour")["actual_demand"].sum(min_count=1)

    # Create 24-hour display
    hourly = pd.DataFrame({"hour": range(24)})

    hourly["Recorded Demand"] = hourly["hour"].map(hourly_totals)

    hourly["hour_label"] = hourly["hour"].map(lambda hour: f"{hour:02d}:00")

    # Check valid values
    valid = hourly.dropna(subset=["Recorded Demand"])

    if valid.empty:
        st.info("Hourly records exist, but recorded demand values are missing.")
        return

    # Hourly metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Hours With Data",
            f"{len(valid)} / 24",
        )

    with col2:
        st.metric(
            "Total Recorded Demand",
            f"{valid['Recorded Demand'].sum():.2f}",
        )

    with col3:
        peak = valid.loc[valid["Recorded Demand"].idxmax()]

        st.metric(
            "Peak Recorded Hour",
            peak["hour_label"],
        )

    # Create chart
    fig = go.Figure()

    # Recorded demand bars
    fig.add_trace(
        go.Bar(
            x=hourly["hour"],
            y=hourly["Recorded Demand"],
            name="Recorded Demand (Bars)",
            marker_color="#93B9E8",
            opacity=0.65,
            hovertemplate=("Hour: %{x:02d}:00<br>Recorded: %{y:.2f}<extra></extra>"),
        )
    )

    # Recorded demand line
    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["Recorded Demand"],
            mode="lines+markers",
            name="Recorded Demand (Line)",
            connectgaps=False,
            line={
                "color": "#2563EB",
                "width": 2.5,
            },
            marker={
                "size": 7,
            },
            hovertemplate=("Hour: %{x:02d}:00<br>Recorded: %{y:.2f}<extra></extra>"),
        )
    )

    # Chart styling
    fig.update_layout(
        height=460,
        bargap=0.25,
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={
            "l": 20,
            "r": 15,
            "t": 15,
            "b": 90,
        },
        xaxis_title="Hour of Day",
        yaxis_title="Hourly Recorded Demand",
        legend={
            "orientation": "h",
            "y": -0.3,
            "x": 0,
        },
        font={
            "size": 12,
            "color": "#475569",
        },
    )

    # Show all 24 hours
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[f"{hour:02d}:00" for hour in range(24)],
        tickangle=-45,
        tickfont={"size": 10},
        range=[-0.6, 23.6],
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
        key="hourly_demand_chart",
    )

    st.caption("Missing hours are left blank rather than treated as zero demand.")

    st.info(
        "This chart displays recorded demand "
        "from the no-recovery hourly dataset. "
        "Daily manual corrections are not "
        "automatically applied to hourly data."
    )
