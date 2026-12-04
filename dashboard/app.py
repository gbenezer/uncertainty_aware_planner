import pandas as pd
import streamlit as st
from config import DATA_PATH
from sections.corrections import render_corrections
from sections.covariates import render_covariates
from sections.demand import render_demand
from sections.forecast import render_forecast
from styles import apply_styles

from data import load_data

# Page setup
st.set_page_config(
    page_title="Uncertainty-Aware Demand Planning",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()


# Sidebar navigation
pages = [
    "Demand Chart",
    "7-Day Forecast",
    "Data Overrides",
    "Covariates",
]

if "dashboard_tabs" not in st.session_state:
    st.session_state["dashboard_tabs"] = "Demand Chart"


# Change active page
def change_page(page):
    st.session_state["dashboard_tabs"] = page


with st.sidebar:
    st.markdown("## ◈ UNCERTAINTY-AWARE DEMAND PLANNING")

    st.divider()

    st.markdown("##### WORKSPACE")

    # Navigation buttons
    for page in pages:
        is_selected = st.session_state["dashboard_tabs"] == page

        st.button(
            page,
            key=f"nav_{page}",
            use_container_width=True,
            type="primary" if is_selected else "secondary",
            on_click=change_page,
            args=(page,),
        )

    st.divider()

    # Sidebar footer
    st.caption("FreshRetailNet-50K")
    st.caption("AI Demand Planning Dashboard")


selected_page = st.session_state["dashboard_tabs"]


# Main header
st.markdown(
    '<div class="dashboard-eyebrow">RETAIL ANALYTICS</div>',
    unsafe_allow_html=True,
)

st.title("Demand Planning Overview")

st.markdown(
    '<div class="dashboard-subtitle">'
    "Monitor demand, review forecasts, and manage corrections."
    "</div>",
    unsafe_allow_html=True,
)


# Verify dataset
if not DATA_PATH.exists():
    st.error(f"Processed dataset not found: {DATA_PATH}")
    st.stop()


# Load dataset
df = load_data()

if df.empty:
    st.warning("The processed dataset is empty.")
    st.stop()


# Filter to latest 30 days
df["date"] = pd.to_datetime(df["date"]).dt.normalize()

latest_date = df["date"].max()
start_date = latest_date - pd.Timedelta(days=29)

df = df[(df["date"] >= start_date) & (df["date"] <= latest_date)].copy()

if df.empty:
    st.warning("No data available in the selected date range.")
    st.stop()


# Store and product selection
st.markdown("### Product Selection")

col1, col2 = st.columns(2)

with col1:
    store_id = st.selectbox(
        "Store",
        sorted(df["store_id"].dropna().unique()),
        format_func=lambda value: f"Store {value}",
    )

store_df = df[df["store_id"] == store_id]

with col2:
    product_id = st.selectbox(
        "Product",
        sorted(store_df["product_id"].dropna().unique()),
        format_func=lambda value: f"Product {value}",
    )


# Filter selected product
filtered = store_df[store_df["product_id"] == product_id].copy()

filtered = filtered.sort_values("date")

if filtered.empty:
    st.warning("No data available for this product.")
    st.stop()


# Product information
st.markdown(f"**Store {store_id} / Product {product_id}**")

st.caption(f"Showing {start_date:%b %d, %Y} to {latest_date:%b %d, %Y}")


# Summary metrics
total_days = filtered["date"].nunique()

average_demand = filtered["demand_total"].mean()

zero_demand_days = (filtered["demand_observed"] == 0).sum()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Days Analyzed",
        f"{total_days:,}",
    )

with col2:
    st.metric(
        "Average Daily Demand",
        f"{average_demand:.2f}",
    )

with col3:
    st.metric(
        "Zero-Demand Days",
        f"{zero_demand_days:,}",
    )


# Demand units explanation
st.markdown(
    """
    <div class="demand-unit-note">
        <strong>About demand values:</strong>
        Demand is shown in scaled units for analysis,
        not as the actual number of products sold.
    </div>
    """,
    unsafe_allow_html=True,
)


# Page navigation
st.divider()

if selected_page == "Demand Chart":
    render_demand(
        filtered,
        store_id,
        product_id,
    )

elif selected_page == "7-Day Forecast":
    render_forecast(
        store_id,
        product_id,
    )

elif selected_page == "Data Overrides":
    render_corrections(
        filtered,
        store_id,
        product_id,
    )

elif selected_page == "Covariates":
    render_covariates(filtered)
