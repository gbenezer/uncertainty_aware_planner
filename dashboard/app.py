import textwrap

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
    page_title="DemandIQ | Demand Planning",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()


# Sidebar navigation
PAGES = {
    "Demand Chart": ("📊", "Demand intelligence"),
    "7-Day Forecast": ("📈", "Predictive outlook"),
    "Data Correction": ("✏️", "Planner corrections"),
    "Covariates": ("🌤️", "Demand drivers"),
}


# Initialize navigation
if st.session_state.get("dashboard_tabs") == "Data Overrides":
    st.session_state["dashboard_tabs"] = "Data Correction"

if st.session_state.get("dashboard_tabs") not in PAGES:
    st.session_state["dashboard_tabs"] = "Demand Chart"


# Change active page
def change_page(page):
    st.session_state["dashboard_tabs"] = page


# Sidebar
with st.sidebar:
    # Sidebar branding
    st.html(
        textwrap.dedent(
            """
            <div class="brand-lockup">
                <div class="brand-mark">◈</div>

                <div>
                    <div class="brand-name">
                        DemandIQ<span>.</span>
                    </div>

                    <div class="brand-caption">
                        RETAIL INTELLIGENCE
                    </div>
                </div>
            </div>
            """
        ).strip()
    )

    st.html('<div class="nav-heading">WORKSPACE</div>')

    # Navigation buttons
    for page, (symbol, _) in PAGES.items():
        is_selected = st.session_state["dashboard_tabs"] == page

        st.button(
            f"{symbol}   {page}",
            key=f"nav_{page}",
            type=("primary" if is_selected else "secondary"),
            use_container_width=True,
            on_click=change_page,
            args=(page,),
        )

    # Sidebar footer
    st.html(
        textwrap.dedent(
            """
            <div class="side-footer">
                <div class="side-footer-top">
                    DATA SOURCE
                </div>

                <div class="side-footer-title">
                    FreshRetailNet-50K
                </div>

                <div class="side-footer-sub">
                    Uncertainty-aware demand planning
                </div>
            </div>
            """
        ).strip()
    )


# Get selected page
selected_page = st.session_state["dashboard_tabs"]


# Main hero
st.html(
    textwrap.dedent(
        """
        <div class="hero">
            <div class="hero-orb orb-one"></div>
            <div class="hero-orb orb-two"></div>

            <div class="hero-content">
                <div class="hero-eyebrow">
                    ◈ &nbsp; DEMAND INTELLIGENCE PLATFORM
                </div>

                <h1>
                    Plan with confidence<span>.</span>
                </h1>

                <p>
                    Understand historical demand, explore
                    forecasts, and review planner corrections
                    — all in one place.
                </p>
            </div>

            <div class="hero-decor">↗</div>
        </div>
        """
    ).strip()
)


# Verify dataset
if not DATA_PATH.exists():
    st.error(f"Processed dataset not found: {DATA_PATH}")
    st.stop()


# Load complete historical dataset
df = load_data()

if df.empty:
    st.warning("The processed dataset is empty.")
    st.stop()


# Prepare dates
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
).dt.normalize()

df = df.dropna(subset=["date"])

if df.empty:
    st.warning("No valid dates were found in the dataset.")
    st.stop()


# Full historical date range
earliest_date = df["date"].min()
latest_date = df["date"].max()


# Store and product selection
with st.container(key="filter_panel"):
    st.html('<div class="panel-kicker">01 / YOUR DATA</div>')

    st.markdown("#### Explore a product")

    col_store, col_product, col_dates = st.columns(
        [1, 1, 1.6],
        gap="medium",
    )

    # Store selector
    with col_store:
        store_id = st.selectbox(
            "Store",
            sorted(df["store_id"].dropna().unique()),
            format_func=lambda value: f"Store {value}",
        )

    # Filter products by store
    store_df = df.loc[df["store_id"] == store_id].copy()

    # Product selector
    with col_product:
        product_id = st.selectbox(
            "Product",
            sorted(store_df["product_id"].dropna().unique()),
            format_func=lambda value: f"Product {value}",
        )

    # Filter selected product
    product_df = store_df.loc[store_df["product_id"] == product_id].copy()

    if product_df.empty:
        st.warning("No records found for this product.")
        st.stop()

    # Available date range for product
    first_available = product_df["date"].min()
    last_available = product_df["date"].max()

    # Default to latest 30 days
    default_start = max(
        first_available,
        last_available - pd.Timedelta(days=29),
    )

    # Select date window
    with col_dates:
        date_window = st.date_input(
            "Data Window",
            value=(
                default_start.date(),
                last_available.date(),
            ),
            min_value=first_available.date(),
            max_value=last_available.date(),
            format="MM/DD/YYYY",
            key=f"data_window_{store_id}_{product_id}",
        )


# Validate date selection
if not isinstance(date_window, (tuple, list)) or len(date_window) != 2:
    st.info("Select both a start date and an end date.")
    st.stop()


# Get selected dates
selected_start, selected_end = date_window

if selected_start > selected_end:
    st.warning("The start date must be before the end date.")
    st.stop()


# Filter data by selected dates
filtered = product_df.loc[
    product_df["date"].between(
        pd.Timestamp(selected_start),
        pd.Timestamp(selected_end),
    )
].copy()

filtered = filtered.sort_values("date")

if filtered.empty:
    st.warning(
        "No demand records are available for this product in the selected date range."
    )
    st.stop()


# Calculate summary metrics
total_days = filtered["date"].nunique()

recorded_demand = pd.to_numeric(
    filtered["demand_observed"],
    errors="coerce",
)

average_demand = recorded_demand.mean()

zero_demand_days = filtered.loc[
    recorded_demand.eq(0),
    "date",
].nunique()


# At a glance heading
st.html('<div class="section-kicker">AT A GLANCE</div>')


# Summary metric cards
metric_1, metric_2, metric_3 = st.columns(
    3,
    gap="medium",
)

with metric_1:
    st.metric(
        "DAYS ANALYZED",
        f"{total_days:,}",
        border=True,
    )

with metric_2:
    st.metric(
        "AVG. RECORDED DEMAND",
        (f"{average_demand:.2f}" if pd.notna(average_demand) else "—"),
        border=True,
    )

with metric_3:
    st.metric(
        "ZERO-DEMAND DAYS",
        f"{zero_demand_days:,}",
        border=True,
    )


# Demand units explanation
st.html(
    textwrap.dedent(
        """
        <div class="unit-note">
            <span class="unit-icon">ⓘ</span>

            <span>
                <strong>About demand values</strong>
                &nbsp;
                Demand is shown in scaled units
                for analysis, not as actual items sold.
            </span>
        </div>
        """
    ).strip()
)


# Active workspace header
page_icon, page_description = PAGES[selected_page]

st.html(
    textwrap.dedent(
        f"""
        <div class="workspace-header">
            <div>
                <div class="panel-kicker">
                    02 / ANALYSIS WORKSPACE
                </div>

                <div class="workspace-title">
                    {page_icon} &nbsp; {selected_page}
                </div>

                <div class="workspace-description">
                    {page_description}
                    · Store {store_id}
                    / Product {product_id}
                    · {selected_start:%b %d, %Y}
                    – {selected_end:%b %d, %Y}
                </div>
            </div>
        </div>
        """
    ).strip()
)


# Render selected page
with st.container(key="workspace_panel"):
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

    elif selected_page == "Data Correction":
        render_corrections(
            filtered,
            store_id,
            product_id,
        )

    elif selected_page == "Covariates":
        render_covariates(filtered)


# Dashboard footer
st.html(
    textwrap.dedent(
        """
        <div class="bottom-credit">
            DemandIQ · FreshRetailNet-50K · AI Capstone
        </div>
        """
    ).strip()
)
