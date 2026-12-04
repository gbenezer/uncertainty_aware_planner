import pandas as pd
import streamlit as st
from config import DATA_PATH


# Load processed demand data
@st.cache_data(show_spinner="Loading processed demand data...")
def load_data():
    data = pd.read_parquet(
        DATA_PATH,
        columns=[
            "store_id",
            "product_id",
            "date",
            "demand_observed",
            "demand_recovered",
            "demand_total",
            "stock_hour6_22_cnt",
            "discount",
            "holiday_flag",
            "activity_flag",
            "avg_temperature",
            "avg_humidity",
        ],
    )

    data["date"] = pd.to_datetime(data["date"])

    # Filter to the latest month of available data
    latest_date = data["date"].max()
    start_date = latest_date - pd.DateOffset(months=1)

    data = data[(data["date"] > start_date) & (data["date"] <= latest_date)].copy()

    return data
