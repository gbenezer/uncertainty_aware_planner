import pandas as pd
import streamlit as st
from config import DATA_PATH


# Load complete daily demand dataset
@st.cache_data(show_spinner="Loading daily demand data...")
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

    # Prepare dates
    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    ).dt.normalize()

    data = data.dropna(subset=["date"])

    return data
