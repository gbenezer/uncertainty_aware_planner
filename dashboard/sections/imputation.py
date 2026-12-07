"""Memory-aware readers for hourly baseline and DLinear Quantile predictions."""

from datetime import timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import streamlit as st
from config import BASELINE_HOURLY_PATH, DLINEAR_PATH


def _typed_id(value, arrow_type):
    """Match the selected Store/Product ID to the Parquet column type."""
    if pa.types.is_integer(arrow_type):
        return int(float(value))
    if pa.types.is_floating(arrow_type):
        return float(value)
    return str(value)


@st.cache_data(show_spinner=False, max_entries=12)
def _read_selected_hours(path, file_mtime, store_id, product_id, start_date, end_date):
    """Read only one store-product over the selected calendar dates."""
    dataset = ds.dataset(path, format="parquet")
    schema = dataset.schema
    if not {"store_id", "product_id", "datetime", "estimated_demand"}.issubset(
        schema.names
    ):
        raise ValueError(f"Missing required hourly columns in {path}")

    start = pd.Timestamp(start_date).to_pydatetime()
    end = (pd.Timestamp(end_date) + timedelta(days=1)).to_pydatetime()
    store = _typed_id(store_id, schema.field("store_id").type)
    product = _typed_id(product_id, schema.field("product_id").type)

    predicate = (
        (ds.field("store_id") == store)
        & (ds.field("product_id") == product)
        & (ds.field("datetime") >= start)
        & (ds.field("datetime") < end)
    )
    columns = ["datetime", "estimated_demand"]
    columns += [name for name in ("q025", "q975") if name in schema.names]
    frame = dataset.to_table(columns=columns, filter=predicate).to_pandas()
    if frame.empty:
        return frame
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    for name in columns[1:]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame.dropna(subset=["datetime"]).sort_values("datetime")


def _load(path, store_id, product_id, start_date, end_date):
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    return _read_selected_hours(
        str(path),
        path.stat().st_mtime_ns,
        str(store_id),
        str(product_id),
        str(start_date),
        str(end_date),
    )


def load_baseline_hourly(store_id, product_id, start_date, end_date):
    return _load(BASELINE_HOURLY_PATH, store_id, product_id, start_date, end_date)


def load_dlinear_hourly(store_id, product_id, start_date, end_date):
    return _load(DLINEAR_PATH, store_id, product_id, start_date, end_date)


def load_dlinear_daily(store_id, product_id, start_date, end_date):
    """Sum available hourly estimates; report whether each day has 24 distinct hours."""
    hours = load_dlinear_hourly(store_id, product_id, start_date, end_date)
    if hours.empty:
        return pd.DataFrame(columns=["date", "dlinear_estimated", "valid_hours"])
    hours = hours.copy()
    hours["date"] = hours["datetime"].dt.normalize()
    daily = hours.groupby("date", as_index=False).agg(
        dlinear_estimated=("estimated_demand", lambda s: s.sum(min_count=1)),
        valid_hours=("estimated_demand", "count"),
        distinct_hours=("datetime", "nunique"),
    )
    # Keep partial-day sums visible, but clearly flag their incomplete coverage.
    daily["complete_day"] = (daily["valid_hours"] == 24) & (
        daily["distinct_hours"] == 24
    )
    return daily[["date", "dlinear_estimated", "valid_hours", "complete_day"]]
