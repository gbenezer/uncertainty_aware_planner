"""Load model-estimated stockout demand without treating it as observed sales."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import streamlit as st
from config import DLINEAR_PATH, OVERRIDES_PATH


def _ids_match(series, identifier):
    return series.astype("string").str.strip().str.replace(
        r"\.0+$", "", regex=True
    ) == str(identifier).strip().removesuffix(".0")


@st.cache_data(show_spinner=False, max_entries=12)
def load_dlinear(store_id, product_id, start_date, end_date):
    """Read only the requested dates and series from the DLinear parquet."""
    columns = [
        "datetime",
        "estimated_demand",
        "q025",
        "q975",
        "is_stockout",
        "store_id",
        "product_id",
    ]
    if not DLINEAR_PATH.exists():
        return pd.DataFrame(columns=columns), f"Missing model output: {DLINEAR_PATH}"
    try:
        dataset = ds.dataset(str(DLINEAR_PATH), format="parquet")
        available = set(dataset.schema.names)
        needed = {"datetime", "estimated_demand", "store_id", "product_id"}
        if not needed.issubset(available):
            return pd.DataFrame(
                columns=columns
            ), f"Model output lacks columns: {sorted(needed - available)}"
        dataset.schema.field("datetime").type
        start = pd.Timestamp(start_date).to_pydatetime()
        end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).to_pydatetime()
        # Arrow casts Python datetime to the parquet timestamp unit automatically.
        predicate = (pc.field("datetime") >= start) & (pc.field("datetime") < end)
        selected = [c for c in columns if c in available]
        frame = dataset.to_table(columns=selected, filter=predicate).to_pandas()
        frame = frame[
            _ids_match(frame["store_id"], store_id)
            & _ids_match(frame["product_id"], product_id)
        ].copy()
        frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
        for name in ("estimated_demand", "q025", "q975"):
            if name in frame:
                frame[name] = pd.to_numeric(frame[name], errors="coerce")
        if "is_stockout" in frame:
            # Only explicitly marked stockout hours contribute to recovered demand.
            frame = frame[frame["is_stockout"].fillna(False).astype(bool)].copy()
        else:
            return (
                pd.DataFrame(columns=columns),
                "Model output has no is_stockout flag; recovery cannot be safely calculated.",
            )
        frame = frame.dropna(subset=["datetime"]).sort_values("datetime")
        if frame.duplicated("datetime").any():
            return pd.DataFrame(
                columns=columns
            ), "Duplicate hourly model records found; reconstruction was skipped."
        return frame, None
    except Exception as exc:
        return pd.DataFrame(columns=columns), f"Unable to read model output: {exc}"


def daily_reconstruction(daily, store_id, product_id):
    """Return daily observed + available stockout recovery, with explicit coverage."""
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    frame["demand_observed"] = pd.to_numeric(frame["demand_observed"], errors="coerce")
    frame = frame.dropna(subset=["date"]).sort_values("date")
    if frame.empty:
        return frame, None
    model, error = load_dlinear(
        store_id, product_id, frame["date"].min().date(), frame["date"].max().date()
    )
    frame["stockout_estimate"] = np.nan
    frame["reconstructed_demand"] = np.nan
    frame["recovery_hours"] = 0
    if error:
        return frame, error
    if model.empty:
        return frame, "No DLinear stockout predictions exist for this selection."
    model["date"] = model["datetime"].dt.normalize()
    model["valid"] = model["estimated_demand"].notna()
    summary = model.groupby("date", as_index=False).agg(
        stockout_estimate=("estimated_demand", lambda s: s.sum(min_count=1)),
        recovery_hours=("valid", "sum"),
        missing_estimates=("valid", lambda s: (~s).sum()),
    )
    frame = frame.drop(columns=["stockout_estimate", "recovery_hours"]).merge(
        summary, on="date", how="left"
    )
    frame["recovery_hours"] = frame["recovery_hours"].fillna(0).astype(int)
    # Only mark days with complete available model rows as reconstructed.
    valid = (
        (frame["missing_estimates"].fillna(0) == 0)
        & frame["stockout_estimate"].notna()
        & frame["demand_observed"].notna()
    )
    frame.loc[valid, "reconstructed_demand"] = (
        frame.loc[valid, "demand_observed"] + frame.loc[valid, "stockout_estimate"]
    )
    return frame, None


def saved_corrections(store_id, product_id):
    if not OVERRIDES_PATH.exists():
        return pd.DataFrame(columns=["date", "new_value"])
    try:
        edits = pd.read_csv(OVERRIDES_PATH)
        required = {"store_id", "product_id", "date", "new_value"}
        if not required.issubset(edits):
            return pd.DataFrame(columns=["date", "new_value"])
        edits = edits[
            _ids_match(edits["store_id"], store_id)
            & _ids_match(edits["product_id"], product_id)
        ].copy()
        if "corrected" in edits:
            edits = edits[
                edits["corrected"]
                .astype("string")
                .str.lower()
                .isin(["true", "1", "yes"])
            ]
        edits["date"] = pd.to_datetime(edits["date"], errors="coerce").dt.normalize()
        edits["new_value"] = pd.to_numeric(edits["new_value"], errors="coerce")
        if "timestamp" in edits:
            edits["timestamp"] = pd.to_datetime(edits["timestamp"], errors="coerce")
            edits = edits.sort_values("timestamp")
        return edits.dropna(subset=["date", "new_value"]).drop_duplicates(
            "date", keep="last"
        )
    except (OSError, ValueError, KeyError):
        return pd.DataFrame(columns=["date", "new_value"])
