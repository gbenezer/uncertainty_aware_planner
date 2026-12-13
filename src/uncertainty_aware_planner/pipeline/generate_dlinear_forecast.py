"""Generate 7-day DLinear 3-quantile forecasts from a saved checkpoint.

Run from the repository root:
    uv run python -m uncertainty_aware_planner.pipeline.generate_dlinear_forecast

Optional:
    uv run python -m uncertainty_aware_planner.pipeline.generate_dlinear_forecast --store-id 0 --product-id 4

The default uses the 70 days ending on --end-date (2024-06-25, the last day
before the test week), so the forecast covers 2024-06-26 to 2024-07-02.
Forecasts are on the same scale as the training target.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import torch

from uncertainty_aware_planner.models.forecasting.dlinear_quantile import (
    DLinearQuantile,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = (
    ROOT / "data" / "processed" / "demand_daily" / "imp-dlinear-quantile-42.parquet"
)
DEFAULT_CHECKPOINT = (
    ROOT
    / "data"
    / "runs"
    / "forecasting"
    / "imp-dlinear-quantile-42"
    / "fc-dlinear-quantile-ma15-42"
    / "final"
    / "dlinear_quantile.pt"
)
DEFAULT_OUTPUT = ROOT / "results/dashboard/forecast_7day.csv"
REQUIRED_QUANTILES = (0.025, 0.5, 0.975)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--store-id", type=int)
    parser.add_argument("--product-id", type=int)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--target", default="demand_total")
    parser.add_argument(
        "--end-date",
        default="2024-06-25",
        help="Last historical date, YYYY-MM-DD (default: 2024-06-25, the day before the test week)",
    )
    parser.add_argument(
        "--series-output",
        type=Path,
        help="CSV listing the store/product series that were forecasted",
    )
    return parser.parse_args()


def load_checkpoint(path: Path) -> tuple[DLinearQuantile, int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    quantiles = tuple(float(q) for q in state["quantiles"])
    if quantiles != REQUIRED_QUANTILES:
        raise ValueError(
            f"Checkpoint quantiles {quantiles} are not the expected {REQUIRED_QUANTILES}"
        )
    encoder_days = int(state["encoder_days"])
    horizon_days = int(state["horizon_days"])
    if horizon_days != 7:
        raise ValueError(f"Checkpoint horizon is {horizon_days}, not 7")
    model = DLinearQuantile(
        encoder_days=encoder_days,
        horizon_days=horizon_days,
        quantiles=quantiles,
        moving_avg=int(state["moving_avg"]),
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, encoder_days, horizon_days


def date_literal(value: pd.Timestamp, arrow_type: pa.DataType) -> pa.Scalar:
    if pa.types.is_date(arrow_type):
        return pa.scalar(value.date(), type=arrow_type)
    if pa.types.is_timestamp(arrow_type):
        return pa.scalar(value.to_pydatetime(), type=arrow_type)
    raise TypeError(f"Unsupported Parquet date type: {arrow_type}")


def load_history(
    path: Path,
    target: str,
    encoder_days: int,
    end_date: str | None,
    store_id: int | None,
    product_id: int | None,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    if not path.is_file():
        raise FileNotFoundError(f"Daily dataset not found: {path}")
    dataset = ds.dataset(path, format="parquet")
    required = {"store_id", "product_id", "date", target}
    missing = required - set(dataset.schema.names)
    if missing:
        raise ValueError(f"Missing daily-data columns: {sorted(missing)}")

    date_type = dataset.schema.field("date").type
    if end_date:
        end = pd.Timestamp(end_date).normalize()
    else:
        # Only one date column is read to locate the latest available day.
        dates = dataset.to_table(columns=["date"]).column("date")
        if len(dates) == 0:
            raise ValueError("Daily dataset is empty")
        import pyarrow.compute as pc

        end = pd.Timestamp(pc.max(dates).as_py()).normalize()

    start = end - pd.Timedelta(days=encoder_days - 1)
    condition = (ds.field("date") >= date_literal(start, date_type)) & (
        ds.field("date") <= date_literal(end, date_type)
    )
    for col, value in (("store_id", store_id), ("product_id", product_id)):
        if value is not None:
            arrow_type = dataset.schema.field(col).type
            cast = str(value) if pa.types.is_string(arrow_type) else value
            condition = condition & (ds.field(col) == cast)

    frame = dataset.to_table(
        columns=["store_id", "product_id", "date", target],
        filter=condition,
    ).to_pandas()
    if frame.empty:
        raise ValueError("No rows match the selected historical dates/store/product")
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame[target] = pd.to_numeric(frame[target], errors="coerce")
    frame["store_id"] = pd.to_numeric(frame["store_id"], errors="raise").astype("int64")
    frame["product_id"] = pd.to_numeric(frame["product_id"], errors="raise").astype(
        "int64"
    )
    duplicate = frame.duplicated(["store_id", "product_id", "date"])
    if duplicate.any():
        raise ValueError(
            f"Found {int(duplicate.sum())} duplicate store/product/date rows; "
            "resolve these before forecasting"
        )
    return frame, start, end


def prepare_windows(
    frame: pd.DataFrame,
    target: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    encoder_days: int,
) -> tuple[np.ndarray, pd.DataFrame, int]:
    expected = pd.date_range(start, end, freq="D")
    # A separate row is required for every one of the 70 historical days.
    wide = frame.pivot(index=["store_id", "product_id"], columns="date", values=target)
    wide = wide.reindex(columns=expected)
    values = wide.to_numpy(dtype="float32")
    valid = np.isfinite(values).all(axis=1)
    skipped = int((~valid).sum())
    if not valid.any():
        raise ValueError(
            f"No store/product has a complete, finite {encoder_days}-day "
            f"history ({start.date()} to {end.date()}). "
            "Check the data coverage and target column."
        )
    histories = values[valid]
    keys = wide.index[valid].to_frame(index=False)
    return histories, keys, skipped


def generate(
    model: DLinearQuantile, histories: np.ndarray, batch_size: int
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    predictions = []
    with torch.inference_mode():
        for begin in range(0, len(histories), batch_size):
            batch = torch.from_numpy(histories[begin : begin + batch_size])
            predictions.append(model(batch).cpu().numpy())
    result = np.concatenate(predictions, axis=0)
    # Match the forecasting-table convention: nonnegative, monotone quantiles.
    result = np.maximum(result, 0.0)
    result = np.sort(result, axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Model returned non-finite predictions")
    return result


def main() -> None:
    args = arguments()
    model, encoder_days, horizon_days = load_checkpoint(args.checkpoint)
    frame, start, end = load_history(
        args.data,
        args.target,
        encoder_days,
        args.end_date,
        args.store_id,
        args.product_id,
    )
    histories, keys, skipped = prepare_windows(
        frame, args.target, start, end, encoder_days
    )
    q = generate(model, histories, args.batch_size)
    n_series = len(keys)
    forecast_dates = pd.date_range(
        end + timedelta(days=1), periods=horizon_days, freq="D"
    )
    output = pd.DataFrame(
        {
            "store_id": np.repeat(keys["store_id"].to_numpy(), horizon_days),
            "product_id": np.repeat(keys["product_id"].to_numpy(), horizon_days),
            "forecast_date": np.tile(forecast_dates, n_series),
            "forecast": q[:, :, 1].reshape(-1),
            "lower": q[:, :, 0].reshape(-1),
            "upper": q[:, :, 2].reshape(-1),
        }
    )
    if not (
        (output["lower"] <= output["forecast"])
        & (output["forecast"] <= output["upper"])
    ).all():
        raise AssertionError("Forecast quantiles are not ordered")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, date_format="%Y-%m-%d")
    print(f"Historical target: {args.target}")
    print(f"History: {start.date()} to {end.date()} ({encoder_days} days)")
    print(f"Forecast: {forecast_dates[0].date()} to {forecast_dates[-1].date()}")
    print(f"Series forecasted: {n_series:,} | incomplete series skipped: {skipped:,}")
    print(f"Rows written: {len(output):,}")
    print(f"Output: {args.output}")
    print(output.head(7).to_string(index=False))
    print("NOTE: Values are raw model quantiles; conformal calibration is not applied.")
    if args.series_output is not None:
        # Series with a complete, finite history window, i.e. those that got a forecast
        valid_series = sorted(
            zip(
                keys["store_id"].astype(int).tolist(),
                keys["product_id"].astype(int).tolist(),
            )
        )
        args.series_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(valid_series, columns=["store_id", "product_id"]).to_csv(
            args.series_output, index=False
        )
        print(f"Valid forecasted series: {len(valid_series):,} -> {args.series_output}")
        print(f"First series: {valid_series[:5]}")


if __name__ == "__main__":
    main()
