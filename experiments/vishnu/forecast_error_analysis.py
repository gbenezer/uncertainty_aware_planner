"""Disaggregated error analysis of the deployed forecaster (final report, Section 8).

    uv run python experiments/vishnu/forecast_error_analysis.py

The deployed forecaster is fc-dlinear-quantile-ma15-42: DLinear 3-quantile, moving average 15, trained on the
demand reconstructed by imp-dlinear-quantile-42. Its committed test-week table is scored with the same
functions as pipeline.evaluate_forecasting (score_table, attach_slices, series_scale), so the "all" rows match
results/forecasting/imp-dlinear-quantile-42/project/summary.md. It then breaks the scores down by sales slice
crossed with:
  - forecast horizon (all forecasts share the origin 2024-06-25, so horizon h is weekday 06-25 + h);
  - weekday or weekend target day (in the test week the dataset's holiday_flag is exactly the weekend);
  - promotion day (activity_flag of the target day).

The interval columns cover the raw interval and the post-hoc conformal one: split CQR as in uq/conformal.py,
with qhat fitted on the scored calibration-week rows. "below" and "above" are the shares of actual sales
outside the interval on each side. MASE within a group is each series' mean absolute error on the group's days
divided by its training-window scale, averaged over series.

It also prints the per-series MASE distribution, the share of stockout days by slice, and the daily history
of the two products behind the largest misses (top_misforecasts.csv). Writes
results/forecasting/imp-dlinear-quantile-42/error_analysis.csv.
"""

from __future__ import annotations

import argparse
import math
from datetime import date

import numpy as np
import pandas as pd

from uncertainty_aware_planner.data.config import resolve
from uncertainty_aware_planner.evaluation.forecast_metrics import (
    attach_slices,
    build_slices,
    load_truth,
    score_table,
    series_scale,
)

TABLES = "data/processed/forecast/imp-dlinear-quantile-42/fc-dlinear-quantile-ma15-42"
TRUTH = "data/processed/demand_daily/imp-none-censored.parquet"
OUT = "results/forecasting/imp-dlinear-quantile-42/error_analysis.csv"
TRAIN_START, TRAIN_END = date(2024, 3, 28), date(2024, 6, 18)
KEYS = ["store_id", "product_id"]
ALPHA = 0.05
CASE_PRODUCTS = (267, 38)


def conformal_qhat(calib: pd.DataFrame) -> float:
    """Split CQR qhat (uq/conformal.py): the ceil((n + 1)(1 - alpha))-th smallest max(q025 - y, y - q975)."""
    score = np.maximum(calib["q025"] - calib["actual"], calib["actual"] - calib["q975"])
    k = math.ceil((len(score) + 1) * (1 - ALPHA))
    return float(np.sort(score.to_numpy())[k - 1])


def group_metrics(part: pd.DataFrame, scale: pd.Series) -> dict:
    error = part["forecast"] - part["actual"]
    total = part["actual"].abs().sum()
    per_series = part.assign(abs_error=error.abs()).groupby(KEYS)["abs_error"].mean()
    series_scale_ = scale.reindex(per_series.index).to_numpy()
    usable = series_scale_ > 0
    out = {
        "rows": len(part),
        "series": per_series.size,
        "mase": float(np.mean(per_series.to_numpy()[usable] / series_scale_[usable])),
        "wape_pct": 100 * error.abs().sum() / total,
        "wpe_pct": 100 * error.sum() / total,
    }
    for tag, lower, upper in (("", "q025", "q975"), ("_cal", "q025_cal", "q975_cal")):
        lo, hi, y = part[lower], part[upper], part["actual"]
        kept = (
            lo != hi
        )  # degenerate intervals are left out, as in evaluation/uncertainty_metrics.py
        out[f"picp{tag}_pct"] = 100 * ((y >= lo) & (y <= hi))[kept].mean()
        out[f"mpiw{tag}"] = float((hi - lo)[kept].mean())
        out[f"below{tag}_pct"] = 100 * (y < lo)[kept].mean()
        out[f"above{tag}_pct"] = 100 * (y > hi)[kept].mean()
    return out


def breakdown(scored: pd.DataFrame, scale: pd.Series) -> pd.DataFrame:
    rows = []
    for by in (None, "horizon", "weekend", "activity_flag"):
        for name in ("all", "low_sales", "high_sales"):
            base = scored if name == "all" else scored[scored["slice"] == name]
            groups = [("all", base)] if by is None else base.groupby(by, observed=True)
            for value, part in groups:
                rows.append(
                    {
                        "by": by or "overall",
                        "value": value,
                        "slice": name,
                        **group_metrics(part, scale),
                    }
                )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tables", default=TABLES, help="folder with final_calib/final_test.parquet"
    )
    parser.add_argument(
        "--truth", default=TRUTH, help="censored demand_daily (the raw-sales truth)"
    )
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args(argv)

    truth = load_truth(resolve(args.truth))
    slices = build_slices(truth)
    test = pd.read_parquet(resolve(args.tables) / "final_test.parquet")
    calib = pd.read_parquet(resolve(args.tables) / "final_calib.parquet")
    scored = attach_slices(score_table(test, truth), slices)
    qhat = conformal_qhat(score_table(calib, truth))
    scored["q025_cal"] = np.clip(scored["q025"] - qhat, 0, None)
    scored["q975_cal"] = np.clip(scored["q975"] + qhat, 0, None)
    scale = series_scale(truth, TRAIN_START, TRAIN_END)

    covariates = pd.read_parquet(
        resolve(args.truth),
        columns=KEYS
        + ["date", "holiday_flag", "activity_flag", "discount", "stock_hour6_22_cnt"],
    )
    covariates["date"] = pd.to_datetime(covariates["date"])
    scored["target_date"] = pd.to_datetime(scored["target_date"])
    scored = scored.merge(
        covariates.rename(columns={"date": "target_date"}),
        on=KEYS + ["target_date"],
        how="left",
    )
    scored["weekend"] = scored["target_date"].dt.dayofweek >= 5
    if not (scored["holiday_flag"].astype(bool) == scored["weekend"]).all():
        print(
            "note: holiday_flag differs from the weekend in this table; it is not reported separately"
        )

    table = breakdown(scored, scale)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"qhat {qhat:.4f} (calibration rows {len(score_table(calib, truth)):,})")
    print(table.round(3).to_string(index=False))

    per = scored.assign(abs_error=(scored["forecast"] - scored["actual"]).abs())
    per = per.groupby(KEYS).agg(
        abs_error=("abs_error", "mean"), slice=("slice", "first")
    )
    per["mase"] = per["abs_error"] / scale.reindex(per.index)
    per = per[np.isfinite(per["mase"])]
    print("\nper-series MASE: share above 1 and median")
    for name, part in [("all", per), *per.groupby("slice", observed=True)]:
        print(
            f"  {name}: {100 * (part['mase'] > 1).mean():.1f}% above 1, median {part['mase'].median():.3f}"
        )

    print("\nshare of rows, actual sales and absolute error by slice")
    err = (scored["forecast"] - scored["actual"]).abs()
    print(
        pd.DataFrame(
            {
                "rows_pct": scored["slice"].value_counts(normalize=True) * 100,
                "sales_pct": scored.groupby("slice", observed=True)["actual"].sum()
                / scored["actual"].sum()
                * 100,
                "abs_error_pct": err.groupby(scored["slice"], observed=True).sum()
                / err.sum()
                * 100,
                "mean_actual": scored.groupby("slice", observed=True)["actual"].mean(),
            }
        ).round(2)
    )

    windows = covariates.merge(slices[KEYS + ["slice"]], on=KEYS)
    train = windows[
        (windows["date"] >= pd.Timestamp(TRAIN_START))
        & (windows["date"] <= pd.Timestamp(TRAIN_END))
    ]
    test_days = windows[windows["date"] >= pd.Timestamp("2024-06-26")]
    print("\nshare of store-days with a stockout (06:00-22:00), by slice")
    print(
        pd.DataFrame(
            {
                "training_window_pct": train.groupby("slice")[
                    "stock_hour6_22_cnt"
                ].apply(lambda x: 100 * (x > 0).mean()),
                "test_week_pct": test_days.groupby("slice")["stock_hour6_22_cnt"].apply(
                    lambda x: 100 * (x > 0).mean()
                ),
            }
        ).round(1)
    )

    sales = truth.assign(date=pd.to_datetime(truth["date"]))
    for product in CASE_PRODUCTS:
        part = scored[scored["product_id"] == product]
        print(
            f"\nproduct {product}: {part['store_id'].nunique()} stores, slices {part['slice'].value_counts().to_dict()}"
        )
        print(
            part.groupby("target_date")
            .agg(
                rows=("actual", "size"),
                mean_forecast=("forecast", "mean"),
                mean_actual=("actual", "mean"),
                activity=("activity_flag", "mean"),
                discount=("discount", "mean"),
            )
            .round(3)
            .to_string()
        )
        history = covariates[
            (covariates["product_id"] == product) & (covariates["date"] >= "2024-06-05")
        ]
        history = history.groupby("date").agg(
            activity=("activity_flag", "mean"),
            discount=("discount", "mean"),
            stockout_share=("stock_hour6_22_cnt", lambda x: (x > 0).mean()),
        )
        history["mean_sales"] = (
            sales[(sales["product_id"] == product) & (sales["date"] >= "2024-06-05")]
            .groupby("date")["demand_total"]
            .mean()
        )
        print(history.round(3).to_string())
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
