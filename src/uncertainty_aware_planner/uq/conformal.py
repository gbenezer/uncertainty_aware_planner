"""Conformal calibration of the 95% intervals: conformalized quantile regression (CQR) fitted on the held-out
calibration week. Fills q025_cal, q975_cal and qhat95 (CONTRACTS.md 2.3 and 2.5).

    python -m uncertainty_aware_planner.uq.conformal \
        --calib data/processed/forecast/<run_id>/final_calib.parquet \
        --apply data/processed/forecast/<run_id>/final_test.parquet [--out-dir DIR]

    python -m uncertainty_aware_planner.uq.conformal \
        --calib data/processed/imputation/<run_id>/final_calib.parquet \
        --apply data/processed/imputed_hourly/<run_id>.parquet [--out-dir DIR]

Forecasting: qhat is fitted on the final_calib rows that evaluate_forecasting scores (forecast_metrics.score_table
against the censored demand_daily in the config: target days with a recorded demand and no stockout 06:00-22:00),
and applied to final_calib and final_test, which come from the same checkpoint (pipeline/forecast.py). The scored
test-week rows are the coverage check.
Imputation: the final model's only masked hours are in the calibration week (data README 3.3), so they are split
by store-product series. One part fits qhat, the other is the coverage check. qhat is applied to final_calib and
to the recovery table that the dashboard reads.

    score = max(q025 - y, y - q975)            negative inside the interval, positive outside
    qhat  = the ceil((n + 1)(1 - alpha))-th smallest score
    q025_cal, q975_cal = q025 - qhat, q975 + qhat, clipped at 0

Inputs are never modified. Outputs, never overwritten, go to <out-dir> (default <processed>/conformal/<run_id>, where
a forecasting run_id is <imputation_run_id>/<forecast_run_id>): a calibrated copy of every table under its input
file name, each with a manifest, and conformal.json.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty_aware_planner.data.config import load_config, load_yaml, resolve
from uncertainty_aware_planner.data.outputs import (
    file_sha256,
    write_manifest,
    write_parquet,
)
from uncertainty_aware_planner.evaluation.forecast_metrics import (
    load_truth,
    score_table,
)
from uncertainty_aware_planner.evaluation.uncertainty_metrics import (
    mean_prediction_interval_width,
    prediction_interval_coverage_fraction,
)
from uncertainty_aware_planner.utils.constants import SERIES_KEYS
from uncertainty_aware_planner.utils.util_functions import (
    _require_columns,
    get_git_state,
)

DEFAULT_CONFIG = "configs/conformal_prediction.yaml"
LOWER, UPPER = "q025", "q975"


def feature_of(table: pd.DataFrame) -> str:
    """'imputation' for an imputed_hourly table (CONTRACTS.md 2.3), 'forecasting' for a forecast table (2.5)."""
    if "impute_split" in table.columns:
        return "imputation"
    if "forecast_split" in table.columns:
        return "forecasting"
    raise ValueError("not an imputed_hourly or forecast table (CONTRACTS.md 2.3, 2.5)")


def run_id_of(table: pd.DataFrame) -> str:
    """The one model run a table comes from; qhat only applies to the model it was fitted on."""
    if feature_of(table) == "imputation":
        ids = (
            table["impute_model_id"].astype(str)
            + "-"
            + table["impute_seed"].astype(str)
        )
    else:
        _require_columns(table, ["imputation_run_id", "forecast_run_id"])
        ids = (
            table["imputation_run_id"].astype(str)
            + "/"
            + table["forecast_run_id"].astype(str)
        )
    found = ids.unique()
    if len(found) != 1:
        raise ValueError(
            f"a table must hold exactly one model run, found {list(found)}"
        )
    return str(found[0])


def _require_intervals(table: pd.DataFrame) -> None:
    _require_columns(table, [LOWER, UPPER, "actual_demand"])
    if table[[LOWER, UPPER]].isna().any().any():
        raise ValueError(
            "conformal calibration needs q025 and q975 on every row; "
            "the non-quantile baseline has no interval to calibrate"
        )


def scores(table: pd.DataFrame) -> np.ndarray:
    """CQR scores of the rows with a known actual: how far y falls outside [q025, q975]."""
    _require_intervals(table)
    rows = table[table["actual_demand"].notna()]
    y = rows["actual_demand"].to_numpy(dtype=float)
    return np.maximum(
        rows[LOWER].to_numpy(dtype=float) - y, y - rows[UPPER].to_numpy(dtype=float)
    )


def conformal_qhat(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score, which gives coverage >= 1 - alpha (Proposal 3.2)."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        raise ValueError(
            f"{n} calibration points are too few for alpha={alpha}: "
            f"the {k}-th smallest score does not exist"
        )
    return float(np.partition(np.asarray(scores, dtype=float), k - 1)[k - 1])


def apply_qhat(table: pd.DataFrame, qhat: float) -> pd.DataFrame:
    """A copy with q025_cal = q025 - qhat, q975_cal = q975 + qhat and qhat95 = qhat; every other column is kept.

    A negative qhat narrows the interval; where that makes the bounds cross, both become the interval's
    midpoint. Bounds are clipped at 0, as demand is never negative (CONTRACTS.md 2.3).
    """
    _require_intervals(table)
    lower = table[LOWER].to_numpy(dtype=float)
    upper = table[UPPER].to_numpy(dtype=float)
    lo, hi = lower - qhat, upper + qhat
    crossed = lo > hi
    mid = (lower + upper) / 2
    out = table.copy()
    out["q025_cal"] = np.clip(np.where(crossed, mid, lo), 0.0, None)
    out["q975_cal"] = np.clip(np.where(crossed, mid, hi), 0.0, None)
    out["qhat95"] = float(qhat)
    return out


def split_by_series(
    rows: pd.DataFrame, fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(calibration, check): each store-product series goes wholly to one part, `fraction` of series to check."""
    if not 0 < fraction < 1:
        raise ValueError(f"check_fraction must be between 0 and 1, got {fraction}")
    series = rows[SERIES_KEYS].drop_duplicates().sort_values(SERIES_KEYS)
    n_check = round(len(series) * fraction)
    picked = np.random.default_rng(seed).permutation(len(series))[:n_check]
    check_series = pd.MultiIndex.from_frame(series.iloc[picked])
    in_check = pd.MultiIndex.from_frame(rows[SERIES_KEYS]).isin(check_series)
    return rows[~in_check], rows[in_check]


def scored_rows(table: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """The forecast rows evaluate_forecasting scores (forecast_metrics.score_table), the truth as actual_demand."""
    return score_table(table, truth).rename(columns={"actual": "actual_demand"})


def coverage(table: pd.DataFrame) -> dict:
    """Raw and calibrated PICP and MPIW over rows with an actual (evaluation/uncertainty_metrics.py)."""
    return {
        kind: {
            "picp": prediction_interval_coverage_fraction(
                table, conformal_intervals=cal
            ),
            "mpiw": mean_prediction_interval_width(table, conformal_intervals=cal),
        }
        for kind, cal in (("raw", False), ("calibrated", True))
    }


def fit(
    calib: pd.DataFrame, cfg: dict, truth: pd.DataFrame | None = None
) -> tuple[float, dict, pd.DataFrame | None]:
    """Fit qhat on the calibration table. Returns qhat, a summary, and the imputation check rows (calibrated)
    or None for forecasting, whose check is the test week. Forecasting needs the truth (load_truth)."""
    alpha = cfg["alpha"]
    _require_intervals(calib)
    if feature_of(calib) == "imputation":
        labelled = calib[calib["actual_demand"].notna()]
        part = cfg["imputation"]
        fit_rows, check = split_by_series(
            labelled, part["check_fraction"], part["check_seed"]
        )
    else:
        if truth is None:
            raise ValueError(
                "forecasting calibration needs the truth table (forecasting.truth in the config)"
            )
        labelled = scored_rows(calib, truth)
        fit_rows, check = labelled, None
    qhat = conformal_qhat(scores(fit_rows), alpha)
    summary = {
        "alpha": alpha,
        "qhat": qhat,
        "n_calibration": len(fit_rows),
        "n_excluded": len(calib) - len(labelled),
        "n_check": None if check is None else len(check),
    }
    return qhat, summary, None if check is None else apply_qhat(check, qhat)


def run(
    calib_path: str | Path,
    apply_paths: list[str | Path],
    data_cfg: dict,
    cfg: dict,
    *,
    out_dir: str | Path | None = None,
    config_path: str | None = None,
) -> dict:
    """Fit qhat on calib_path, write calibrated copies of it and of apply_paths; return the report."""
    paths = [resolve(calib_path)]
    paths += [p for p in map(resolve, apply_paths) if p not in paths]
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"input file names must differ, got {names}")

    tables = {p: pd.read_parquet(p) for p in paths}
    calib = tables[paths[0]]
    feature, rid = feature_of(calib), run_id_of(calib)
    for path, table in tables.items():
        if (feature_of(table), run_id_of(table)) != (feature, rid):
            raise ValueError(
                f"{path} is not from {feature} run {rid}; qhat only applies to the model it was fitted on"
            )

    out = (
        resolve(out_dir)
        if out_dir is not None
        else resolve(data_cfg["paths"]["processed_dir"]) / "conformal" / rid
    )
    outputs = {p: out / p.name for p in paths}
    report_path = out / "conformal.json"
    existing = [p for p in [*outputs.values(), report_path] if p.exists()]
    if existing:
        raise FileExistsError(
            f"{', '.join(map(str, existing))} exist; conformal outputs are never overwritten"
        )

    truth = (
        load_truth(resolve(cfg["forecasting"]["truth"]))
        if feature == "forecasting"
        else None
    )
    qhat, summary, check = fit(calib, cfg, truth)
    report = {"run_id": rid, "feature": feature, **summary, "tables": {}}
    test_rows = []
    for path, table in tables.items():
        calibrated = apply_qhat(table, qhat)
        write_parquet(calibrated, outputs[path], overwrite=False)
        source = {"input": str(path), "input_sha256": file_sha256(path)}
        write_manifest(
            outputs[path],
            data_cfg,
            config_path,
            None,
            {"run_id": rid, "alpha": cfg["alpha"], "qhat": qhat, **source},
        )
        scored = calibrated if truth is None else scored_rows(calibrated, truth)
        report["tables"][path.name] = {
            **source,
            "output": str(outputs[path]),
            "rows": len(calibrated),
            "coverage": coverage(scored),
        }
        if feature == "forecasting":
            test = calibrated[calibrated["forecast_split"] == "test"]
            if len(test):
                test_rows.append(scored_rows(test, truth))
    if feature == "forecasting":
        check = pd.concat(test_rows) if test_rows else None
        report["n_check"] = None if check is None else len(check)
    report["check"] = None if check is None else coverage(check)
    report.update(
        config=cfg,
        config_path=config_path,
        git_commit=get_git_state(resolve(".")),
        created_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--calib", required=True, help="calibration-week table: final_calib.parquet"
    )
    parser.add_argument(
        "--apply",
        nargs="+",
        default=[],
        help="tables from the same run to calibrate: final_test, or the recovery table",
    )
    parser.add_argument("--out-dir", help="defaults to <processed>/conformal/<run_id>")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--data-config", default="configs/data.yaml")
    args = parser.parse_args(argv)

    report = run(
        args.calib,
        args.apply,
        load_config(args.data_config),
        load_yaml(args.config),
        out_dir=args.out_dir,
        config_path=args.config,
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "run_id",
                    "feature",
                    "qhat",
                    "n_calibration",
                    "n_excluded",
                    "n_check",
                    "check",
                )
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
