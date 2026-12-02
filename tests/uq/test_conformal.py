"""uq/conformal.py: the CQR formula, the interval update, the series split, coverage on synthetic data, and the
command on a forecast table and on a real impute.py run over the SYNTHETIC fixtures."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from fixtures.synthetic_raw_series import fixture_config
from tests.models.test_impute import QUANTILE, workspace
from uncertainty_aware_planner.data.config import load_yaml
from uncertainty_aware_planner.data.outputs import file_sha256
from uncertainty_aware_planner.models.forecasting.forecast_table import COLUMNS
from uncertainty_aware_planner.pipeline import impute
from uncertainty_aware_planner.uq import conformal

CFG = load_yaml("configs/conformal_prediction.yaml")


def imputation_rows(n_series: int, per_series: int, seed: int = 0) -> pd.DataFrame:
    """Masked imputation rows whose raw interval [9.5, 10.5] is far too narrow for y ~ N(10, 2)."""
    rng = np.random.default_rng(seed)
    n = n_series * per_series
    return pd.DataFrame(
        {
            "store_id": np.repeat(np.arange(n_series), per_series),
            "product_id": 1,
            "impute_model_id": "imp-dlinear-quantile",
            "impute_seed": pd.array([7] * n, dtype="UInt32"),
            "impute_split": "calib",
            "q025": 9.5,
            "q975": 10.5,
            "estimated_demand": 10.0,
            "actual_demand": 10 + rng.normal(0, 2, n),
        }
    )


def forecast_table(split: str, start: date, seed: int) -> pd.DataFrame:
    """A CONTRACTS.md 2.5 table: 30 series x 7 horizons, raw interval too narrow for the actuals."""
    rng = np.random.default_rng(seed)
    rows = []
    for series in range(30):
        for h in range(1, 8):
            y = 20 + rng.normal(0, 3)
            rows.append(
                {
                    **{c: 1 for c in COLUMNS[:7]},
                    "store_id": series,
                    "date": start + timedelta(days=h - 1),
                    "imputation_run_id": "imp-dlinear-quantile-7",
                    "forecast_model_id": "fc-tft-quantile",
                    "forecast_seed": 2025,
                    "forecast_fold": None,
                    "forecast_split": split,
                    "forecast_run_id": "fc-tft-quantile-2025",
                    "origin_date": start - timedelta(days=1),
                    "horizon": h,
                    "target_date": start + timedelta(days=h - 1),
                    "q025": 19.0,
                    "q975": 21.0,
                    "estimated_demand": 20.0,
                    "actual_demand": y,
                    "q025_cal": np.nan,
                    "q975_cal": np.nan,
                    "qhat95": np.nan,
                }
            )
    return pd.DataFrame(rows)[COLUMNS]


def test_qhat_is_the_k_th_smallest_score():
    # n = 39, alpha = 0.05: k = ceil(40 * 0.95) = 38
    scores = np.random.default_rng(0).permutation(np.arange(1.0, 40.0))
    assert conformal.conformal_qhat(scores, 0.05) == 38.0


def test_too_few_calibration_points_raise():
    # n = 18: k = ceil(19 * 0.95) = 19 > 18
    with pytest.raises(ValueError, match="too few"):
        conformal.conformal_qhat(np.arange(18.0), 0.05)


def test_scores_measure_distance_outside_the_interval():
    table = pd.DataFrame(
        {
            "q025": [1.0, 1.0, 1.0, 1.0],
            "q975": [3.0] * 4,
            "actual_demand": [2.0, 0.0, 5.0, np.nan],
        }
    )
    np.testing.assert_allclose(conformal.scores(table), [-1.0, 1.0, 2.0])


def test_apply_qhat_widens_narrows_collapses_and_clips():
    table = pd.DataFrame(
        {
            "q025": [1.0, 2.0],
            "q975": [3.0, 2.5],
            "estimated_demand": [2.0, 2.25],
            "actual_demand": [np.nan, 2.0],
        }
    )
    wide = conformal.apply_qhat(table, 0.5)
    np.testing.assert_allclose(wide["q025_cal"], [0.5, 1.5])
    np.testing.assert_allclose(wide["q975_cal"], [3.5, 3.0])
    assert (wide["qhat95"] == 0.5).all()

    narrow = conformal.apply_qhat(table, -0.5)
    np.testing.assert_allclose(
        narrow["q025_cal"], [1.5, 2.25]
    )  # second row crossed: midpoint
    np.testing.assert_allclose(narrow["q975_cal"], [2.5, 2.25])

    clipped = conformal.apply_qhat(table, 2.0)
    np.testing.assert_allclose(clipped["q025_cal"], [0.0, 0.0])
    for out in (wide, narrow, clipped):
        assert (out["q025_cal"] <= out["q975_cal"]).all()
        pd.testing.assert_frame_equal(out[table.columns], table)


def test_baseline_tables_have_no_interval_to_calibrate():
    table = pd.DataFrame({"q025": [np.nan], "q975": [np.nan], "actual_demand": [1.0]})
    with pytest.raises(ValueError, match="baseline"):
        conformal.scores(table)
    with pytest.raises(ValueError, match="baseline"):
        conformal.apply_qhat(table, 1.0)


def test_split_keeps_each_series_in_one_part_and_is_reproducible():
    rows = imputation_rows(n_series=40, per_series=5)
    fit_rows, check = conformal.split_by_series(rows, 0.5, seed=6170)
    assert set(fit_rows["store_id"]).isdisjoint(check["store_id"])
    assert len(fit_rows) + len(check) == len(rows)
    assert check["store_id"].nunique() == 20
    _, again = conformal.split_by_series(
        rows.sample(frac=1, random_state=1), 0.5, seed=6170
    )
    assert set(again["store_id"]) == set(check["store_id"])


def test_calibrated_intervals_reach_95_percent_on_held_out_series():
    rows = imputation_rows(n_series=400, per_series=50)
    qhat, summary, check = conformal.fit(rows, CFG)
    assert qhat > 0  # the raw interval was too narrow
    assert summary["n_calibration"] + summary["n_check"] == len(rows)
    raw = conformal.coverage(check)["raw"]["picp"]["value"]
    calibrated = conformal.coverage(check)["calibrated"]["picp"]["value"]
    assert raw < 0.5
    assert 0.93 < calibrated < 0.97


STOCKOUT_SERIES = 5


def forecast_week(split: str, start: date, seed: int) -> pd.DataFrame:
    """forecast_table with the first STOCKOUT_SERIES series censored to 0 sales (a stockout every day)."""
    table = forecast_table(split, start, seed)
    table.loc[table["store_id"] < STOCKOUT_SERIES, "actual_demand"] = 0.0
    return table


def truth_config(tmp_path, *tables: pd.DataFrame) -> dict:
    """CFG pointing at a censored demand_daily truth for the tables' target days."""
    rows = pd.concat(tables)
    truth = pd.DataFrame(
        {
            "store_id": rows["store_id"],
            "product_id": rows["product_id"],
            "date": rows["target_date"],
            "demand_total": rows["actual_demand"],
            "stock_hour6_22_cnt": np.where(rows["store_id"] < STOCKOUT_SERIES, 3, 0),
        }
    )
    path = tmp_path / "truth.parquet"
    truth.to_parquet(path)
    return {
        **CFG,
        "slices": str(tmp_path / "slices.parquet"),
        "forecasting": {"truth": str(path)},
    }


def series_truth_config(tmp_path, table: pd.DataFrame) -> dict:
    """CFG with a truth that puts every other series of the table in low_sales (mean demand 0.5) and the rest in
    high_sales (2.0), so both slices are present."""
    keys = table[["store_id", "product_id"]].drop_duplicates().reset_index(drop=True)
    truth = keys.assign(
        date=date(2024, 4, 1),
        demand_total=np.where(np.arange(len(keys)) % 2, 2.0, 0.5),
        stock_hour6_22_cnt=0,
    )
    path = tmp_path / "truth.parquet"
    truth.to_parquet(path)
    return {
        **CFG,
        "slices": str(tmp_path / "slices.parquet"),
        "forecasting": {"truth": str(path)},
    }


def test_tails_give_the_share_below_each_bound_and_ece():
    table = pd.DataFrame(
        {
            "q025": [1.0] * 4,
            "q975": [3.0] * 4,
            "q025_cal": [0.0] * 4,
            "q975_cal": [6.0] * 4,
            "actual_demand": [0.5, 2.0, 2.5, 5.0],
        }
    )
    out = conformal.tails(table, 0.05)
    raw = {p["bound"]: p["observed"] for p in out["raw"]["reliability"]}
    cal = {p["bound"]: p["observed"] for p in out["calibrated"]["reliability"]}
    assert raw == {"lower": 0.25, "upper": 0.75}
    assert cal == {"lower": 0.0, "upper": 1.0}
    assert out["raw"]["ece"] == pytest.approx((0.225 + 0.225) / 2)
    assert out["calibrated"]["ece"] == pytest.approx((0.025 + 0.025) / 2)
    assert out["raw"]["n"] == 4


def test_slices_split_the_check_and_add_up():
    rows = conformal.apply_qhat(imputation_rows(n_series=40, per_series=5), 1.0)
    slices = pd.DataFrame(
        {
            "store_id": np.arange(40),
            "product_id": 1,
            "slice": np.where(np.arange(40) < 15, "low_sales", "high_sales"),
        }
    )
    out = conformal.check_by_slice(rows, slices, 0.05)
    assert list(out) == ["all", "low_sales", "high_sales"]
    assert out["low_sales"]["n"] == 15 * 5 and out["high_sales"]["n"] == 25 * 5
    assert out["all"]["n"] == out["low_sales"]["n"] + out["high_sales"]["n"]
    assert out["all"]["calibrated"] == conformal.coverage(rows)["calibrated"]
    with pytest.raises(ValueError, match="no slice"):
        conformal.check_by_slice(rows, slices[slices["store_id"] < 39], 0.05)


def test_forecasting_fits_on_calib_and_checks_on_the_test_week(tmp_path):
    calib_path, test_path = (
        tmp_path / "final_calib.parquet",
        tmp_path / "final_test.parquet",
    )
    calib = forecast_week("calib", date(2024, 6, 19), seed=1)
    test = forecast_week("test", date(2024, 6, 26), seed=2)
    calib.to_parquet(calib_path)
    test.to_parquet(test_path)
    cfg = truth_config(tmp_path, calib, test)
    before = file_sha256(test_path)
    data_cfg = fixture_config(tmp_path)
    out = tmp_path / "conformal"

    report = conformal.run(calib_path, [test_path], data_cfg, cfg, out_dir=out)
    scored = 210 - 7 * STOCKOUT_SERIES
    assert report["feature"] == "forecasting"
    assert report["n_calibration"] == scored
    assert report["n_excluded"] == 7 * STOCKOUT_SERIES
    assert report["n_check"] == scored
    assert report["check"]["calibrated"]["picp"]["n_picp"] == scored
    in_stock = calib[calib["store_id"] >= STOCKOUT_SERIES]
    assert report["qhat"] == conformal.conformal_qhat(
        conformal.scores(in_stock), CFG["alpha"]
    )
    for name in ("final_calib.parquet", "final_test.parquet"):
        table = pd.read_parquet(out / name)
        assert list(table.columns) == COLUMNS
        assert len(table) == 210
        assert table[["q025_cal", "q975_cal", "qhat95"]].notna().all().all()
        assert (out / f"{name}.manifest.json").exists()
    assert (out / "conformal.json").exists()
    assert file_sha256(test_path) == before
    by_slice = report["check_by_slice"]
    assert by_slice["all"]["n"] == scored
    assert by_slice["all"]["calibrated"] == report["check"]["calibrated"]
    assert by_slice["low_sales"]["n"] + by_slice["high_sales"]["n"] == scored

    with pytest.raises(FileExistsError):
        conformal.run(calib_path, [test_path], data_cfg, cfg, out_dir=out)

    rebuilt = conformal.slice_report(out, cfg)
    assert rebuilt["check_by_slice"] == by_slice
    assert (out / "check_by_slice.json").exists()
    with pytest.raises(FileExistsError):
        conformal.slice_report(out, cfg)


def test_forecasting_outputs_go_under_the_imputation_run(tmp_path):
    calib_path = tmp_path / "final_calib.parquet"
    calib = forecast_week("calib", date(2024, 6, 19), seed=1)
    calib.to_parquet(calib_path)
    data_cfg = fixture_config(tmp_path)

    report = conformal.run(calib_path, [], data_cfg, truth_config(tmp_path, calib))
    assert report["run_id"] == "imp-dlinear-quantile-7/fc-tft-quantile-2025"
    out = (
        tmp_path
        / "processed"
        / "conformal"
        / "imp-dlinear-quantile-7"
        / "fc-tft-quantile-2025"
    )
    assert (out / "final_calib.parquet").exists()
    assert (out / "conformal.json").exists()


def test_forecasting_without_a_truth_raises():
    with pytest.raises(ValueError, match="truth"):
        conformal.fit(forecast_week("calib", date(2024, 6, 19), seed=1), CFG)


def test_tables_from_another_run_are_rejected(tmp_path):
    calib_path, test_path = (
        tmp_path / "final_calib.parquet",
        tmp_path / "final_test.parquet",
    )
    forecast_table("calib", date(2024, 6, 19), seed=1).to_parquet(calib_path)
    other = forecast_table("test", date(2024, 6, 26), seed=2)
    other["forecast_run_id"] = "fc-tft-quantile-2026"
    other.to_parquet(test_path)
    with pytest.raises(ValueError, match="not from forecasting run"):
        conformal.run(calib_path, [test_path], fixture_config(tmp_path), CFG)


def test_impute_run_to_calibrated_recovery_table(tmp_path):
    data_cfg, _, _ = workspace(tmp_path)
    impute.run(QUANTILE, data_cfg, seed=7, run_root=tmp_path / "runs")
    rid = "imp-dlinear-quantile-7"
    processed = tmp_path / "processed"
    calib_path = processed / "imputation" / rid / "final_calib.parquet"
    recovery_path = processed / "imputed_hourly" / f"{rid}.parquet"
    before = file_sha256(recovery_path)
    cfg = series_truth_config(tmp_path, pd.read_parquet(calib_path))

    report = conformal.run(calib_path, [recovery_path], data_cfg, cfg)
    out = processed / "conformal" / rid
    assert report["feature"] == "imputation"
    assert report["n_check"] > 0
    by_slice = report["check_by_slice"]
    assert by_slice["all"]["n"] == report["n_check"]
    assert by_slice["low_sales"]["n"] + by_slice["high_sales"]["n"] == report["n_check"]
    assert conformal.slice_report(out, cfg)["check_by_slice"] == by_slice

    original = pd.read_parquet(recovery_path)
    calibrated = pd.read_parquet(out / f"{rid}.parquet")
    assert list(calibrated.columns) == impute.COLUMNS
    assert calibrated[["q025_cal", "q975_cal", "qhat95"]].notna().all().all()
    assert (calibrated["q025_cal"] >= 0).all()
    assert (calibrated["q025_cal"] <= calibrated["q975_cal"]).all()
    pd.testing.assert_series_equal(
        calibrated["estimated_demand"], original["estimated_demand"]
    )
    assert file_sha256(recovery_path) == before
