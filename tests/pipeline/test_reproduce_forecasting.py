"""pipeline/reproduce_forecasting.py: the comparison with the committed metrics, and the table paths it plans."""

import pandas as pd

from uncertainty_aware_planner.pipeline.reproduce_forecasting import (
    EXPERIMENTS,
    _experiment,
    compare,
    experiment_tables,
)


def _rows(values, point="q500", fold=1, split="val", seed=2025):
    return pd.DataFrame(
        [
            {
                "model_id": model,
                "imputation_run_id": "imp-none-censored",
                "fold": pd.NA if fold is None else fold,
                "split": split,
                "seed": seed,
                "metric": metric,
                "point": point,
                "value": value,
            }
            for (model, metric), value in values.items()
        ]
    ).astype({"fold": "Int64"})


def test_compare_matches_within_tolerance_and_flags_the_rest():
    committed = _rows(
        {("fc-a", "mase"): 0.9946, ("fc-a", "wape"): 0.3806, ("fc-a", "wpe"): -0.0161}
    )
    reproduced = _rows(
        {
            ("fc-a", "mase"): 0.99461,  # cpu vs gpu noise
            ("fc-a", "wape"): 0.3900,  # 2.5% off: a real difference
            # WPE is near zero: inside its own tolerance (0.002), not atol (0.001)
            ("fc-a", "wpe"): -0.0175,
        }
    )
    status = compare(reproduced, committed).set_index("metric")["status"]
    assert status.to_dict() == {"mase": "MATCH", "wape": "MISMATCH", "wpe": "MATCH"}
    status = compare(reproduced, committed, wpe_atol=0.001).set_index("metric")[
        "status"
    ]
    assert status["wpe"] == "MISMATCH"


def test_compare_prefers_the_same_point_and_reports_missing_references():
    committed = pd.concat(
        [
            _rows({("fc-a", "mase"): 0.50}, point="estimated_demand"),
            _rows({("fc-a", "mase"): 0.90}, point="q500"),
        ]
    )
    reproduced = _rows({("fc-a", "mase"): 0.90, ("fc-b", "mase"): 0.80})
    table = compare(reproduced, committed, point="q500").set_index("model_id")
    assert table.loc["fc-a", "committed"] == 0.90
    assert table.loc["fc-a", "status"] == "MATCH"
    assert table.loc["fc-b", "status"] == "NO REFERENCE"


def test_final_rows_without_a_fold_still_match():
    committed = _rows({("fc-a", "mase"): 0.933}, fold=None, split="test")
    reproduced = _rows({("fc-a", "mase"): 0.9331}, fold=None, split="test")
    assert compare(reproduced, committed)["status"].tolist() == ["MATCH"]


def test_planned_tables_are_one_fold_and_the_final_parts():
    for path in EXPERIMENTS:
        tables = experiment_tables(_experiment(path, fold=1, seed=2025, out="unused"))
        names = [t.name for t in tables]
        assert names == ["fold1.parquet", "final_calib.parquet", "final_test.parquet"]
        assert all(t.parent.name.endswith("-2025") for t in tables)
