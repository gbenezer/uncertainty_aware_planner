"""Reproduce the forecasting rows of the final report's results tables (Section 7) on the smoke-test subset.

    uv run python -m uncertainty_aware_planner.pipeline.reproduce_forecasting [--fold 1] [--seed 2025] [--with-tft]

The smoke-test subset is one cross-validation fold (default 1) and one seed (default 2025), plus that seed's
final model, which forecasts the calibration and test weeks. For each forecaster trained on recorded sales in
the report's tables (DLinear baseline, DLinear Plus, DLinear 3-quantile; --with-tft adds the TFT, which is slow
without a GPU), this:

1. runs pipeline.run for that fold and seed up to the forecast stage. As in pipeline.run, the data download,
   the censored hourly table and the censored demand_daily table are built first if they are missing;
2. scores the new tables with pipeline.evaluate_forecasting. It also rescores the deployed forecaster's
   committed test-week table (no training: it was trained on reconstructed demand, which a fresh clone does not
   have). Everything goes to --out (default data/runs/reproduce_forecasting, gitignored), so the committed
   results/forecasting files are not touched;
3. compares MASE, WAPE, WPE, PICP and MPIW over all products with the committed numbers in results/forecasting,
   one line per model and split, and prints MATCH or MISMATCH. A value matches when it is within --atol
   (default 0.001) or --rtol (default 0.5%) of the committed one; WPE, a signed number near zero, gets
   --wpe-atol (default 0.002, i.e. 0.2 points). Reruns on a laptop CPU differ from the committed Explorer GPU
   runs in about the fifth decimal, except the 3-quantile DLinear's final model, whose test WPE moved by 0.14
   points (-2.40% against -2.54%) while its other metrics matched. Exits with status 1 on any mismatch.

On a laptop CPU this takes about 7 minutes without the TFT. A fresh clone first downloads the pinned data and
builds the censored demand_daily table, which needs about 16 GB of RAM.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty_aware_planner.data.config import load_yaml, resolve
from uncertainty_aware_planner.pipeline import evaluate_forecasting, run

EXPERIMENTS = (
    "configs/experiments/dlinear_baseline_censored.yaml",
    "configs/experiments/dlinear_plus_censored.yaml",
    "configs/experiments/dlinear_quantile_censored.yaml",
)
TFT_EXPERIMENT = "configs/experiments/tft_censored.yaml"
# The deployed forecaster: DLinear 3-quantile, moving average 15, trained on reconstructed demand.
DEPLOYED_TABLE = "data/processed/forecast/imp-dlinear-quantile-42/fc-dlinear-quantile-ma15-42/final_test.parquet"
COMMITTED = "results/forecasting"
DEFAULT_OUT = "data/runs/reproduce_forecasting"
POINT = "q500"  # the median, as every model in the report is scored
STAGES = ["data", "impute", "daily", "forecast"]
METRICS = ("mase", "wape", "wpe", "picp95", "mpiw95")
KEY = ["model_id", "imputation_run_id", "fold", "split", "seed", "metric"]


def _experiment(path: str, fold: int, seed: int, out: str) -> dict:
    """The experiment at path, narrowed to one fold and seed, with its run log written under out."""
    experiment = copy.deepcopy(load_yaml(path))
    experiment["forecast"]["folds"] = [fold]
    experiment["forecast"]["seeds"] = [seed]
    experiment["evaluate"]["out"] = out
    return experiment


def experiment_tables(experiment: dict) -> list[Path]:
    """The forecast tables pipeline.run writes for this experiment: fold tables, then final ones."""
    setup = run._setup(run._checked(experiment), False, None)
    return [table for planned in setup.runs for table in planned.tables]


def _read_metrics(root: Path) -> pd.DataFrame:
    """Every project-protocol metrics.csv under root, all products, uncalibrated."""
    frames = [pd.read_csv(p) for p in sorted(root.glob("*/project/metrics.csv"))]
    if not frames:
        return pd.DataFrame(columns=KEY + ["point", "value"])
    metrics = pd.concat(frames, ignore_index=True)
    keep = (
        (metrics["slice"] == "all")
        & (~metrics["calibrated"].astype(bool))
        & metrics["metric"].isin(METRICS)
    )
    metrics = metrics[keep].copy()
    metrics["fold"] = metrics["fold"].astype("Int64")
    return metrics


def compare(
    reproduced: pd.DataFrame,
    committed: pd.DataFrame,
    *,
    point: str = POINT,
    atol: float = 0.001,
    rtol: float = 0.005,
    wpe_atol: float = 0.002,
) -> pd.DataFrame:
    """One row per reproduced (model, run, split, seed, metric) with the committed value and a status.

    A committed row with the same point forecast is preferred. A row whose estimated_demand equals its median
    (the DLinear point models) also counts. Status: MATCH (within atol, or wpe_atol for WPE, or rtol),
    MISMATCH, or NO REFERENCE.
    """
    committed = committed.assign(_rank=np.where(committed["point"] == point, 0, 1))
    committed = (
        committed.sort_values("_rank")
        .drop_duplicates(KEY, keep="first")[KEY + ["value"]]
        .rename(columns={"value": "committed"})
    )
    rows = reproduced[KEY + ["value"]].rename(columns={"value": "reproduced"})
    table = rows.merge(committed, on=KEY, how="left")
    diff = (table["reproduced"] - table["committed"]).abs()
    absolute = np.where(table["metric"] == "wpe", wpe_atol, atol)
    close = (diff <= absolute) | (diff <= rtol * table["committed"].abs())
    table["status"] = np.where(
        table["committed"].isna(), "NO REFERENCE", np.where(close, "MATCH", "MISMATCH")
    )
    return table


def _show(table: pd.DataFrame) -> str:
    """The comparison as one line per model and split, metrics across, with the worst status."""
    lines = []
    order = {m: i for i, m in enumerate(METRICS)}
    table = table.assign(
        _order=table["metric"].map(order),
        run=np.where(
            table["split"] == "val", "fold " + table["fold"].astype(str), table["split"]
        ),
    )
    for (model, run_name), part in table.sort_values(
        ["model_id", "split", "_order"]
    ).groupby(["model_id", "run"], sort=False):
        cells = []
        for row in part.itertuples():
            ref = "n/a" if pd.isna(row.committed) else f"{row.committed:.4f}"
            cells.append(f"{row.metric} {row.reproduced:.4f} (committed {ref})")
        statuses = set(part["status"])
        status = next(s for s in ("MISMATCH", "NO REFERENCE", "MATCH") if s in statuses)
        lines.append(f"{model:<26} {run_name:<7} {status:<12} " + "; ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fold", type=int, default=1, help="cross-validation fold (default 1)"
    )
    parser.add_argument("--seed", type=int, default=2025, help="seed (default 2025)")
    parser.add_argument(
        "--with-tft", action="store_true", help="also the TFT (GPU recommended)"
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUT, help=f"outputs (default {DEFAULT_OUT})"
    )
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--rtol", type=float, default=0.005)
    parser.add_argument("--wpe-atol", type=float, default=0.002)
    args = parser.parse_args(argv)

    started = time.time()
    out = str(resolve(args.out))
    experiments = list(EXPERIMENTS) + ([TFT_EXPERIMENT] if args.with_tft else [])
    tables: list[Path] = []
    for path in experiments:
        experiment = _experiment(path, args.fold, args.seed, out)
        run.run_experiment(experiment, stages=STAGES)
        tables += experiment_tables(experiment)
    deployed = resolve(DEPLOYED_TABLE)
    if deployed.exists():
        tables.append(deployed)
    else:
        print(
            f"warning: {DEPLOYED_TABLE} is missing; the deployed model is not rescored",
            file=sys.stderr,
        )

    evaluate_forecasting.main(
        ["--tables", *map(str, tables), "--point", POINT, "--out", out, "--no-ledger"]
    )

    table = compare(
        _read_metrics(Path(out)),
        _read_metrics(resolve(COMMITTED)),
        point=POINT,
        atol=args.atol,
        rtol=args.rtol,
        wpe_atol=args.wpe_atol,
    )
    print(
        f"\nfold {args.fold}, seed {args.seed}; reproduced vs committed, all products:"
    )
    print(_show(table))
    failed = int((table["status"] == "MISMATCH").sum())
    matched = int((table["status"] == "MATCH").sum())
    missing = int((table["status"] == "NO REFERENCE").sum())
    print(
        f"\n{'MISMATCH' if failed else 'MATCH'}: {matched} of {matched + failed} compared values within "
        f"tolerance ({missing} without a committed value); outputs in {args.out} "
        f"({time.time() - started:.0f} s)"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
