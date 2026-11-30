
from pathlib import Path
import pandas as pd
import uncertainty_aware_planner.data.helper_functions as help_fun
import uncertainty_aware_planner.evaluation.imputation_evaluation_helpers as ieh
import uncertainty_aware_planner.evaluation.error_metrics as em
import uncertainty_aware_planner.evaluation.uncertainty_metrics as um

# Constants that can be modulated
INFERENCE_DATA_DIR = Path(
    "results/imputation/pretrained_model_eval/model_outputs"
)
FILE_STEM = "pretrained_model_inference_output"
OUTPUT_DATA_DIR = Path(
    "results/imputation/pretrained_model_eval/summaries/"
)
OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [86400, 4, 42]
THRESHOLD = 1 / 24
MEAN_SOURCE = "full"

MODEL_TYPE_QUANTILE_NUMBERS = [
    ("DLinear_Imputation_Baseline", None),
    ("DLinear_Imputation_Quantile", 2),
    ("DLinear_Imputation_Quantile", 3),
    ("TimesNet_Imputation_Quantile", 3),
]

SERIES_HOURLY = ieh.load_series_hourly("data/hf_cache")
LAGS = (1, 24, 168)

# Accumulate results across all seeds and models
mase_results = []
uncertainty_results = []


def calculate_mase_summary(error_df, seed, model_type, num_quantiles, partition):
    """Calculate per-series MASE results and attach metadata."""

    evaluated_df = error_df[error_df["evaluated"]]

    summary = (
        evaluated_df
        .groupby(["store_id", "product_id"])
        [[f"ase_{lag}hr" for lag in LAGS]]
        .mean()
        .reset_index()
    )

    # Convert lag-specific columns into long format
    summary = summary.melt(
        id_vars=["store_id", "product_id"],
        value_vars=[f"ase_{lag}hr" for lag in LAGS],
        var_name="lag",
        value_name="mase",
    )

    summary["lag"] = summary["lag"].str.extract(r"ase_(\d+)hr").astype(int)

    # Attach experimental metadata
    summary["seed"] = seed
    summary["model_type"] = model_type
    summary["num_quantiles"] = num_quantiles if num_quantiles is not None else 1
    summary["partition"] = partition

    return summary


def calculate_uncertainty_summary(
    error_df, seed, model_type, num_quantiles, partition
):
    """Calculate per-series uncertainty metrics and attach metadata."""

    summary = um.interval_metrics_by_group(error_df)

    summary["seed"] = seed
    summary["model_type"] = model_type
    summary["num_quantiles"] = num_quantiles
    summary["partition"] = partition

    return summary


for model_type, num_quantiles in MODEL_TYPE_QUANTILE_NUMBERS:

    calculate_uncertainty = num_quantiles is not None

    print(f"Model Type: {model_type}")
    print(
        f"Number of Quantiles: "
        f"{num_quantiles if calculate_uncertainty else 1}"
    )

    for seed in SEEDS:

        print(f"Seed: {seed}")

        file_infix = (
            f"seed_{seed}_{model_type}_{num_quantiles}_quantiles"
        )
        file_name = FILE_STEM + "_" + file_infix + ".csv"
        file_path = INFERENCE_DATA_DIR / file_name

        # Load inference data
        inference_df = help_fun.import_inference_table(file_path)

        # Calculate scaled absolute errors
        error_df = em.scaled_absolute_errors(
            imputed_df=inference_df,
            lags=LAGS,
            series_hourly=SERIES_HOURLY,
        )

        error_eval_df = inference_df.join(error_df)

        # Partition by demand volume
        low_volume_error_eval_df = help_fun.filter_by_mean_demand(
            error_eval_df,
            SERIES_HOURLY,
            group="low",
            threshold=THRESHOLD,
            mean_source=MEAN_SOURCE,
        )

        high_volume_error_eval_df = help_fun.filter_by_mean_demand(
            error_eval_df,
            SERIES_HOURLY,
            group="high",
            threshold=THRESHOLD,
            mean_source=MEAN_SOURCE,
        )

        partitions = {
            "overall": error_eval_df,
            "low": low_volume_error_eval_df,
            "high": high_volume_error_eval_df,
        }

        # --------------------------------------------------
        # MASE
        # --------------------------------------------------
        for partition, partition_df in partitions.items():

            mase_summary = calculate_mase_summary(
                error_df=partition_df,
                seed=seed,
                model_type=model_type,
                num_quantiles=num_quantiles,
                partition=partition,
            )

            mase_results.append(mase_summary)

        # --------------------------------------------------
        # UNCERTAINTY METRICS
        # --------------------------------------------------
        # The baseline model has no prediction intervals
        if calculate_uncertainty:

            for partition, partition_df in partitions.items():

                uncertainty_summary = calculate_uncertainty_summary(
                    error_df=partition_df,
                    seed=seed,
                    model_type=model_type,
                    num_quantiles=num_quantiles,
                    partition=partition,
                )

                uncertainty_results.append(uncertainty_summary)

        print("Completed evaluation for this seed and model.\n")


# ======================================================
# SAVE CONSOLIDATED RESULTS
# ======================================================

# MASE
mase_df = pd.concat(mase_results, ignore_index=True)

mase_df = mase_df[
    [
        "store_id",
        "product_id",
        "seed",
        "model_type",
        "num_quantiles",
        "partition",
        "lag",
        "mase",
    ]
]

mase_output_path = OUTPUT_DATA_DIR / "mase_summary.csv"
mase_df.to_csv(mase_output_path, index=False)

print(f"Saved MASE results to: {mase_output_path}")


# Uncertainty metrics
if uncertainty_results:

    uncertainty_df = pd.concat(
        uncertainty_results,
        ignore_index=True,
    )

    uncertainty_df = uncertainty_df[
        [
            "store_id",
            "product_id",
            "seed",
            "model_type",
            "num_quantiles",
            "partition",
            "picp",
            "coverage_gap",
            "n_picp",
            "mpiw",
            "n_mpiw",
            "median_piw",
            "std_piw",
        ]
    ]

    uncertainty_output_path = OUTPUT_DATA_DIR / "uncertainty_summary.csv"
    uncertainty_df.to_csv(uncertainty_output_path, index=False)

    print(f"Saved uncertainty results to: {uncertainty_output_path}")

print("Evaluation summary generation complete.")
