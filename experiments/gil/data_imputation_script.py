"""script to generate the imputation data for the dashboard"""

from pathlib import Path

from uncertainty_aware_planner.data.config import load_config
from uncertainty_aware_planner.data.cube import load_cube
from uncertainty_aware_planner.data.pypots_arrays import build_pypots_set
from uncertainty_aware_planner.data.helper_functions import (
    to_imputed_hourly_interval_median,
)
from uncertainty_aware_planner.data.config import load_yaml
from uncertainty_aware_planner.utils.util_functions import set_seed
from uncertainty_aware_planner.models.imputation import (
    DLinear_Imputation_Quantile,
)

# data loading
cfg = load_config()
cube = load_cube(cfg)

# imputation config of interest
CONFIG_DIRECTORY = Path("configs") / "imputation_models"
DLINEAR_QUANTILE_MEDIAN_CONFIG_FILE = (
    CONFIG_DIRECTORY / "dlinear_imputation_quantile_median.yaml"
)

# inference directory
INFERENCE_DIRECTORY = Path("data") / "processed" / "imputed_hourly"
INFERENCE_FILE = INFERENCE_DIRECTORY / "imp-dlinear-quantile-42.parquet"

SEED = 42

# set the seed
set_seed(SEED)

# load the config dictionary
dlinear_quantile_median_config = load_yaml(DLINEAR_QUANTILE_MEDIAN_CONFIG_FILE)

# train on entire train set for imputation data generation
train_set, _ = build_pypots_set(cube, cfg, "train")
model = DLinear_Imputation_Quantile(dlinear_quantile_median_config)
model.fit(train_set)

# reconstruct the dataset
recovery_set, recovery_index = build_pypots_set(cube, cfg, "recovery")
imputation = model.impute(recovery_set)
rows = to_imputed_hourly_interval_median(recovery_set, recovery_index, imputation)
output = INFERENCE_FILE
output.parent.mkdir(parents=True, exist_ok=True)
rows.to_parquet(output)
