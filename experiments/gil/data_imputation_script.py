"""script to generate the imputation data for the dashboard"""

from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty_aware_planner.data.config import load_config
from uncertainty_aware_planner.data.cube import load_cube
from uncertainty_aware_planner.data.pypots_arrays import build_pypots_set
from uncertainty_aware_planner.data.helper_functions import to_imputed_hourly_interval_median
from uncertainty_aware_planner.data.config import load_yaml
from uncertainty_aware_planner.utils.util_functions import set_seed, get_git_state
from uncertainty_aware_planner.models.imputation import (
    DLinear_Imputation_Quantile,
)

# data loading
cfg = load_config()
cube = load_cube(cfg)
masks = pd.read_parquet("data/processed/eval_masks.parquet")

# imputation config of interest
DLINEAR_QUANTILE_MEDIAN_CONFIG_FILE = Path(
    "configs/imputation_models/dlinear_imputation_quantile_median.yaml"
)

# other variables
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
SEED = 42

# set the seed
set_seed(seed)

# Get a working imputation baseline log commit file hash
SHA = get_git_state(REPO_DIR)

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
output = Path("data/processed/imputed_hourly/imp-dlinear-quantile-42.parquet")
output.parent.mkdir(parents=True, exist_ok=True)
rows.to_parquet(output)