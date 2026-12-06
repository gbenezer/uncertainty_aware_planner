import pandas as pd
from pathlib import Path
from uncertainty_aware_planner.data.helper_functions import (
    get_series_hourly,
    add_series_metadata,
    import_inference_table,
)

IMPUTED_PARQUET = (
    Path("data") / "processed" / "imputed_hourly" / "imp-dlinear-quantile-42.parquet"
)
SERIES_HOURLY_PATH = (
    Path("data") / "hf_cache" / "series_hourly.parquet" 
)

print("getting the hourly series")
# series_hourly_df = get_series_hourly()
series_hourly_df = pd.read_parquet(SERIES_HOURLY_PATH)
dimensions = series_hourly_df.shape
print(f"shape {dimensions}")

print("retrieving the imputed data")
imputed_df = import_inference_table(file_path=IMPUTED_PARQUET, file_type="parquet")
dimensions = imputed_df.shape
print(f"shape {dimensions}")

print("joining the metadata")
imputed_df = add_series_metadata(imputed=imputed_df, series_hourly=series_hourly_df)

print("assessing missingness")
imputed_df_estimated_demand = imputed_df["estimated_demand"]
null_estimated_demand = imputed_df_estimated_demand.isna().astype(int).sum()
stockout = imputed_df["is_stockout"]
print(f"number of entries with null estimated demand: {null_estimated_demand}")
# print(f"number of entries that have stock {}")
print(stockout.describe())
