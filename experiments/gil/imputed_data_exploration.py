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

print("getting the hourly series")
series_hourly_df = get_series_hourly()

print("retrieving the imputed data")
imputed_df = import_inference_table(file_path=IMPUTED_PARQUET, file_type="parquet")

print("joining the metadata")
imputed_df = add_series_metadata(imputed=imputed_df, series_hourly=series_hourly_df)

print("assessing missingness")
imputed_df_estimated_demand = imputed_df["estimated_demand"]
null_estimated_demand = imputed_df_estimated_demand.isna().astype(int).sum()
print(f"number of entries with null estimated demand: {null_estimated_demand}")
