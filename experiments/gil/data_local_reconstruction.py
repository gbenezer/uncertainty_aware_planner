"""ChatGPT-assisted script to take the committed parquet files
that make up the imputed dataset and re-join them"""

from pathlib import Path
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# Input Parquet file
DATA_DIR = Path("data") / "processed" / "imputed_hourly"
PARTITION_DIR = DATA_DIR / "parquet_parts"
OUTPUT_FILE = DATA_DIR / "imp-dlinear-quantile-42.parquet"

# import the dataset
dataset = ds.dataset(PARTITION_DIR, format="parquet")

# convert to one table
table = dataset.to_table()

# save a local reconstructed version
pq.write_table(table, OUTPUT_FILE)

# # TEST CODE
# import pandas as pd

# test_df = pd.read_parquet(OUTPUT_FILE)

# print(test_df.columns)
