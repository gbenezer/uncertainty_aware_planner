"""ChatGPT-generated ad-hoc script to split a large imputed data file
into smaller files for upload"""

import pyarrow.parquet as pq
from pathlib import Path
import os
import uuid

# Input Parquet file
DATA_DIR = Path("data") / "processed" / "imputed_hourly"
INPUT_FILE = DATA_DIR / "imp-dlinear-quantile-median-42.parquet"

# Output directory
PARTITION_DIR = DATA_DIR / "parquet_parts"
PARTITION_DIR.mkdir(exist_ok=True)

# Maximum size per output file: 80 MB
MAX_SIZE = 80 * 1024 * 1024

# Read original Parquet file
table = pq.read_table(INPUT_FILE)

print(f"Total rows: {table.num_rows:,}")
print(f"Total columns: {table.num_columns}")

parts = []


def split_table(data):
    # Write to a temporary Parquet file
    temp_file = PARTITION_DIR / f"{uuid.uuid4().hex}.tmp.parquet"

    pq.write_table(data, temp_file, compression="snappy")

    file_size = os.path.getsize(temp_file)

    if file_size <= MAX_SIZE:
        parts.append(temp_file)
        print(f"Created part: {file_size / 1024 / 1024:.2f} MB")
        return

    # Remove oversized temporary file
    temp_file.unlink()

    # Split table into two smaller sections
    if data.num_rows <= 1:
        raise ValueError("A single row exceeds the maximum file size.")

    midpoint = data.num_rows // 2

    split_table(data.slice(0, midpoint))
    split_table(data.slice(midpoint))


# Split recursively
split_table(table)

# Rename output files
for i, temp_file in enumerate(parts, start=1):
    final_file = PARTITION_DIR / f"dataset_part_{i:03d}.parquet"
    temp_file.rename(final_file)

print("\nSplitting completed!")
print(f"Total files created: {len(parts)}")
