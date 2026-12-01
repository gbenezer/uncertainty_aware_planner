# one-time ChatGPT-generated cleanup script
from pathlib import Path

base_directory = Path(
    "results/imputation/pretrained_model_eval"
)

directories = [
    base_directory / "model_outputs",
    base_directory / "summaries",
]

for directory in directories:
    for parquet_path in directory.glob("*_snappy.parquet"):
        parquet_path.unlink()
        print(f"Deleted: {parquet_path}")

print("\nCleanup complete. Only Zstandard Parquet files retained.")
