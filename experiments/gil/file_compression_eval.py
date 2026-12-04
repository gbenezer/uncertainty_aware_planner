from pathlib import Path
import pandas as pd

base_directory = Path("results/imputation/pretrained_model_eval")

model_output_directory = base_directory / "model_outputs"
summary_directory = base_directory / "summaries"

mase_summary = summary_directory / "mase_summary.csv"
uncertainty_summary = summary_directory / "uncertainty_summary.csv"

# Collect all CSV files
csv_path_list = list(model_output_directory.glob("*.csv"))
csv_path_list.extend(
    [
        mase_summary,
        uncertainty_summary,
    ]
)

for csv_path in csv_path_list:
    if not csv_path.exists():
        print(f"Skipping missing file: {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    original_size = csv_path.stat().st_size

    print(f"\n{csv_path.name}")
    print(f"CSV: {original_size / 1024**2:.2f} MB")

    for codec in ["snappy", "zstd"]:
        parquet_path = csv_path.with_name(f"{csv_path.stem}_{codec}.parquet")

        df.to_parquet(
            parquet_path,
            compression=codec,
            index=False,
        )

        compressed_size = parquet_path.stat().st_size
        reduction = (1 - compressed_size / original_size) * 100

        print(
            f"{codec}: {compressed_size / 1024**2:.2f} MB ({reduction:.1f}% reduction)"
        )
