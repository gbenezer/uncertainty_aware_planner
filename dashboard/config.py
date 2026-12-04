from pathlib import Path

# File paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "demand_daily" / "imp-none-censored.parquet"
)

OVERRIDES_PATH = PROJECT_ROOT / "data" / "processed" / "planner_edits.csv"

RECOVERED_PATH = PROJECT_ROOT / "results" / "dashboard" / "recovered_demand.csv"

FORECAST_PATH = PROJECT_ROOT / "results" / "dashboard" / "forecast_7day.csv"

# Correction columns
OVERRIDE_COLUMNS = [
    "timestamp",
    "store_id",
    "product_id",
    "date",
    "old_value",
    "new_value",
    "corrected",
    "editor_name",
    "reason",
]
