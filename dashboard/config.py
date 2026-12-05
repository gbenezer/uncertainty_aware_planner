from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Daily demand dataset
DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "demand_daily" / "imp-none-censored.parquet"
)

# Hourly demand dataset
HOURLY_PATH = (
    PROJECT_ROOT / "data" / "processed" / "imputed_hourly" / "imp-none-censored.parquet"
)

# Manual corrections
OVERRIDES_PATH = PROJECT_ROOT / "data" / "processed" / "planner_edits.csv"

# Model-imputed demand
RECOVERED_PATH = PROJECT_ROOT / "results" / "dashboard" / "recovered_demand.csv"

# Seven-day forecast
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
