import csv

import pandas as pd
from config import OVERRIDE_COLUMNS, OVERRIDES_PATH


# Load saved corrections
def load_overrides():
    if not OVERRIDES_PATH.exists() or OVERRIDES_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=OVERRIDE_COLUMNS)

    data = pd.read_csv(
        OVERRIDES_PATH,
        dtype={
            "store_id": str,
            "product_id": str,
            "date": str,
        },
    )

    if "corrected" not in data.columns:
        data["corrected"] = True
    else:
        data["corrected"] = (
            data["corrected"].astype(str).str.lower().isin(["true", "1", "yes"])
        )

    for column in OVERRIDE_COLUMNS:
        if column not in data.columns:
            data[column] = pd.NA

    return data[OVERRIDE_COLUMNS]


# Save correction
def save_override(correction):
    OVERRIDES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OVERRIDES_PATH.exists() and OVERRIDES_PATH.stat().st_size > 0:
        with OVERRIDES_PATH.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            existing_columns = next(
                csv.reader(file),
                [],
            )

        if existing_columns != OVERRIDE_COLUMNS:
            existing = load_overrides()
            existing.to_csv(
                OVERRIDES_PATH,
                index=False,
            )

    write_header = not OVERRIDES_PATH.exists() or OVERRIDES_PATH.stat().st_size == 0

    with OVERRIDES_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=OVERRIDE_COLUMNS,
        )

        if write_header:
            writer.writeheader()

        writer.writerow(correction)
