import pandas as pd
import streamlit as st


# Load model output
@st.cache_data(show_spinner=False)
def load_model_output(path, modified_time):
    data = pd.read_csv(
        path,
        dtype={
            "store_id": str,
            "product_id": str,
        },
    )

    return data


# Filter selected model output
def get_model_output(path, required_columns, store_id, product_id):
    if not path.exists():
        return None, "Model output file is not available yet."

    try:
        data = load_model_output(
            str(path),
            path.stat().st_mtime_ns,
        )

        missing = [column for column in required_columns if column not in data.columns]

        if missing:
            return None, ("Model output is missing columns: " + ", ".join(missing))

        data = data[
            (data["store_id"] == str(store_id))
            & (data["product_id"] == str(product_id))
        ].copy()

        if data.empty:
            return None, (
                "No model predictions are available for this store and product."
            )

        return data, None

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError,
    ) as error:
        return None, f"Could not read model output: {error}"
