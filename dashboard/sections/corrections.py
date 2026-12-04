from datetime import UTC, datetime

import pandas as pd
import streamlit as st
from overrides import load_overrides, save_override


# Corrections tab
def render_corrections(filtered, store_id, product_id):
    st.subheader("Manual Demand Corrections")

    st.caption(
        "Review and correct daily demand values. "
        "All changes are recorded with the editor's name, "
        "reason, and timestamp."
    )

    # Load corrections
    try:
        overrides = load_overrides()
    except (
        OSError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        st.error(f"Could not load corrections: {error}")
        st.stop()

    # Get available dates
    available_dates = filtered["date"].dt.date.dropna().drop_duplicates().tolist()

    if not available_dates:
        st.warning("No dates are available for correction.")
        return

    # Get selected date from demand chart
    target_date = st.session_state.pop(
        "correction_target_date",
        None,
    )

    select_key = f"correction_date_{store_id}_{product_id}"

    if target_date:
        target_date = pd.to_datetime(
            target_date,
            errors="coerce",
        )

        if pd.notna(target_date):
            target_date = target_date.date()

            if target_date in available_dates:
                st.session_state[select_key] = target_date

    # Select correction date
    selected_date = st.selectbox(
        "Select Date",
        available_dates,
        format_func=lambda date: date.strftime("%B %d, %Y"),
        key=select_key,
    )

    selected_row = filtered[filtered["date"].dt.date == selected_date].iloc[0]

    original_demand = float(selected_row["demand_total"])

    # Find existing corrections
    product_overrides = overrides[
        (overrides["store_id"] == str(store_id))
        & (overrides["product_id"] == str(product_id))
    ].copy()

    previous_corrections = product_overrides[
        product_overrides["date"] == selected_date.isoformat()
    ]

    # Determine correction status
    if previous_corrections.empty:
        current_demand = original_demand
        already_corrected = False

    else:
        latest_correction = previous_corrections.iloc[-1]

        if pd.notna(latest_correction["new_value"]):
            current_demand = float(latest_correction["new_value"])
        else:
            current_demand = original_demand

        already_corrected = bool(latest_correction["corrected"])

    # Display correction status
    if already_corrected:
        st.success("Corrected: This record has a saved manual correction.")
    else:
        st.info(
            "Not corrected: No confirmed manual correction is recorded for this date."
        )

    # Display demand values
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Original Demand (Scaled)",
            f"{original_demand:.2f}",
        )

    with col2:
        st.metric(
            "Current Corrected Demand",
            f"{current_demand:.2f}",
        )

    # Correction form
    st.markdown("#### Edit Demand Record")

    with st.form(f"demand_override_form_{store_id}_{product_id}_{selected_date}"):
        editor_name = st.text_input(
            "Edited By",
            placeholder="Enter your full name",
            help="Name of the person making this correction.",
        )

        corrected_demand = st.number_input(
            "Corrected Demand (Scaled)",
            min_value=0.0,
            value=current_demand,
            step=0.1,
            format="%.3f",
        )

        is_corrected = st.checkbox(
            "Mark this record as corrected",
            value=already_corrected,
            help=("Confirm that the demand record has been manually corrected."),
        )

        reason = st.text_area(
            "Reason for Correction",
            placeholder=("Example: Stockout was incorrectly recorded as in stock."),
        )

        save = st.form_submit_button(
            "Save Correction",
            type="primary",
            use_container_width=True,
        )

    # Save correction
    if save:
        if not editor_name.strip():
            st.error("Please enter the name of the person making this correction.")

        elif not is_corrected:
            st.warning("Please check 'Mark this record as corrected' before saving.")

        elif not reason.strip():
            st.error("Please provide a reason for the correction.")

        elif abs(corrected_demand - current_demand) < 1e-9 and already_corrected:
            st.warning(
                "This record is already corrected and the demand value is unchanged."
            )

        else:
            correction = {
                "timestamp": datetime.now(UTC).isoformat(),
                "store_id": str(store_id),
                "product_id": str(product_id),
                "date": selected_date.isoformat(),
                "old_value": current_demand,
                "new_value": corrected_demand,
                "corrected": True,
                "editor_name": editor_name.strip(),
                "reason": reason.strip(),
            }

            try:
                save_override(correction)

                st.success("Correction saved successfully!")

                st.rerun()

            except OSError as error:
                st.error(f"Could not save correction: {error}")

    # Correction history
    st.divider()
    st.subheader("Correction History")

    if product_overrides.empty:
        st.info("No corrections recorded for this product.")

    else:
        history = product_overrides[
            [
                "date",
                "old_value",
                "new_value",
                "corrected",
                "editor_name",
                "reason",
                "timestamp",
            ]
        ].copy()

        history = history.sort_values(
            "timestamp",
            ascending=False,
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True,
            column_config={
                "date": "Date",
                "old_value": st.column_config.NumberColumn(
                    "Previous Value",
                    format="%.3f",
                ),
                "new_value": st.column_config.NumberColumn(
                    "Corrected Value",
                    format="%.3f",
                ),
                "corrected": st.column_config.CheckboxColumn(
                    "Corrected",
                ),
                "editor_name": st.column_config.TextColumn(
                    "Edited By",
                ),
                "reason": "Reason",
                "timestamp": "Saved At (UTC)",
            },
        )

    st.info(
        "Corrections are stored in planner_edits.csv. "
        "The original Parquet data remains unchanged. "
        "The forecasting pipeline must apply saved "
        "corrections in a future run; models are "
        "not automatically retrained."
    )
