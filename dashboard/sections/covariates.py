import calendar

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# Calculate date label spacing
def get_date_ticks(start_date, end_date):
    days = pd.date_range(
        start_date,
        end_date,
        freq="D",
    )

    total_days = len(days)

    if total_days <= 31:
        interval = 1
    elif total_days <= 90:
        interval = 3
    elif total_days <= 180:
        interval = 7
    else:
        interval = 14

    display_days = days[::interval]

    return display_days


# Shared line-chart layout
def line_chart(
    data,
    column,
    title,
    unit,
    color,
    percent=False,
):
    series = data[["date", column]].dropna().sort_values("date")

    if series.empty:
        st.info(f"No {title.lower()} data is available for this period.")
        return

    # Create chart
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=series["date"],
            y=series[column],
            mode="lines+markers",
            name=title,
            line={
                "color": color,
                "width": 2.5,
            },
            marker={
                "size": 5,
            },
            hovertemplate=(
                "%{x|%b %d, %Y}<br>" + title + ": %{y:.1f}" + unit + "<extra></extra>"
            ),
        )
    )

    # Calculate dynamic date labels
    display_days = get_date_ticks(
        data["date"].min(),
        data["date"].max(),
    )

    # Chart appearance
    fig.update_layout(
        height=350,
        margin={
            "l": 20,
            "r": 15,
            "t": 12,
            "b": 75,
        },
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        yaxis_title=f"{title} ({unit})",
        font={
            "color": "#475569",
            "size": 12,
        },
        hovermode="x unified",
    )

    # Dynamic date axis
    fig.update_xaxes(
        tickmode="array",
        tickvals=display_days,
        ticktext=[day.strftime("%d %b") for day in display_days],
        tickangle=-45,
        tickfont={
            "size": 10,
        },
        showgrid=False,
    )

    # Value axis
    fig.update_yaxes(
        gridcolor="#E9EEF5",
        zeroline=False,
    )

    if percent:
        fig.update_yaxes(
            range=[0, 100],
            ticksuffix="%",
        )

    # Display chart
    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# Calendar styles
def calendar_styles():
    st.markdown(
        """
        <style>
        .event-calendar {
            border: 1px solid #e3eaf2;
            background: #fff;
            border-radius: 16px;
            padding: 15px;
            box-shadow: 0 6px 20px rgba(20,35,60,.04);
            margin: 6px 0 12px;
        }

        .event-calendar h4 {
            margin: 0 0 12px;
            color: #263752;
            font-size: 16px;
        }

        .event-calendar table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 4px;
            table-layout: fixed;
        }

        .event-calendar th {
            color: #8793a8;
            font-size: 11px;
            text-align: center;
            padding: 5px 0;
        }

        .event-calendar td {
            height: 40px;
            text-align: center;
            border-radius: 8px;
            font-size: 12px;
            color: #617188;
        }

        .event-calendar td.off {
            background: #f4f6fa;
            color: #c3cbd6;
        }

        .event-calendar td.outside {
            opacity: .32;
        }

        .event-calendar td.holiday {
            background: #fff0cc;
            color: #8a5100;
            font-weight: 800;
            border: 1px solid #f7c46d;
        }

        .event-calendar td.activity {
            background: #e8efff;
            color: #214fbc;
            font-weight: 800;
            border: 1px solid #93b2ff;
        }

        .event-calendar .key {
            font-size: 12px;
            color: #6b7990;
            margin-top: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# Build one month with highlighted event dates
def event_calendar(
    year,
    month,
    event_days,
    kind,
    start,
    end,
):
    weeks = calendar.Calendar(firstweekday=0).monthdatescalendar(year, month)

    rows = []

    for week in weeks:
        cells = []

        for day in week:
            if day.month != month:
                cells.append('<td class="off"></td>')

            else:
                classes = []

                if day < start or day > end:
                    classes.append("outside")

                elif day in event_days:
                    classes.append(kind)

                class_attr = " ".join(classes)

                cells.append(f'<td class="{class_attr}">{day.day}</td>')

        rows.append("<tr>" + "".join(cells) + "</tr>")

    # Calendar labels
    title = "Holidays" if kind == "holiday" else "Activities"

    legend = "Flagged holiday" if kind == "holiday" else "Flagged activity"

    weekday_labels = [
        "Mon",
        "Tue",
        "Wed",
        "Thu",
        "Fri",
        "Sat",
        "Sun",
    ]

    return (
        '<div class="event-calendar">'
        f"<h4>{title} · "
        f"{calendar.month_name[month]} {year}</h4>"
        "<table><thead><tr>"
        + "".join(f"<th>{label}</th>" for label in weekday_labels)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + (
            '<div class="key">'
            f"Highlighted days = {legend}. "
            "Faded days are outside the selected window."
            "</div>"
        )
        + "</div>"
    )


# Covariates page
def render_covariates(filtered):
    st.subheader("Factors Affecting Demand")

    st.caption(
        "Pricing, weather, and calendar signals "
        "for the selected product and date window."
    )

    # Prepare data
    data = filtered.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    ).dt.normalize()

    data = data.dropna(subset=["date"]).sort_values("date")

    if data.empty:
        st.info("No covariate records exist for this date window.")
        return

    # Discount history
    st.markdown("### Discount History")

    st.caption(
        "Dataset discount values shown on a "
        "percentage scale; confirm their "
        "pricing interpretation."
    )

    data["discount_percent"] = (
        pd.to_numeric(
            data["discount"],
            errors="coerce",
        )
        * 100
    )

    line_chart(
        data,
        "discount_percent",
        "Discount Value",
        "%",
        "#0D9488",
        percent=True,
    )

    st.divider()

    # Temperature history
    st.markdown("### Temperature History")

    st.caption(
        "Daily average temperature. Celsius is "
        "assumed, not confirmed by the dataset "
        "documentation."
    )

    data["temperature"] = pd.to_numeric(
        data["avg_temperature"],
        errors="coerce",
    )

    line_chart(
        data,
        "temperature",
        "Temperature",
        "°C",
        "#EA8A35",
    )

    st.divider()

    # Humidity history
    st.markdown("### Humidity History")

    st.caption(
        "Average relative humidity; higher "
        "percentages indicate more moisture "
        "in the air."
    )

    data["humidity_percent"] = pd.to_numeric(
        data["avg_humidity"],
        errors="coerce",
    )

    # Convert fractional humidity to percentage
    non_null_humidity = data["humidity_percent"].dropna()

    if not non_null_humidity.empty and non_null_humidity.between(0, 1).all():
        data["humidity_percent"] *= 100

    line_chart(
        data,
        "humidity_percent",
        "Relative Humidity",
        "%",
        "#6366F1",
        percent=True,
    )

    st.divider()

    # Holiday and activity calendars
    st.markdown("### Holidays & Activities")

    st.caption(
        "Two separate calendars highlight days "
        "marked in the dataset. Flags do not "
        "identify specific event names."
    )

    # Prepare event flags
    data["holiday_flag"] = pd.to_numeric(
        data["holiday_flag"],
        errors="coerce",
    ).fillna(0)

    data["activity_flag"] = pd.to_numeric(
        data["activity_flag"],
        errors="coerce",
    ).fillna(0)

    holiday_days = set(
        data.loc[
            data["holiday_flag"].eq(1),
            "date",
        ].dt.date
    )

    activity_days = set(
        data.loc[
            data["activity_flag"].eq(1),
            "date",
        ].dt.date
    )

    # Event summary
    col_holiday, col_activity = st.columns(
        2,
        gap="medium",
    )

    with col_holiday:
        st.metric(
            "Holiday-Flagged Days",
            len(holiday_days),
        )

    with col_activity:
        st.metric(
            "Activity-Flagged Days",
            len(activity_days),
        )

    # Get months within selected date window
    months = pd.period_range(
        data["date"].min(),
        data["date"].max(),
        freq="M",
    )

    month_options = list(months)

    # Keep month selection valid after date changes
    if st.session_state.get("covariate_calendar_month") not in month_options:
        st.session_state["covariate_calendar_month"] = month_options[-1]

    selected_month = st.selectbox(
        "Calendar Month",
        options=month_options,
        format_func=lambda value: value.strftime("%B %Y"),
        key="covariate_calendar_month",
    )

    # Calendar date bounds
    year = selected_month.year
    month = selected_month.month

    min_day = data["date"].min().date()
    max_day = data["date"].max().date()

    calendar_styles()

    # Holiday calendar
    with col_holiday:
        st.markdown(
            event_calendar(
                year,
                month,
                holiday_days,
                "holiday",
                min_day,
                max_day,
            ),
            unsafe_allow_html=True,
        )

    # Activity calendar
    with col_activity:
        st.markdown(
            event_calendar(
                year,
                month,
                activity_days,
                "activity",
                min_day,
                max_day,
            ),
            unsafe_allow_html=True,
        )

    st.caption(
        "Counts cover the entire selected data "
        "window; the calendars show one selected "
        "month. Days without highlights have "
        "no recorded flag."
    )
