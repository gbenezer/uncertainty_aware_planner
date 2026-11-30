"""Utility functions for Plotly visualization"""

from pathlib import Path
from typing import Union
import pandas as pd
import plotly.graph_objects as go
import uncertainty_aware_planner.data.helper_functions as help_fun
import uncertainty_aware_planner.evaluation.imputation_evaluation_helpers as ieh
import uncertainty_aware_planner.evaluation.error_metrics as em
import uncertainty_aware_planner.evaluation.uncertainty_metrics as um

# slideshow figure styling
BASE_FONT_SIZE = 18  # tick labels, legend entries, facet labels, annotations
AXIS_TITLE_FONT_SIZE = 22
LEGEND_TITLE_FONT_SIZE = 20


def apply_slide_style(fig, height: int | None = None):
    """Enlarge all text in a figure so it is legible in a slideshow."""
    fig.update_layout(
        font=dict(size=BASE_FONT_SIZE),
        legend=dict(
            font=dict(size=BASE_FONT_SIZE),
            title=dict(font=dict(size=LEGEND_TITLE_FONT_SIZE)),
        ),
        margin=dict(l=100, r=40, t=40, b=80),
        template="seaborn",
    )
    fig.update_xaxes(
        title_font=dict(size=AXIS_TITLE_FONT_SIZE),
        tickfont=dict(size=BASE_FONT_SIZE),
        tickangle=-45,
        tickformat="%Y-%m-%d",
    )
    fig.update_yaxes(
        title_font=dict(size=AXIS_TITLE_FONT_SIZE),
        tickfont=dict(size=BASE_FONT_SIZE),
    )
    # covers facet labels and hline annotations
    fig.update_annotations(font=dict(size=BASE_FONT_SIZE))
    if height is not None:
        fig.update_layout(height=height)
    return fig


def create_time_series_demand_figure(inference_df, store_id, product_id):

    fig = go.Figure()

    datetime = inference_df["datetime"]
    actual_demand = inference_df["actual_demand"]
    estimated_demand = inference_df["estimated_demand"]
    lower_quantile = inference_df["q025"]
    upper_quantile = inference_df["q975"]

    fig.add_trace(
        go.Scatter(
            x=datetime,
            y=actual_demand,
            name="Actual Demand",
            line=dict(color="black", width=4, dash="solid"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=datetime,
            y=estimated_demand,
            name="Estimated Demand",
            line=dict(color="black", width=4, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=datetime,
            y=lower_quantile,
            name="Lower Quantile (2.5%) Estimate",
            line=dict(color="black", width=4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=datetime,
            y=upper_quantile,
            name="Upper Quantile (97.5%) Estimate",
            line=dict(color="black", width=4, dash="dot"),
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Calibration Week Demand Time Series For Store {store_id}, Product {product_id}"
        ),
        xaxis=dict(title=dict(text="Datetime")),
        yaxis=dict(title=dict(text="Scaled Sales<br>Demand")),
    )
    return fig
