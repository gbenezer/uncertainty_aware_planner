from pathlib import Path
import pandas as pd
import plotly.express as px
from uncertainty_aware_planner.utils.plotly_utils import apply_slide_style

BASE_CLUSTER_PATH = (
    Path("results") / "imputation" / "pretrained_model_eval" / "summaries"
)
GROUP_MASE_FILE = BASE_CLUSTER_PATH / "mase_summary.csv"
GROUP_UNCERTAINTY_FILE = BASE_CLUSTER_PATH / "uncertainty_summary.csv"
FIGURE_DIR = (
    Path("results")
    / "imputation"
    / "pretrained_model_eval"
    / "figures"
    / "group_analysis"
)
UNCERTAINTY_DATA_FIGURE_MAP = {
    "picp": "Prediction Interval<br>Coverage Percent",
    "coverage_gap": "Prediction Interval<br>Coverage Gap",
    "n_picp": "Prediction Interval<br>Coverage Percent<br>Sample Size",
    "mpiw": "Mean Prediction<br>Interval Width",
    "n_mpiw": "Mean Prediction<br>Interval Width<br>Sample Size",
    "median_piw": "Median Prediction<br>Interval Width",
    "std_piw": "Standard Deviation of<br>Prediction Interval Width",
}

# group_mase_df = pd.read_csv(GROUP_MASE_FILE) # needs to be generated first
group_uncertainty_df = pd.read_csv(GROUP_UNCERTAINTY_FILE)
print(group_uncertainty_df.head())
print(group_uncertainty_df.columns)

for key, value in UNCERTAINTY_DATA_FIGURE_MAP.items():
    fig = apply_slide_style(px.violin(
        group_uncertainty_df,
        x="model_type",
        y=key,
        box=True,
        points="all",
        color="num_quantiles",
        facet_col="partition",
        labels={
            key: value,
            "model_type": "Model Type",
            "num_quantiles": "Number of<br>Estimated Quantiles",
        },
        category_orders={"num_quantiles": [1, 2, 3]},
        template="seaborn",
    ))
    file_name = f"groupwise_{key}_violin_plot.html"
    file_path = FIGURE_DIR / file_name
    fig.write_html(file_path)
