from pathlib import Path
import pandas as pd
import plotly.express as px
from uncertainty_aware_planner.utils.constants import LAGS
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
    "n_picp": "Prediction Interval Coverage Percent<br>Sample Size",
    "mpiw": "Mean Prediction<br>Interval Width",
    "n_mpiw": "Mean Prediction Interval Width<br>Sample Size",
    "median_piw": "Median Prediction<br>Interval Width",
    "std_piw": "Standard Deviation of<br>Prediction Interval Width",
}
UNCERTAINTY_XY_TUPLES = [
    ("n_picp", "picp"),
    ("n_picp", "coverage_gap"),
    ("n_mpiw", "mpiw"),
    ("n_mpiw", "median_piw"),
    ("n_mpiw", "std_piw"),
]
LAG_MAP = {
    1: "1 Hour",
    24: "1 Day",
    168: "1 Week",
}
SCATTERPLOT_MARKER_OPACITY = 0.15
VIOLIN_POINTS = "suspectedoutliers"
LABEL_MAP = {"store_id": "Store ID", "product_id": "Product ID"}
HOVER_DATA_COLUMNS = [key for key in LABEL_MAP.keys()]
LABEL_MAP.update(
    {
        "model_type": "Model Type",
        "num_quantiles": "Number of<br>Estimated Quantiles",
    }
)

group_mase_df = pd.read_csv(GROUP_MASE_FILE)
group_uncertainty_df = pd.read_csv(GROUP_UNCERTAINTY_FILE)
# print(group_mase_df.columns)
# print(group_uncertainty_df.columns)

# filtration
group_mase_df = group_mase_df[group_mase_df["partition"] == "overall"].drop(
    columns="partition"
)
group_uncertainty_df = group_uncertainty_df[
    group_uncertainty_df["partition"] == "overall"
].drop(columns="partition")

# model type processing
model_types = sorted(
    set(group_mase_df["model_type"].dropna())
    | set(group_uncertainty_df["model_type"].dropna())
)

model_type_map = {k: " ".join(k.split("_")[::2]) for k in model_types}

model_type_categories = [model_type_map[k] for k in model_types]

for df in (group_mase_df, group_uncertainty_df):
    df["model_type"] = (
        df["model_type"]
        .map(model_type_map)
        .astype(
            pd.CategoricalDtype(
                categories=model_type_categories,
                ordered=True,
            )
        )
    )

# number quantile processing
group_mase_df["num_quantiles"] = (
    group_mase_df["num_quantiles"].fillna(1).astype(int).astype("category")
)
group_uncertainty_df["num_quantiles"] = (
    group_uncertainty_df["num_quantiles"].fillna(1).astype(int).astype("category")
)

# violin plots for uncertainty metrics
for key, value in UNCERTAINTY_DATA_FIGURE_MAP.items():
    figure_label_map = LABEL_MAP.copy()
    figure_label_map.update({key: value})
    fig = apply_slide_style(
        px.violin(
            group_uncertainty_df,
            x="model_type",
            y=key,
            box=True,
            points=VIOLIN_POINTS,
            color="num_quantiles",
            hover_data=HOVER_DATA_COLUMNS,
            labels=figure_label_map,
            category_orders={"num_quantiles": [1, 2, 3]},
            template="seaborn",
        )
    )
    file_name = f"groupwise_{key}_violin_plot_overall.html"
    file_path = FIGURE_DIR / file_name
    fig.write_html(file_path)

# scatter plots for uncertainty metrics
for xy_tuple in UNCERTAINTY_XY_TUPLES:
    x_var, y_var = xy_tuple
    figure_label_map = LABEL_MAP.copy()
    figure_label_map.update(
        {
            x_var: UNCERTAINTY_DATA_FIGURE_MAP[x_var],
            y_var: UNCERTAINTY_DATA_FIGURE_MAP[y_var],
        }
    )
    fig = apply_slide_style(
        px.scatter(
            group_uncertainty_df,
            x=x_var,
            y=y_var,
            color="num_quantiles",
            symbol="model_type",
            opacity=SCATTERPLOT_MARKER_OPACITY,
            hover_data=HOVER_DATA_COLUMNS,
            labels=figure_label_map,
            category_orders={"num_quantiles": [1, 2, 3]},
            template="seaborn",
        )
    )
    file_name = f"groupwise_{x_var}_{y_var}_scatterplot_overall.html"
    file_path = FIGURE_DIR / file_name
    fig.write_html(file_path)

for lag in LAGS:
    # filtering down to the appropriate lag value and
    # creating the suffix
    current_subdf = group_mase_df[group_mase_df["lag"] == lag]
    label_suffix = LAG_MAP.get(lag, "")

    # mase violin plot
    mase_label = "Mean Absolute<br>Scaled Error<br>" + label_suffix
    figure_label_map = LABEL_MAP.copy()
    figure_label_map.update({"mase": mase_label})
    fig = apply_slide_style(
        px.violin(
            current_subdf,
            x="model_type",
            y="mase",
            box=True,
            points=VIOLIN_POINTS,
            color="num_quantiles",
            hover_data=HOVER_DATA_COLUMNS,
            labels=figure_label_map,
            category_orders={"num_quantiles": [1, 2, 3]},
            template="seaborn",
        )
    )
    file_name = f"groupwise_mase_{lag}hr_violin_plot_overall.html"
    file_path = FIGURE_DIR / file_name
    fig.write_html(file_path)

    # sample size for MASE
    mase_n_label = "Mean Absolute Scaled Error<br>Sample Size, " + label_suffix
    figure_label_map = LABEL_MAP.copy()
    figure_label_map.update({"n": mase_n_label})
    fig = apply_slide_style(
        px.violin(
            current_subdf,
            x="model_type",
            y="n",
            box=True,
            points=VIOLIN_POINTS,
            color="num_quantiles",
            hover_data=HOVER_DATA_COLUMNS,
            labels=figure_label_map,
            category_orders={"num_quantiles": [1, 2, 3]},
            template="seaborn",
        )
    )
    file_name = f"groupwise_mase_n_{lag}hr_violin_plot_overall.html"
    file_path = FIGURE_DIR / file_name
    fig.write_html(file_path)

    # scatter plot for association between sample size and MASE
    figure_label_map = LABEL_MAP.copy()
    figure_label_map.update({"mase": mase_label, "n": mase_n_label})
    fig = apply_slide_style(
        px.scatter(
            current_subdf,
            x="n",
            y="mase",
            color="num_quantiles",
            symbol="model_type",
            opacity=SCATTERPLOT_MARKER_OPACITY,
            hover_data=HOVER_DATA_COLUMNS,
            labels=figure_label_map,
            category_orders={"num_quantiles": [1, 2, 3]},
            template="seaborn",
        )
    )
    file_name = f"groupwise_mase_n_{lag}hr_scatterplot_overall.html"
    file_path = FIGURE_DIR / file_name
    fig.write_html(file_path)
