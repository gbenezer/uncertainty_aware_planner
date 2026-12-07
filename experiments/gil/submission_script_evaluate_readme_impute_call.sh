#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=readme_impute
#SBATCH --mem=32GB
#SBATCH --ntasks=1
#SBATCH --output=experiments/gil/job_logs/readme_impute.%j.out
#SBATCH --error=experiments/gil/job_logs/readme_impute.%j.err

uv run python -m uncertainty_aware_planner.pipeline.impute \
        --config configs/imputation_models/dlinear_imputation_quantile_median.yaml \
        --seed 86400