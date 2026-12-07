#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=forecasting_reconstructed_42_20_epochs
#SBATCH --mem=16GB
#SBATCH --ntasks=1
#SBATCH --output=experiments/gil/job_logs/forecasting_reconstructed_42_20_epochs.%j.out
#SBATCH --error=experiments/gil/job_logs/forecasting_reconstructed_42_20_epochs.%j.err

uv run python -m uncertainty_aware_planner.pipeline.forecast \
    --config configs/forecasting_models/dlinear_forecasting_quantile_ma15_20_epochs.yaml \
    --demand-daily data/processed/demand_daily/imp-dlinear-quantile-42.parquet --seed 42