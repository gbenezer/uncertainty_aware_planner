#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --job-name=reconstruction_of_data
#SBATCH --mem=32GB
#SBATCH --ntasks=1
#SBATCH --output=experiments/gil/job_logs/reconstruction_of_data.%j.out
#SBATCH --error=experiments/gil/job_logs/reconstruction_of_data.%j.err

source .venv/bin/activate
python experiments/gil/data_imputation_script_llm_updated.py