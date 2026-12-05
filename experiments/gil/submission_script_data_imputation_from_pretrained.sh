#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=reconstruction_of_data_from_pretrained
#SBATCH --mem=8GB
#SBATCH --ntasks=1
#SBATCH --output=experiments/gil/job_logs/reconstruction_of_data_from_pretrained.%j.out
#SBATCH --error=experiments/gil/job_logs/reconstruction_of_data_from_pretrained.%j.err

source .venv/bin/activate
python experiments/gil/data_imputation_script.py