#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=group_summary
#SBATCH --mem=8GB
#SBATCH --ntasks=1
#SBATCH --output=experiments/gil/job_logs/group_summary.%j.out
#SBATCH --error=experiments/gil/job_logs/group_summary.%j.err

source .venv/bin/activate
python experiments/gil/group_summary_analysis.py