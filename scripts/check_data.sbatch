#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/work/cs-433/abdelwah/brainage/check_data.%j.log
cd /work/cs-433/abdelwah/brainage
uv run python scripts/check_data.py /scratch/abdelwah/brainage/data/BALANCED_350_AGE_40_80 --out /work/cs-433/abdelwah/brainage/bad_subjects.csv
