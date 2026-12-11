#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=00:30:00
#SBATCH --output=/work/cs-433/abdelwah/brainage/visualize_batch.%j.log
cd /work/cs-433/abdelwah/brainage
uv run python scripts/visualize_batch.py --out batch.png "channels=[R1,MT,R2s,MPRAGE]" data.data_dir=/scratch/abdelwah/brainage/data/BALANCED_350_AGE_40_80
