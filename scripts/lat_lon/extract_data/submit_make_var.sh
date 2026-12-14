#!/bin/bash
#SBATCH --account=mcs_prime
#SBATCH --ntasks=1
#SBATCH --job-name=extract
#SBATCH --array=0-19
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=1
#SBATCH --partition=standard
#SBATCH --qos=high
#SBATCH --output=slurm/output/%x_%A_%a.out
#SBATCH --error=slurm/output/%x_%A_%a.err

[ $# -eq 4 ] || { echo "usage: $0 variable start end region"; exit 1; }
VAR="$1"; START="$2"; END="$3"; REGION="$4"
set --

source ~/miniforge3/bin/activate || exit 1
conda activate hk26_env || exit 1

cd "$SLURM_SUBMIT_DIR" || exit 1
python -u make_var.py --variable "$VAR" --start "$START" --end "$END" --region "$REGION"
