#!/bin/bash 
#SBATCH --account=mcs_prime
#SBATCH --ntasks=1
#SBATCH --job-name=regrid_model_precip
#SBATCH --array=0-4
#SBATCH --time=01:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=1
#SBATCH --partition=standard
#SBATCH --qos=high
#SBATCH --output=slurm/output/%x_%A_%a.out
#SBATCH --error=slurm/output/%x_%A_%a.err

[ $# -eq 3 ] || { echo "usage: $0 start end region; got $# args: $*"; exit 1; }
START="$1"; END="$2"; REGION="$3"
set --

source ~/miniforge3/bin/activate || exit 1
conda activate hk26_env || exit 1

cd "$SLURM_SUBMIT_DIR" || exit 1
which cdo || exit 1
python -u cdo_regrid_models.py --start "$START" --end "$END" --region "$REGION"