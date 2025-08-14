#!/bin/bash
#SBATCH --job-name=08_pixel_corr
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --partition=normal

#SBATCH --output=logs/pixel_corr/pixel_corr_%j.out
#SBATCH --error=logs/pixel_corr/pixel_corr_%j.err

#SBATCH --mail-user=daftaris@staff.uni-marburg.de
#SBATCH --mail-type=END,FAIL

#SBATCH --chdir=/home/buschhua/Soroush_Projects/03_HumanConnectomProject/logs/

# ========== Setup ==========

set -euo pipefail
echo "==== Job started on $(hostname) at $(date) ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "Running script: 08_pixel_corr.py"

# Load Conda
module purge
module load miniconda
source $CONDA_ROOT/bin/activate videomae_env_soroush
echo "Conda environment 'videomae_env_soroush' activated"

# ========== Run Python Script ==========

python -u 08_pixel_corr.py "$@" | tee "../logs/pixel_corr/pixel_corr_${SLURM_JOB_ID}.debug.log"

echo "==== Job finished at $(date) ===="
