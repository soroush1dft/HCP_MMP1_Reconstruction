#!/bin/bash
#SBATCH --job-name=00_save_original_images
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus=0
#SBATCH --time=01:00:00
#SBATCH --partition=normal

#SBATCH --output=logs/save_original_images/save_original_images_%j.out
#SBATCH --error=logs/save_original_images/save_original_images_%j.err

#SBATCH --mail-user=daftaris@staff.uni-marburg.de
#SBATCH --mail-type=END,FAIL

#SBATCH --chdir=/home/buschhua/Soroush_Projects/03_HumanConnectomProject/logs/

# ========== Setup ==========

set -euo pipefail
echo "==== Job started on $(hostname) at $(date) ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "Running script: 00_save_original_images.py"

# Load Conda
module purge
module load miniconda
source $CONDA_ROOT/bin/activate videomae_env_soroush
echo "Conda environment 'videomae_env_soroush' activated"

# ========== Run Python Script ==========

python -u 00_save_original_images.py "$@" | tee "../logs/save_original_images/save_original_images_${SLURM_JOB_ID}.debug.log"

echo "==== Job finished at $(date) ===="
