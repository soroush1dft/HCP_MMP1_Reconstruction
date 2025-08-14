#!/bin/bash
#SBATCH --job-name=07_Memnet_score
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --partition=normal

#SBATCH --output=logs/memnet_score/memnet_score_%j.out
#SBATCH --error=logs/memnet_score/memnet_score_%j.err

#SBATCH --mail-user=daftaris@staff.uni-marburg.de
#SBATCH --mail-type=END,FAIL

#SBATCH --chdir=/home/buschhua/Soroush_Projects/03_HumanConnectomProject/logs/

# ========== Setup ==========

set -euo pipefail
echo "==== Job started on $(hostname) at $(date) ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "Running script: 07_Memnet_results.py"

# Load Conda
module purge
module load miniconda
source $CONDA_ROOT/bin/activate videomae_env_soroush
echo "Conda environment 'videomae_env_soroush' activated"

# ========== Run Python Script ==========

python -u 07_Memnet_results.py "$@" | tee "../logs/memnet_score/memnet_score_${SLURM_JOB_ID}.debug.log"

echo "==== Job finished at $(date) ===="
