#!/bin/bash
#SBATCH --job-name=02_vdvae_extract_features_job
#SBATCH --ntasks=1
#SBATCH --output=logs/prep_data_%j.out
#SBATCH --error=logs/prep_data_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --partition=normal
#SBATCH --chdir=/home/buschhua/Soroush_Projects/03_HumanConnectomProject/logs/

# Fail on errors and undefined variables
set -euo pipefail

# Debugging output
echo "==== Job started on $(hostname) at $(date) ===="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"
echo "SLURM_CPUS_PER_TASK: $SLURM_CPUS_PER_TASK"
echo "SLURM_MEM_PER_NODE: $SLURM_MEM_PER_NODE"
echo "SLURM_NTASKS: $SLURM_NTASKS"

# Load Conda properly
module purge
module load miniconda
echo "Loaded miniconda"

# Initialize conda
source $CONDA_ROOT/bin/activate videomae_env_soroush



# Execute Python script with proper argument passing
echo "Starting 02_vdvae_extract_features.py with arguments: $@"
python -u 02_vdvae_extract_features.py "$@" | tee "/home/buschhua/Soroush_Projects/03_HumanConnectomProject/logs/vdvae_extract_features/vdvae_extract_features${SLURM_JOB_ID}.debug.log"

echo "==== Job finished at $(date) ===="