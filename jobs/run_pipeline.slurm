#!/bin/bash
# Submit from the repository root:
#   sbatch jobs/run_pipeline.slurm                       # full SwinMamba-Proto run
#   sbatch jobs/run_pipeline.slurm --model baseline      # extra args go to run_pipeline.py
#SBATCH --job-name=swinmamba_proto
#SBATCH --output=outputs/logs/%x_%j.log
#SBATCH --error=outputs/logs/%x_%j.err
#SBATCH --partition=gpuql
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=14-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=abhishek.darji@sjsu.edu

set -euo pipefail
mkdir -p outputs/logs

# Same software stack as the original runs (Python 3.11.7, PyTorch 2.6, CUDA 12.6)
source /fs/atipa/app/rl9.x/python3/3.11.7/bin/activate
module load nvhpc-hpcx-cuda12/24.11
module load ml/torch/2.6
module load cuda

export CUDA_HOME=/opt/ohpc/pub/apps/nvidia/nvhpc/24.11/Linux_x86_64/24.11/cuda/12.6
export HF_HUB_OFFLINE=1
export PYTHONPATH=~/local_packages:${PYTHONPATH:-}
# export XBD_ROOT=/path/to/xbd                 # defaults to ../xbd next to the repository
# export MAMBA_DIR=/path/to/mamba-main         # defaults to ./mamba-main

python run_pipeline.py "$@"
