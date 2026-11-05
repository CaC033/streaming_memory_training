#!/bin/bash
#SBATCH --job-name=imem_p1_extract
#SBATCH --partition=deeplearn
#SBATCH --account=punim2888
#SBATCH --qos=gpgpudeeplearn
#SBATCH --constraint=dlg5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/logs/p1_extract_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/logs/p1_extract_%A_%a.err
set -euo pipefail
module purge
module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs
eval "$(conda shell.bash hook)"
source /apps/easybuild-2022/easybuild/software/Core/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export HF_HUB_CACHE=/data/gpfs/projects/punim2888/models
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python experiments/pilot_locomo/extract.py
