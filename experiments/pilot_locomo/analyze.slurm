#!/bin/bash
#SBATCH --job-name=imem_p1_analyze
#SBATCH --partition=sapphire
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/logs/p1_analyze_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/logs/p1_analyze_%j.err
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
export OMP_NUM_THREADS=16
python experiments/pilot_locomo/analyze.py
