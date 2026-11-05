#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/zoom3_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/zoom3_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton
ACT='module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"'
eval "$ACT"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
python cache_zoom3.py || exit 1
eval "$ACT"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python run_zoom3.py || exit 2
rm -f data/zoom3/*.npy data/zoom3/*.json; echo removed caches

