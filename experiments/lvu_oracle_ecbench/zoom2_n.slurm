#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-l40s-preempt,gpu-a100-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/zoom2n_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/zoom2n_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton
if [ ! -f results/lvb_howmany_zoom_dense.json ]; then
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
python cache_zoom2.py || exit 1
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python run_zoom2.py || exit 2
rm -f data/zoom2/*.npy data/zoom2/*.json; echo removed caches
fi
