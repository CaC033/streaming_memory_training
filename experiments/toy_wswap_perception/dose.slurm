#!/bin/bash
#SBATCH --account=punim2888
#SBATCH --job-name=wdose
#SBATCH --partition=gpu-a100-preempt,gpu-l40s-preempt,gpu-l40s,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --array=0-15
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_wswap_perception/logs/wdose_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_wswap_perception/logs/wdose_%A_%a.err
EXP=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_wswap_perception
ROOT=/data/gpfs/projects/punim2888/InteractionMEM-TTT
module purge; module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs
eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
export CUDA_HOME=$CONDA_PREFIX TOKENIZERS_PARALLELISM=false STT_ROOT=$ROOT/third_party/StreamTTT
cd $EXP
nvidia-smi --query-gpu=name,memory.total --format=csv
python swap_run.py --ckpt $ROOT/models/StreamTTT-4B --pairs data/all_pairs.jsonl --video_dir data/videos \
  --tail_video $ROOT/experiments/toy_streamttt_lvbench/data/videos_2fps/aJI8XTa_DII.mp4 --tail_start 600 --tail_len 30 \
  --doses 4,16 --part $SLURM_ARRAY_TASK_ID --nparts 16 --out results/dose_part$SLURM_ARRAY_TASK_ID.jsonl
echo SWAP_DONE
