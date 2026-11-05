#!/bin/bash
#SBATCH --account=punim2888
#SBATCH --job-name=salsmoke
#SBATCH --partition=gpu-a100-preempt,gpu-l40s-preempt,gpu-l40s,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_salmonn_s/logs/salsmoke_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_salmonn_s/logs/salsmoke_%A_%a.err
R=/data/gpfs/projects/punim2888/InteractionMEM-TTT
source $R/envs/salmonn/bin/activate
export TOKENIZERS_PARALLELISM=false SAL_ROOT=$R/third_party/SALMONN-S PYTHONUNBUFFERED=1
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_salmonn_s
nvidia-smi --query-gpu=name,memory.total --format=csv
python sal_run.py --base $R/models/video_SALMONN_S/base --lora $R/models/video_SALMONN_S/video_salmonn_s_ttt_lora \
  --data data/elvim_sub20_abs.json --limit 1 --workers 1 --out results/smoke.jsonl
echo SAL_DONE
