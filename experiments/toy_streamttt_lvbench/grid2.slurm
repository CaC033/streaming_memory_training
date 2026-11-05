#!/bin/bash
#SBATCH --account=punim2888
#SBATCH --job-name=sttt_grid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:59:00
#SBATCH --array=0-8
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/grid2_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/grid2_%A_%a.err
EXP=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench
ROOT=/data/gpfs/projects/punim2888/InteractionMEM-TTT
module purge; module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs
eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
export CUDA_HOME=$CONDA_PREFIX TOKENIZERS_PARALLELISM=false STT_ROOT=$ROOT/third_party/StreamTTT
cd $EXP
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p results_ctrl; read QID D OUT <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" grid_tasks2.txt)"
echo "TASK uid=$QID d=$D"
python toy_run.py --mode grid --ckpt $ROOT/models/StreamTTT-4B --questions data/questions.jsonl \
  --video_dir data/videos_2fps --uids $QID --distances $D --max_window_frames 192 --out $OUT
echo GRID_END
