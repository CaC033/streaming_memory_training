#!/bin/bash
#SBATCH --account=punim2888
#SBATCH --job-name=ovo_c0c1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:59:00
#SBATCH --array=3
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/ovo48_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/ovo48_%A_%a.err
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
mkdir -p results_ovo
IDS=$(python3 -c "import json;L=[json.loads(l)['id'] for l in open('data/ovo_epm40.jsonl') if l.strip()];print(','.join(map(str,L[$SLURM_ARRAY_TASK_ID::4])))")
python toy_run.py --mode ovo --ckpt $ROOT/models/StreamTTT-4B --questions data/ovo_epm40.jsonl --video_dir data/ovo_chunked \
  --uids $IDS --conds C0,C1,C1g --pixels 256 --window_duration 48 --fps 2 --max_frames 10240 --ctx 4096 \
  --out results_ovo/ovo_part$SLURM_ARRAY_TASK_ID.jsonl
echo OVO_END
