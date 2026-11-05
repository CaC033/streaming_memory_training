#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/full9b_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/full9b_%A_%a.err
P=$(printf '%02d' $SLURM_ARRAY_TASK_ID)
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
echo "part $P start $(date)"
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
python cache_frames.py data/parts/part_${P}_videos.json || exit 1
echo "cache done $(date)"
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib:$PYTHONPATH
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
python run_nonoracle_q35.py --qfile data/ec_count_q.jsonl --qids data/parts/part_${P}_qids.json --out results/nonoracle_9b_full --model $M --frames data/frames1fps || exit 2
echo "nonoracle done $(date)"
python run_oracle_gen.py --qfile data/ec_count_q.jsonl --qids data/parts/part_${P}_qids.json --out results/oracle_9b_full --model $M --frames data/frames1fps || exit 3
echo "oracle done $(date)"
python3 - <<'E'
import json, os
P = os.environ['SLURM_ARRAY_TASK_ID'].zfill(2); keep = set(json.load(open('data/parts/keep_cache_videos.json')))
for v in json.load(open(f'data/parts/part_{P}_videos.json')):
    if v in keep: continue
    for ext in ['.npy', '.json']:
        p = f'data/frames1fps/{v}{ext}'
        if os.path.exists(p): os.remove(p)
print('removed new frame caches for part', P)
E
echo "part $P end $(date)"

