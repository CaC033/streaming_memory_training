#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p cascade,sapphire
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/dl_q3o_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/dl_q3o_%j.err
export HF_HUB_ENABLE_HF_TRANSFER=0
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3-Omni-30B-A3B-Instruct', local_dir='/data/gpfs/projects/punim2888/models/Qwen3-Omni-30B-A3B-Instruct', max_workers=4)
print('DONE', p)
"
