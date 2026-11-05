#!/bin/bash
#SBATCH --job-name=imem_p1_salvage
#SBATCH --partition=sapphire
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/logs/p1_salvage_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/logs/p1_salvage_%j.err
set -euo pipefail
module purge
module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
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
# v1 outputs (meta without "salvaged") that had truncated sessions: rebuild cache from saved raw text,
# re-parse with salvage (no new decoding; model loads lazily only if a non-truncated parse needs repair)
python - <<'PY'
import json, glob, subprocess, os
F = "results/pilot_locomo/facts"
order = [c["sample_id"] for c in json.load(open("data/locomo10.json"))]
todo = []
for m in sorted(glob.glob(f"{F}/meta_*.json")):
    d = json.load(open(m))
    if "salvaged" not in d and d["truncated"]:
        todo.append(d["conv"])
print("v1 convs to salvage:", todo, flush=True)
if todo:
    subprocess.run(["python", "experiments/pilot_locomo/convert_v1_cache.py", *todo], check=True)
    for cid in todo:
        subprocess.run(["python", "experiments/pilot_locomo/extract.py", str(order.index(cid))], check=True,
                       env={**os.environ, "SLURM_ARRAY_TASK_ID": str(order.index(cid))})
PY
