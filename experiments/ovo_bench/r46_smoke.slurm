#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r46_smoke_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r46_smoke_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/r46_smoke
$PY ovo_stream46.py --nseg 0 --readings a --attn 0 --vidjson analysis_ideation12/gate_ww/subset_lostrate.json --seed_index r46_seed_index.json --videos _T2Avd3tFHc --out results/r46_smoke/nseg0.jsonl || echo FAIL nseg0
$PY ovo_stream46.py --nseg 48 --checks 1 --attn 1 --vidjson analysis_ideation12/gate_ww/subset_lostrate.json --seed_index r46_seed_index.json --videos FaV0tIaWWEg,_T2Avd3tFHc --out results/r46_smoke/anc.jsonl || echo FAIL anc
