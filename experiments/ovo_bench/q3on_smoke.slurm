#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-h100,gpu-a100-preempt
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=110G
#SBATCH --time=02:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/q3on_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/q3on_smoke_%j.err
export Q3O_GPUS=2 DECORD_EOF_RETRY_MAX=40960 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
rm -rf results/q3on_smoke; mkdir -p results/q3on_smoke
$PY lvb_q3o_native.py --videos 2sriHX3PbXw --maxsec 30 --check 1 --out results/q3on_smoke/chk_vis.jsonl
$PY lvb_q3o_native.py --videos 2sriHX3PbXw --maxsec 30 --check 1 --audio 1 --out results/q3on_smoke/chk_av.jsonl
$PY lvb_q3o_native.py --videos 2sriHX3PbXw --out results/q3on_smoke/vis.jsonl
$PY lvb_q3o_native.py --videos 2sriHX3PbXw --audio 1 --out results/q3on_smoke/av.jsonl
echo SMOKE_DONE
