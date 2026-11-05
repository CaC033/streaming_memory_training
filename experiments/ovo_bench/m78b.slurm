#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m78b_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m78b_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
GMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); echo GMEM $GMEM $(hostname); if [ "$GMEM" -lt 40000 ]; then echo "GPU too small"; exit 3; fi
N=$(ls results/r78/p1/*.pt | wc -l); echo p1 files $N; if [ "$N" -lt 20 ]; then echo 'missing phase-1 videos'; exit 4; fi
$PY m78b.py --p1 results/r78/p1 --out results/r78/feat
