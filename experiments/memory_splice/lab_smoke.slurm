#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=00:25:00
#SBATCH --mem=120G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/lab_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/lab_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice

P=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python; $P lab_cache.py --mode splice --out results/lab/smoke_splice.pt --nparts 300 --parts 0 && $P lab_cache.py --mode lvb --out results/lab/smoke_lvb.pt --videos 2sriHX3PbXw && $P -c "import torch; a=torch.load('results/lab/smoke_splice.pt',weights_only=False)[0]; print(len(a['F8']), a['F8'][0].shape, a['F0'][0].shape, a['ev_chunks'], {k:(v['chunk'],len(v['evicted'])) for k,v in a['asks'].items()}, a['cov'][:3]); b=torch.load('results/lab/smoke_lvb.pt',weights_only=False)[0]; print(len(b['F8']), len(b['evicted']), len(b['questions']), b['F8'][0].abs().max())"
