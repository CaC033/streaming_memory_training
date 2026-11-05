#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=00:20:00
#SBATCH --mem=120G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/lab2_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/lab2_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python lab2_cache.py --mode splice --train --samples data/splice_train.json --ntrain 1000 --nparts 1000 --parts 0 --out results/lab2/smoke_tr.pt && /data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python -c "
import torch; r=torch.load('results/lab2/smoke_tr.pt',weights_only=False)[0]; print(len(r['feats']), r['feats'][0].shape, len(r['evicted']), len(r['teacher_questions']), list(r['scorer'][r['evicted'][0]].keys()), r['scorer'][r['evicted'][0]]['teacher'].sum(), r['scorer'][r['evicted'][0]]['teacher_chunk_mass'], sum(r['scorer'][k]['teacher_chunk_mass'] for k in r['scorer']))"
