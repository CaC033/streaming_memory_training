#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/kvcodec_r_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/kvcodec_r_%j.err
# rank sweep (secondary): sbatch --export=ALL,OUTD=results/lvb_kvcodec,RES=results/lvb_kvcodec/codec_eval_r128.json,RANK=128 kvcodec/codec_rank.slurm   (run from ovo_bench/)
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY kvcodec/codec_eval.py --dir $OUTD --out $RES --r $RANK --conds identity,global_loo,online4,online_all,self_full,store_fit
